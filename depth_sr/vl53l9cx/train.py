# Trains a VL53L9CX depth super-resolution model, optionally guided by color. The int8 network
# runs at 54x42 and predicts, for each of the 4x4 output pixels of a zone, blend
# weights over the 3x3 neighboring zones (convex upsampling). The output depth is a
# weighted average of the measured depths, computed in float on the CPU.
# Usage: python -I train.py <data_dir> <out_dir> [epochs] [color]
import os
import sys
import numpy as np
import tensorflow as tf

ZH, ZW, SCALE = 42, 54, 4
SUB = SCALE * SCALE
OH, OW = ZH * SCALE, ZW * SCALE
LOGIT_SCALE = 2.0       # Weights: ReLU6 in [0, 6] -> (v - 3) * 2 in [-6, 6].
MIN_MM, MAX_MM = 100.0, 10000.0
SLOPE = 8.0             # Scale of the depth steps between zones (log depth).
BATCH = 32
EDGE_WEIGHT = 4.0


def depth_features(zones):
    # zones (N, 42, 54) mm -> log depth, and its steps to the left and upper zones.
    logd = tf.math.log(tf.clip_by_value(zones, MIN_MM, MAX_MM) / MIN_MM) / np.log(MAX_MM / MIN_MM)
    dx = tf.concat([tf.zeros_like(logd[:, :, :1]), logd[:, :, 1:] - logd[:, :, :-1]], 2)
    dy = tf.concat([tf.zeros_like(logd[:, :1]), logd[:, 1:] - logd[:, :-1]], 1)
    return tf.stack([logd, tf.clip_by_value(dx * SLOPE, -1, 1), tf.clip_by_value(dy * SLOPE, -1, 1)], -1)


def build_model(use_color=True, batch=1):
    conv = lambda f, s=1: tf.keras.layers.Conv2D(f, 3, strides=s, padding="same", activation="relu")
    zones = tf.keras.Input((ZH, ZW, 3), batch_size=batch, name="zones")
    color = tf.keras.Input((OH, OW, 3), batch_size=batch, name="color")
    x = conv(32)(zones)
    if use_color:
        # Keeps more values per zone than its 48 color values, for the edges in it.
        c = conv(16, 2)(color)
        c = conv(24)(c)
        c = conv(64, 2)(c)
        x = tf.keras.layers.Concatenate()([x, c])
    for _ in range(6):
        x = conv(64)(x)
    x = tf.keras.layers.Conv2D(SUB * 9, 3, padding="same",
                               bias_initializer=tf.keras.initializers.Constant(3.0))(x)
    weights = tf.keras.layers.ReLU(6.0, name="weights")(x)
    return tf.keras.Model([zones, color] if use_color else [zones], weights)


def upsample(zones, weights):
    # zones (N, 42, 54) mm, weights (N, 42, 54, 144) -> (N, 168, 216) mm
    p = tf.pad(zones, [[0, 0], [1, 1], [1, 1]], mode="SYMMETRIC")
    n = tf.stack([p[:, dy:dy + ZH, dx:dx + ZW] for dy in range(3) for dx in range(3)], -1)
    w = tf.nn.softmax(tf.reshape((weights - 3.0) * LOGIT_SCALE, (-1, ZH, ZW, SUB, 9)), axis=-1)
    return tf.nn.depth_to_space(tf.reduce_sum(w * n[:, :, :, None, :], -1), SCALE)[..., 0]


def augment_color(color):
    # Good, dark and noisy, or no color.
    n = tf.shape(color)[0]
    u = lambda lo, hi, s=(1, 1, 1): tf.random.uniform([n, *s], lo, hi)
    mode = u(0, 1)
    good = tf.pow(color, u(0.7, 1.4)) * u(0.6, 1.3) * u(0.85, 1.15, (1, 1, 3))
    dark = color * tf.exp(u(np.log(0.03), np.log(0.5))) * u(0.8, 1.2, (1, 1, 3))
    noise = tf.random.normal(tf.shape(color))
    good += noise * u(0.0, 0.03)
    dark += noise * u(0.01, 0.06)
    none = noise * u(0.0, 0.02)
    out = tf.where(mode < 0.55, good, tf.where(mode < 0.85, dark, none))
    return tf.clip_by_value(out, 0.0, 1.0)


def loss_fn(y, pred):
    # Inpainted depth counts less, and the edges more.
    target, valid = y[..., 0], y[..., 1]
    # Edges are where the target steps by more than 8% within 2 pixels.
    t = target[..., None]
    step = tf.nn.max_pool2d(t, 5, 1, "SAME") + tf.nn.max_pool2d(-t, 5, 1, "SAME")
    edge = tf.cast(step[..., 0] > 0.08 * target, tf.float32)
    w = (0.2 + 0.8 * valid) * (1.0 + EDGE_WEIGHT * edge)
    rel = tf.minimum(tf.abs(pred - target) / (target + 300.0), 1.0)
    gx = lambda t: (t[:, :, 1:] - t[:, :, :-1])
    gy = lambda t: (t[:, 1:] - t[:, :-1])
    lp, lt = tf.math.log(tf.maximum(pred, 50.0)), tf.math.log(tf.maximum(target, 50.0))
    ex = tf.minimum(tf.abs(gx(lp) - gx(lt)), 0.5) * w[:, :, 1:]
    ey = tf.minimum(tf.abs(gy(lp) - gy(lt)), 0.5) * w[:, 1:]
    return tf.reduce_mean(rel * w) + 0.25 * (tf.reduce_mean(ex) + tf.reduce_mean(ey))


def dataset(data, name, train):
    a = {k: np.load(os.path.join(data, "%s_%s.npy" % (name, k)), mmap_mode="r")
         for k in ("zones", "color", "target", "valid")}
    n = len(a["zones"])

    def gen():
        order = np.random.permutation(n) if train else np.arange(n)
        for i in range(0, n - BATCH + 1 if train else n, BATCH):
            k = np.sort(order[i:i + BATCH])
            yield (np.asarray(a["zones"][k]), np.asarray(a["color"][k]),
                   np.stack([a["target"][k].astype(np.float32), a["valid"][k].astype(np.float32)], -1))

    sig = (tf.TensorSpec((None, ZH, ZW), tf.float32), tf.TensorSpec((None, OH, OW, 3), tf.uint8),
           tf.TensorSpec((None, OH, OW, 2), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4), n


def metrics(pred, y):
    target, valid = y[..., 0], y[..., 1] > 0
    err = np.abs(pred - target)
    # Edges are where the target steps by more than 10% within 2 pixels.
    t = tf.constant(target[..., None])
    hi = tf.nn.max_pool2d(t, 5, 1, "SAME").numpy()[..., 0]
    lo = -tf.nn.max_pool2d(-t, 5, 1, "SAME").numpy()[..., 0]
    edge = (hi - lo) > 0.1 * target
    bad = err > 0.1 * target
    flat = ~edge
    return [err[flat & valid].mean(), err[edge & valid].mean(), bad[edge & valid].mean() * 100,
            (err / target)[valid].mean() * 100]


def evaluate(predict, data):
    """Scores with good, dark and no color, against plain upsampling."""
    rng = np.random.default_rng(0)
    ds, _ = dataset(data, "val", False)
    zs, cs, ys = (np.concatenate(v) for v in zip(*[[t.numpy() for t in b] for b in ds]))
    rows = {}
    rows["nearest"] = np.repeat(np.repeat(zs, SCALE, 1), SCALE, 2)
    rows["bilinear"] = tf.image.resize(zs[..., None], (OH, OW)).numpy()[..., 0]
    c = cs.astype(np.float32) / 255
    for name, col in (("good color", c), ("dark color", np.clip(c * 0.08 + rng.normal(0, 0.03, c.shape), 0, 1)),
                      ("no color", np.zeros_like(c))):
        rows["model, " + name] = predict(zs, col.astype(np.float32))
    print("%-20s %10s %10s %12s %8s" % ("", "flat mm", "edge mm", "edge bad %", "rel %"))
    for name, pred in rows.items():
        print("%-20s %10.1f %10.1f %12.1f %8.2f" % (name, *metrics(pred, ys)), flush=True)


def export_int8(model, zs, cs, path, use_color):
    def representative():
        for i in range(0, len(zs), max(1, len(zs) // 300)):
            z = depth_features(zs[i:i + 1]).numpy()
            yield [z, augment_color(cs[i:i + 1].astype(np.float32) / 255).numpy()] if use_color else [z]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = conv.inference_output_type = tf.int8
    with open(path, "wb") as f:
        f.write(conv.convert())


def tflite_predictor(path, use_color):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    ins = {tuple(d["shape"][1:]): d for d in interp.get_input_details()}
    o = interp.get_output_details()[0]

    def predict(zones, color):
        out = []
        for k in range(len(zones)):
            feed = [depth_features(zones[k:k + 1]).numpy()] + ([color[k:k + 1]] if use_color else [])
            for value in feed:
                d = ins[tuple(value.shape[1:])]
                s, z = d["quantization"]
                interp.set_tensor(d["index"], np.round(value / s + z).clip(-128, 127).astype(np.int8))
            interp.invoke()
            s, z = o["quantization"]
            w = (interp.get_tensor(o["index"]).astype(np.float32) - z) * s
            out.append(upsample(zones[k:k + 1], w).numpy())
        return np.concatenate(out)
    return predict


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    use_color = "color" in sys.argv[3:]
    name = "vl53l9cx_sr_color" if use_color else "vl53l9cx_sr"
    os.makedirs(out_dir, exist_ok=True)

    train, n = dataset(data, "train", True)
    steps = n // BATCH
    model = build_model(use_color, None)
    print("params", model.count_params(), "steps", steps, flush=True)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps * epochs, alpha=0.02))

    @tf.function(reduce_retracing=True)
    def step(z, c, y):
        feats = depth_features(z)
        col = augment_color(tf.cast(c, tf.float32) / 255.0)
        with tf.GradientTape() as tape:
            w = model([feats, col] if use_color else [feats], training=True)
            loss = loss_fn(y, upsample(z, w))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    for e in range(epochs):
        total, count = 0.0, 0
        for z, c, y in train:
            total += float(step(z, c, y))
            count += 1
        print("epoch %d/%d loss %.5f" % (e + 1, epochs, total / count), flush=True)

    def predict(zones, color):
        out = []
        for i in range(0, len(zones), 16):
            f = depth_features(zones[i:i + 16])
            w = model([f, tf.constant(color[i:i + 16])] if use_color else [f], training=False)
            out.append(upsample(zones[i:i + 16], w).numpy())
        return np.concatenate(out)

    fixed = build_model(use_color, 1)
    fixed.set_weights(model.get_weights())
    fixed.save_weights(os.path.join(out_dir, name + ".weights.h5"))
    print("float:")
    evaluate(predict, data)
    path = os.path.join(out_dir, name + ".tflite")
    idx = np.sort(np.random.default_rng(1).choice(n, 600, replace=False))
    zs = np.load(os.path.join(data, "train_zones.npy"), mmap_mode="r")[idx]
    cs = np.load(os.path.join(data, "train_color.npy"), mmap_mode="r")[idx]
    export_int8(fixed, zs, cs, path, use_color)
    print("int8:")
    evaluate(tflite_predictor(path, use_color), data)
    print("saved", path, os.path.getsize(path), "bytes", flush=True)


if __name__ == "__main__":
    main()
