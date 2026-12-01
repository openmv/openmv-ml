# Trains a TMF8829 depth super-resolution model with convex upsampling (as in
# RAFT): the int8 network runs at 48x32 and predicts, for each of the 4x4 output
# pixels of a zone, blend weights over the 3x3 neighboring zones, plus a target
# mask per output pixel and a low resolution depth to fill the holes. The output
# depth is a weighted average of measured depths, computed in float on the CPU,
# so it has no int8 grain and keeps sharp edges.
# Usage: python -I train3.py <data.npz> <out_dir> [epochs]
import os
import sys
import numpy as np
import tensorflow as tf

ZH, ZW, SCALE = 32, 48, 4
SUB = SCALE * SCALE     # Output pixels per zone.
OH, OW = ZH * SCALE, ZW * SCALE
MAX_MM = 6000.0         # Input normalization (depth / MAX_MM).
BASE_MM = 1000.0        # Base output: ReLU6 in [0, 6] -> 0..6000 mm.
LOGIT_SCALE = 2.0       # Weight and mask logits: ReLU6 in [0, 6] -> (v - 3) * 2 in [-6, 6].


def build_model():
    inp = tf.keras.Input((ZH, ZW, 2), batch_size=1)
    x = inp
    for filters in (32, 48, 48, 48, 48, 48, 48):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    def head(channels, name):
        y = tf.keras.layers.Conv2D(channels, 3, padding="same",
                                   bias_initializer=tf.keras.initializers.Constant(3.0))(x)
        return tf.keras.layers.ReLU(6.0, name=name)(y)

    base = head(1, "base")
    weights = head(SUB * 9, "weights")
    mask = head(SUB, "mask")
    return tf.keras.Model(inp, [base, weights, mask])


def neighbors(src):
    # src (N, 32, 48) -> (N, 32, 48, 9), the 3x3 neighbors with clamped edges.
    p = tf.pad(src[..., None], [[0, 0], [1, 1], [1, 1], [0, 0]], mode="SYMMETRIC")[..., 0]
    return tf.stack([p[:, dy:dy + ZH, dx:dx + ZW] for dy in range(3) for dx in range(3)], -1)


def postprocess(x, base, weights, mask):
    # Returns (depth mm (N, 128, 192), mask logits (N, 128, 192)).
    valid = x[..., 1] > 0
    src = tf.where(valid, x[..., 0] * MAX_MM, base[..., 0] * BASE_MM)
    n = neighbors(src)                                          # (N, 32, 48, 9)
    w = tf.reshape((weights - 3.0) * LOGIT_SCALE, (-1, ZH, ZW, SUB, 9))
    w = tf.nn.softmax(w, axis=-1)
    sub = tf.reduce_sum(w * n[:, :, :, None, :], axis=-1)       # (N, 32, 48, 16)
    depth = tf.nn.depth_to_space(sub, SCALE)[..., 0]
    logits = tf.nn.depth_to_space((mask - 3.0) * LOGIT_SCALE, SCALE)[..., 0]
    return depth, logits


class Trainer(tf.keras.Model):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def call(self, x):
        base, weights, mask = self.model(x)
        depth, logits = postprocess(x, base, weights, mask)
        return tf.stack([depth / MAX_MM, logits], -1)


def loss_fn(y, out):
    # y: target depth / MAX_MM (0 without a target).
    y = y[..., 0]
    depth, logits = out[..., 0], out[..., 1]
    target = tf.cast(y > 0, tf.float32)
    l1 = tf.reduce_sum(tf.abs(depth - y) * target) / tf.maximum(tf.reduce_sum(target), 1.0)
    bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(target, logits))
    return l1 + 0.01 * bce


def predict_mm(x, base, weights, mask):
    depth, logits = postprocess(x, base, weights, mask)
    return np.where(logits.numpy() > 0, depth.numpy(), 0.0)


def l1_mm(pred_mm, y):
    return float(np.mean(np.abs(pred_mm - y[..., 0] * MAX_MM)))


def export_int8(model, x_rep, path):
    def representative():
        for i in range(0, len(x_rep), max(1, len(x_rep) // 300)):
            yield [x_rep[i:i + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    with open(path, "wb") as f:
        f.write(converter.convert())


def run_tflite(path, x):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    outs = sorted(interp.get_output_details(), key=lambda o: o["shape"][-1])  # base, mask, weights
    preds = []
    for k in range(len(x)):
        s, z = i["quantization"]
        interp.set_tensor(i["index"], np.round(x[k:k + 1] / s + z).clip(-128, 127).astype(np.int8))
        interp.invoke()
        t = []
        for o in outs:
            s, z = o["quantization"]
            t.append((interp.get_tensor(o["index"]).astype(np.float32) - z) * s)
        preds.append(predict_mm(x[k:k + 1], t[0], t[2], t[1]))
    return np.concatenate(preds)


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(data)
    x_train, y_train = d["x_train"], d["y_train"].astype(np.float32)
    x_val, y_val = d["x_val"], d["y_val"].astype(np.float32)

    model = build_model()
    flex = tf.keras.models.clone_model(model, input_tensors=tf.keras.Input((ZH, ZW, 2)))
    trainer = Trainer(flex)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss_fn)
    print("params", model.count_params(), flush=True)
    trainer.fit(x_train, y_train, batch_size=32, epochs=epochs, validation_data=(x_val, y_val),
                callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
                           tf.keras.callbacks.EarlyStopping(patience=5, min_delta=0.0001,
                                                            restore_best_weights=True)],
                verbose=2)
    model.set_weights(flex.get_weights())
    model.save_weights(os.path.join(out_dir, "tmf8829_sr.weights.h5"))

    path = os.path.join(out_dir, "tmf8829_sr.tflite")
    export_int8(model, x_train, path)
    fb, fw, fm = model.predict(x_val, batch_size=1, verbose=0)
    print("val L1 mm: float %.1f, int8 %.1f" % (
        l1_mm(predict_mm(x_val, fb, fw, fm), y_val), l1_mm(run_tflite(path, x_val), y_val)))
    print("saved", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
