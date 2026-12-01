# Trains a TMF8829 depth super-resolution model designed for int8 (ABPN style):
# all convolutions run at the 48x32 input resolution on the NPU and output a
# low resolution depth and a 4x4 sub-pixel residual, both clipped to a fixed
# range. The 4x upsampling of the depth, the depth-to-space of the residual and
# their sum are done in float on the CPU, exactly as below.
# Usage: python -I train2.py <data.npz> <out_dir> [epochs]
import os
import sys
import numpy as np
import tensorflow as tf

ZH, ZW, SCALE = 32, 48, 4
OH, OW = ZH * SCALE, ZW * SCALE
MAX_MM = 6000.0         # Input normalization (depth / MAX_MM).
BASE_MM = 1000.0        # Base output: ReLU6 in [0, 6] -> 0..6000 mm.
RES_MM = 100.0          # Residual output: ReLU6 in [0, 6], minus 3 -> -300..300 mm.


def upsample_matrix(n, scale):
    # Bilinear interpolation (half-pixel centers, edges clamped) as a matrix.
    m = np.zeros((n * scale, n), dtype=np.float32)
    for o in range(n * scale):
        s = (o + 0.5) / scale - 0.5
        i0 = int(np.floor(s))
        f = s - i0
        m[o, min(max(i0, 0), n - 1)] += 1.0 - f
        m[o, min(max(i0 + 1, 0), n - 1)] += f
    return m


UY = upsample_matrix(ZH, SCALE)     # (128, 32)
UX = upsample_matrix(ZW, SCALE)     # (192, 48)


def build_model():
    inp = tf.keras.Input((ZH, ZW, 2), batch_size=1)
    x = inp
    for filters in (32, 48, 48, 48, 48, 48, 32):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    base = tf.keras.layers.ReLU(6.0, name="base")(tf.keras.layers.Conv2D(1, 3, padding="same")(x))
    res = tf.keras.layers.ReLU(6.0, name="residual")(
        tf.keras.layers.Conv2D(SCALE * SCALE, 3, padding="same",
                               bias_initializer=tf.keras.initializers.Constant(3.0))(x))
    return tf.keras.Model(inp, [base, res])


def postprocess(base, res):
    # base (N, 32, 48, 1) and res (N, 32, 48, 16) -> depth in mm (N, 128, 192).
    b = base[..., 0] * BASE_MM
    up = tf.einsum("yi,nij,xj->nyx", UY, b, UX)
    r = tf.nn.depth_to_space((res - 3.0) * RES_MM, SCALE)[..., 0]
    return up + r


def train_model(model):
    inp = tf.keras.Input((ZH, ZW, 2))
    base, res = model(inp)
    out = tf.keras.layers.Lambda(lambda t: postprocess(t[0], t[1]) / MAX_MM)([base, res])
    return tf.keras.Model(inp, out)


def l1_mm(pred, gt):
    return float(np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32)))) * MAX_MM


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
    # Returns depth in mm (N, 128, 192), with the CPU post-processing in float.
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    outs = {o["name"]: o for o in interp.get_output_details()}
    preds = []
    for k in range(len(x)):
        s, z = i["quantization"]
        interp.set_tensor(i["index"], np.round(x[k:k + 1] / s + z).clip(-128, 127).astype(np.int8))
        interp.invoke()
        t = []
        for o in sorted(outs.values(), key=lambda o: o["shape"][-1]):
            s, z = o["quantization"]
            t.append((interp.get_tensor(o["index"]).astype(np.float32) - z) * s)
        preds.append(postprocess(t[0], t[1]).numpy())
    return np.concatenate(preds)


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(data)
    x_train, y_train = d["x_train"], d["y_train"][..., 0].astype(np.float32)
    x_val, y_val = d["x_val"], d["y_val"][..., 0].astype(np.float32)

    model = build_model()
    trainer = train_model(tf.keras.models.clone_model(model, input_tensors=tf.keras.Input((ZH, ZW, 2))))
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    print("params", model.count_params(), flush=True)
    trainer.fit(x_train, y_train, batch_size=32, epochs=epochs, validation_data=(x_val, y_val),
                callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
                           tf.keras.callbacks.EarlyStopping(patience=5, min_delta=0.0001, restore_best_weights=True)],
                verbose=2)
    model.set_weights(trainer.layers[1].get_weights())
    model.save_weights(os.path.join(out_dir, "tmf8829_sr2.weights.h5"))

    path = os.path.join(out_dir, "tmf8829_sr2.tflite")
    export_int8(model, x_train, path)
    print("val L1 mm: float %.1f, int8 %.1f" % (
        l1_mm(trainer.predict(x_val, verbose=0), y_val), l1_mm(run_tflite(path, x_val) / MAX_MM, y_val)))
    print("saved", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
