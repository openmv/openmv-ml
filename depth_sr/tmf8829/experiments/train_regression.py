# Trains a TMF8829 depth super-resolution model and exports it as int8 TFLite.
# Usage: python -I train.py <data.npz> <out_dir> [epochs]
import os
import sys
import numpy as np
import tensorflow as tf

MAX_MM = 6000.0


def conv(x, filters, stride=1, activation="relu"):
    return tf.keras.layers.Conv2D(filters, 3, strides=stride, padding="same", activation=activation)(x)


def up(x):
    # 2x bilinear upsampling as a transposed convolution with fixed weights: the NPU
    # runs it in hardware (a resize runs in software), and unlike learned weights it
    # has no checkerboard artifacts.
    channels = x.shape[-1]
    k = np.array([0.25, 0.75, 0.75, 0.25], dtype=np.float32)
    weights = np.zeros((4, 4, channels, channels), dtype=np.float32)
    for c in range(channels):
        weights[:, :, c, c] = np.outer(k, k)
    layer = tf.keras.layers.Conv2DTranspose(channels, 4, strides=2, padding="same", use_bias=False, trainable=False)
    y = layer(x)
    layer.set_weights([weights])
    return y


def build_model():
    # Input: depth / MAX_MM (0 for holes) and the valid zone mask, 48x32 zones.
    inp = tf.keras.Input((32, 48, 2), batch_size=1)
    e1 = conv(conv(inp, 32), 32)                    # 32x48
    e2 = conv(conv(e1, 64, 2), 64)                  # 16x24
    e3 = conv(conv(e2, 64, 2), 64)                  # 8x12
    # Additive skips, concatenation is partly done in software on the N6 NPU.
    d2 = conv(tf.keras.layers.Add()([up(e3), e2]), 64)
    d1 = conv(tf.keras.layers.Add()([up(conv(d2, 32)), e1]), 32)
    u1 = conv(conv(up(d1), 32), 32)                 # 64x96
    u2 = conv(up(u1), 16)                           # 128x192
    out = conv(u2, 1, activation=None)
    return tf.keras.Model(inp, out)


def bilinear_baseline(x):
    # What the script does today: upscale the zones bilinearly, holes included.
    return tf.image.resize(x[..., :1], (128, 192), method="bilinear").numpy()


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
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    preds = []
    for k in range(len(x)):
        s, z = i["quantization"]
        interp.set_tensor(i["index"], np.round(x[k:k + 1] / s + z).clip(-128, 127).astype(np.int8))
        interp.invoke()
        s, z = o["quantization"]
        preds.append((interp.get_tensor(o["index"]).astype(np.float32) - z) * s)
    return np.concatenate(preds)


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(data)
    x_train, y_train = d["x_train"], d["y_train"].astype(np.float32)
    x_val, y_val = d["x_val"], d["y_val"].astype(np.float32)

    # Train with a batch size > 1 on a copy of the model without a fixed batch.
    model = build_model()
    train_model = tf.keras.models.clone_model(model, input_tensors=tf.keras.Input((32, 48, 2)))
    train_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    print("params", model.count_params())
    train_model.fit(x_train, y_train, batch_size=32, epochs=epochs, validation_data=(x_val, y_val),
                    callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
                               tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
                    verbose=2)
    model.set_weights(train_model.get_weights())
    model.save(os.path.join(out_dir, "tmf8829_sr.keras"))

    path = os.path.join(out_dir, "tmf8829_sr.tflite")
    export_int8(model, x_train, path)

    print("val L1 mm: bilinear %.1f, model %.1f, int8 %.1f" % (
        l1_mm(bilinear_baseline(x_val), y_val),
        l1_mm(train_model.predict(x_val, verbose=0), y_val),
        l1_mm(run_tflite(path, x_val), y_val)))
    print("saved", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
