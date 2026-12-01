# Trains the depth super-resolution model in float, fine-tunes it with
# quantization-aware training, and exports it as int8 TFLite.
# Usage: python -I qat.py <data.npz> <out_dir> [float_epochs] [qat_epochs]
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import importlib.util
import sys
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

spec = importlib.util.spec_from_file_location("train", os.path.join(os.path.dirname(__file__), "train_regression.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

MAX_MM = train.MAX_MM


def export_int8(model, x_rep, path):
    # Export with a batch size of 1, which the N6 needs.
    fn = tf.function(lambda x: model(x, training=False))
    concrete = fn.get_concrete_function(tf.TensorSpec((1, 32, 48, 2), tf.float32))

    def representative():
        for i in range(0, len(x_rep), max(1, len(x_rep) // 300)):
            yield [x_rep[i:i + 1]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    with open(path, "wb") as f:
        f.write(converter.convert())


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    float_epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    qat_epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(data)
    x_train, y_train = d["x_train"], d["y_train"].astype(np.float32)
    x_val, y_val = d["x_val"], d["y_val"].astype(np.float32)

    float_path = os.path.join(out_dir, "tmf8829_sr_float.weights.h5")
    if float_epochs:
        model = tf.keras.models.clone_model(train.build_model(), input_tensors=tf.keras.Input((32, 48, 2)))
        model.compile(optimizer=tf.keras.optimizers.legacy.Adam(1e-3), loss="mae")
        print("float training", flush=True)
        model.fit(x_train, y_train, batch_size=32, epochs=float_epochs, validation_data=(x_val, y_val),
                  callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)], verbose=2)
        model.save_weights(float_path)
    else:
        # Reuse the float model, e.g. to run the quantization-aware training on the CPU.
        model = tf.keras.models.clone_model(train.build_model(), input_tensors=tf.keras.Input((32, 48, 2)))
        model.load_weights(float_path)
    float_l1 = train.l1_mm(model.predict(x_val, verbose=0), y_val)

    print("quantization-aware training", flush=True)
    qat = tfmot.quantization.keras.quantize_model(model)
    # The legacy optimizer, the v2 one crashes the Metal GPU plugin in this graph.
    qat.compile(optimizer=tf.keras.optimizers.legacy.Adam(1e-4), loss="mae")
    qat.fit(x_train, y_train, batch_size=32, epochs=qat_epochs, validation_data=(x_val, y_val), verbose=2)
    qat_l1 = train.l1_mm(qat.predict(x_val, verbose=0), y_val)

    path = os.path.join(out_dir, "tmf8829_sr_qat.tflite")
    export_int8(qat, x_train, path)
    print("val L1 mm: bilinear %.1f, float %.1f, qat (fake quant) %.1f, qat int8 %.1f" % (
        train.l1_mm(train.bilinear_baseline(x_val), y_val), float_l1, qat_l1,
        train.l1_mm(train.run_tflite(path, x_val), y_val)), flush=True)
    print("saved", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
