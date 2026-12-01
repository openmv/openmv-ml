# Checks which 2x upsampling layers the N6 NPU runs in hardware.
# Usage: python -I probe_up.py <out_dir>
import os
import sys
import numpy as np
import tensorflow as tf


def make(kind):
    inp = tf.keras.Input((32, 48, 16), batch_size=1)
    if kind == "nearest":
        x = tf.keras.layers.UpSampling2D(2, interpolation="nearest")(inp)
        x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    elif kind == "transpose4":
        x = tf.keras.layers.Conv2DTranspose(16, 4, strides=2, padding="same", activation="relu")(inp)
    else:
        x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(inp)
        x = tf.nn.depth_to_space(x, 2)
    return tf.keras.Model(inp, x)


def export(model, path):
    def rep():
        for _ in range(32):
            yield [np.random.rand(1, 32, 48, 16).astype(np.float32)]

    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    with open(path, "wb") as f:
        f.write(c.convert())


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for kind in ("nearest", "transpose4", "pixelshuffle"):
    export(make(kind), os.path.join(out, kind + ".tflite"))
    print("exported", kind)
