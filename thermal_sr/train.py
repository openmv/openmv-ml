#!/usr/bin/env python3
"""Trains a Lepton super-resolution model on Lepton recordings, self-supervised.

Usage: train.py <out_dir> [epochs]

Each recorded frame (160x120) is the target, and the input is the same frame
made 4x smaller (40x30) the way a Lepton with 4x larger pixels would see it:
blurred to scale with the measured blur (blur.json), averaged over 4x4 pixels,
with the measured noise added (noise.json). The model learns to undo that, and
on the camera it runs on full frames, 160x120 -> 640x480.

The int8 network predicts, for each of the 4x4 output pixels of an input pixel,
blend weights over its 3x3 neighbors (convex upsampling), so each output
temperature is a weighted average of measured temperatures, computed in float
on the CPU with ml.convex_upsample().

Recordings: recordings/*.npz (or $RECORDINGS/*.npz). Those where the camera
or the scene moves (MIN_MOTION) are used, the last VAL_FRACTION of each is
held out for validation.
"""
import glob
import json
import os
import sys

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDINGS = os.environ.get("RECORDINGS", os.path.join(HERE, "recordings"))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from check import motion, repeated  # noqa: E402

H, W, SCALE = 120, 160, 4
LH, LW = H // SCALE, W // SCALE
SUB = SCALE * SCALE
WIDTH, DEPTH = 32, 6    # A wider network spills to external RAM on the N6's NPU.
LOGIT_SCALE = 2.0       # Weights: ReLU6 in [0, 6] -> (v - 3) * 2 in [-6, 6].
MIN_STD = 0.5           # Frames are normalized by their std, at least this, in Celsius.
STEP_SCALE = 2.0        # Scale of the temperature steps between pixels, in stds.
BATCH = 32
EDGE_WEIGHT = 4.0
VAL_FRACTION = 0.1
MIN_MOTION = 0.05       # Mean change between frames, in Celsius. Still recordings are about 0.02.
# Used until analyze_noise.py and analyze_blur.py measure them.
DEFAULT_NOISE = {"temporal": 0.05, "t_columns": 0.03, "t_rows": 0.015, "columns": 0.02, "fpn": 0.03}
DEFAULT_BLUR = {"sigma": 1.0}


def load_json(name, default):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        print("no %s, using %s" % (name, default))
        return default
    with open(path) as f:
        return json.load(f)


def load_frames():
    """Returns the training and validation frames of the moving recordings."""
    train, val = [], []
    for path in sorted(glob.glob(os.path.join(RECORDINGS, "*.npz"))):
        temps = np.load(path)["temps"]
        if motion(temps) < MIN_MOTION:
            continue
        temps = temps[np.concatenate([[True], ~repeated(temps)])]
        cut = int(len(temps) * (1 - VAL_FRACTION))
        train.append(temps[:cut])
        val.append(temps[cut:])
        print("%s: %d frames" % (os.path.basename(path), len(temps)))
    return np.concatenate(train).astype(np.float32), np.concatenate(val).astype(np.float32)


def features(t):
    """(N, h, w) Celsius -> (N, h, w, 1): the temperature normalized by the frame's
    mean and std, clipped. The model computes the steps between pixels itself."""
    mean = tf.reduce_mean(t, axis=(1, 2), keepdims=True)
    std = tf.maximum(tf.math.reduce_std(t, axis=(1, 2), keepdims=True), MIN_STD)
    return tf.clip_by_value((t - mean) / (4 * std), -1, 1)[..., None]


def steps_kernel():
    """A fixed 3x3 conv: the input, and its steps from the left and upper pixels,
    scaled by STEP_SCALE (of the unscaled normalized temperature)."""
    k = np.zeros((3, 3, 1, 3), np.float32)
    k[1, 1, 0, 0] = 1
    k[1, 1, 0, 1], k[1, 0, 0, 1] = 4 * STEP_SCALE, -4 * STEP_SCALE
    k[1, 1, 0, 2], k[0, 1, 0, 2] = 4 * STEP_SCALE, -4 * STEP_SCALE
    return k


def build_model(h=None, w=None, batch=None):
    conv = lambda f: tf.keras.layers.Conv2D(f, 3, padding="same", activation="relu")
    x = inp = tf.keras.Input((h, w, 1), batch_size=batch, name="temps")
    steps = tf.keras.layers.Conv2D(3, 3, padding="same", use_bias=False, trainable=False, name="steps",
                                   kernel_initializer=tf.keras.initializers.Constant(steps_kernel()))
    x = tf.keras.layers.Activation(lambda v: tf.clip_by_value(v, -1.0, 1.0), name="clip")(steps(x))
    x = conv(WIDTH)(x)
    for _ in range(DEPTH):
        x = conv(WIDTH)(x)
    x = tf.keras.layers.Conv2D(SUB * 9, 3, padding="same", bias_initializer=tf.keras.initializers.Constant(3.0))(x)
    return tf.keras.Model(inp, tf.keras.layers.ReLU(6.0, name="weights")(x))


def upsample(t, weights):
    # t (N, h, w), weights (N, h, w, 144) -> (N, h * 4, w * 4)
    h, w = tf.shape(t)[1], tf.shape(t)[2]
    p = tf.pad(t, [[0, 0], [1, 1], [1, 1]], mode="SYMMETRIC")
    n = tf.stack([p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], -1)
    wts = tf.nn.softmax(tf.reshape((weights - 3.0) * LOGIT_SCALE, (-1, h, w, SUB, 9)), axis=-1)
    return tf.nn.depth_to_space(tf.reduce_sum(wts * n[:, :, :, None, :], -1), SCALE)[..., 0]


def gaussian(sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


class Degrader:
    """Makes a frame look like it came from a Lepton with SCALE times larger pixels."""

    def __init__(self, noise, blur):
        # The frames are already blurred by sigma; a 4x smaller frame has the
        # same blur relative to its pixels when the total is SCALE * sigma.
        sigma = blur["sigma"]
        k = gaussian(sigma * np.sqrt(SCALE ** 2 - 1))
        self.kx = tf.constant(k.reshape(1, -1, 1, 1))
        self.ky = tf.constant(k.reshape(-1, 1, 1, 1))
        self.noise = noise

    def __call__(self, hr, rng=True):
        x = hr[..., None]
        pad = (self.kx.shape[1] - 1) // 2
        x = tf.pad(x, [[0, 0], [0, 0], [pad, pad], [0, 0]], mode="SYMMETRIC")
        x = tf.nn.conv2d(x, self.kx, 1, "VALID")
        x = tf.pad(x, [[0, 0], [pad, pad], [0, 0], [0, 0]], mode="SYMMETRIC")
        x = tf.nn.conv2d(x, self.ky, 1, "VALID")
        lr = tf.nn.avg_pool2d(x, SCALE, SCALE, "VALID")[..., 0]
        if not rng:
            return lr
        n = tf.shape(lr)[0]
        u = lambda lo, hi, s: tf.random.uniform(s, lo, hi)
        level = u(0.7, 1.5, [n, 1, 1])
        lr += tf.random.normal(tf.shape(lr)) * self.noise["temporal"] * level
        # The smaller Lepton has its own stripes along columns and rows, fixed
        # and changing every frame, of the measured size. The frame's own are
        # mostly averaged out by the 4x4 pooling.
        columns = np.hypot(self.noise["columns"], self.noise["t_columns"])
        lr += tf.random.normal([n, 1, tf.shape(lr)[2]]) * columns * level
        lr += tf.random.normal([n, tf.shape(lr)[1], 1]) * self.noise["t_rows"] * level
        lr += tf.random.normal(tf.shape(lr)) * self.noise["fpn"] * level
        return lr


def augment(hr):
    """Flips, and changes the contrast and level of the frames."""
    n = tf.shape(hr)[0]
    hr = tf.where(tf.random.uniform([n, 1, 1]) < 0.5, hr, tf.reverse(hr, [2]))
    hr = tf.where(tf.random.uniform([n, 1, 1]) < 0.5, hr, tf.reverse(hr, [1]))
    mean = tf.reduce_mean(hr, axis=(1, 2), keepdims=True)
    gain = tf.exp(tf.random.uniform([n, 1, 1], np.log(0.5), np.log(2.0)))
    return mean + (hr - mean) * gain + tf.random.uniform([n, 1, 1], -10.0, 10.0)


def edges(t, threshold):
    """Pixels where the temperature steps by more than threshold within 2 pixels."""
    x = t[..., None]
    step = tf.nn.max_pool2d(x, 5, 1, "SAME") + tf.nn.max_pool2d(-x, 5, 1, "SAME")
    return tf.cast(step[..., 0] > threshold, tf.float32)


def loss_fn(target, pred):
    std = tf.maximum(tf.math.reduce_std(target, axis=(1, 2), keepdims=True), MIN_STD)
    w = 1.0 + EDGE_WEIGHT * edges(target / std, 0.5)
    err = tf.minimum(tf.abs(pred - target) / std, 2.0)
    gx = lambda t: t[:, :, 1:] - t[:, :, :-1]
    gy = lambda t: t[:, 1:] - t[:, :-1]
    ex = tf.minimum(tf.abs(gx(pred) - gx(target)) / std, 2.0) * w[:, :, 1:]
    ey = tf.minimum(tf.abs(gy(pred) - gy(target)) / std, 2.0) * w[:, 1:]
    return tf.reduce_mean(err * w) + 0.25 * (tf.reduce_mean(ex) + tf.reduce_mean(ey))


def evaluate(predict, hr, degrade):
    """Prints the errors in Celsius, against plain upsampling."""
    lr = degrade(tf.constant(hr), rng=False).numpy()
    lr = lr + np.random.default_rng(0).normal(0, degrade.noise["temporal"], lr.shape).astype(np.float32)
    edge = edges(tf.constant(hr), 1.0).numpy() > 0
    rows = [("bilinear", tf.image.resize(lr[..., None], (H, W), "bilinear")[..., 0].numpy()),
            ("bicubic", tf.image.resize(lr[..., None], (H, W), "bicubic")[..., 0].numpy()),
            ("model", predict(lr))]
    print("%-10s %8s %8s %8s" % ("", "all C", "flat C", "edge C"))
    for name, pred in rows:
        err = np.abs(pred - hr)
        print("%-10s %8.3f %8.3f %8.3f" % (name, err.mean(), err[~edge].mean(), err[edge].mean()))


def export_int8(model, frames, path, h, w):
    fixed = build_model(h, w, 1)
    fixed.set_weights(model.get_weights())

    def representative():
        for i in range(0, len(frames), max(1, len(frames) // 300)):
            t = tf.constant(frames[i:i + 1])
            if h != H:
                t = tf.image.resize(t[..., None], (h, w), "area")[..., 0]
            yield [features(t).numpy()]

    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = conv.inference_output_type = tf.int8
    with open(path, "wb") as f:
        f.write(conv.convert())


def tflite_predictor(path):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]

    def predict(lr):
        out = []
        for k in range(len(lr)):
            s, z = i["quantization"]
            x = features(tf.constant(lr[k:k + 1])).numpy()
            interp.set_tensor(i["index"], np.round(x / s + z).clip(-128, 127).astype(np.int8))
            interp.invoke()
            s, z = o["quantization"]
            w = (interp.get_tensor(o["index"]).astype(np.float32) - z) * s
            out.append(upsample(tf.constant(lr[k:k + 1]), w).numpy())
        return np.concatenate(out)
    return predict


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_dir = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    os.makedirs(out_dir, exist_ok=True)

    frames, val = load_frames()
    val = val[::max(1, len(val) // 300)]
    print("frames: %d train, %d validation" % (len(frames), len(val)), flush=True)
    degrade = Degrader(load_json("noise.json", DEFAULT_NOISE), load_json("blur.json", DEFAULT_BLUR))

    model = build_model()
    steps = len(frames) // BATCH
    print("params", model.count_params(), "steps", steps, flush=True)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps * epochs, alpha=0.02))

    @tf.function(reduce_retracing=True)
    def step(hr):
        hr = augment(hr)
        lr = degrade(hr)
        with tf.GradientTape() as tape:
            loss = loss_fn(hr, upsample(lr, model(features(lr), training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    for e in range(epochs):
        order = np.random.permutation(len(frames))
        total = 0.0
        for k in range(steps):
            total += float(step(tf.constant(frames[np.sort(order[k * BATCH:(k + 1) * BATCH])])))
        print("epoch %d/%d loss %.5f" % (e + 1, epochs, total / max(steps, 1)), flush=True)

    model.save_weights(os.path.join(out_dir, "lepton_sr.weights.h5"))

    def predict(lr):
        out = []
        for i in range(0, len(lr), 16):
            t = tf.constant(lr[i:i + 16])
            out.append(upsample(t, model(features(t), training=False)).numpy())
        return np.concatenate(out)

    print("float, validation:")
    evaluate(predict, val, degrade)
    sample = frames[np.random.default_rng(1).choice(len(frames), min(600, len(frames)), replace=False)]
    # The camera's model runs on full frames; a small copy runs on the validation inputs.
    path = os.path.join(out_dir, "lepton_sr.tflite")
    export_int8(model, sample, path, H, W)
    small = os.path.join(out_dir, "lepton_sr_%dx%d.tflite" % (LW, LH))
    export_int8(model, sample, small, LH, LW)
    print("int8, validation:")
    evaluate(tflite_predictor(small), val, degrade)
    print("saved", path, os.path.getsize(path), "bytes", flush=True)


if __name__ == "__main__":
    main()
