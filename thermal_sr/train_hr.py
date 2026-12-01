#!/usr/bin/env python3
"""Trains the Lepton super-resolution model on 640 pixel wide thermal datasets,
at the scale it runs at on the camera: 160x120 -> 640x480.

Usage: train_hr.py <out_dir> [epochs]

Each dataset image (8-bit, from 640x480 and 640x512 cameras) is mapped to a
random temperature range and is the target; the input is the same image made
4x smaller the way the Lepton would see it (train.Degrader, with the measured
Lepton noise and blur). The same network, features and int8 export as
train.py, which trains on Lepton frames at 40x30 -> 160x120 instead.

Datasets (in datasets/):
  pbvs/challengedataset/{train,test}/640_flir_hr  FLIR FC-6320, 640x480
  tau2_101/101ThermalTau2                          FLIR Tau2, 640x512
The PBVS test images are held out for validation. The int8 model is
calibrated on the Lepton recordings, the camera's real input.
"""
import glob
import os
import sys

import cv2
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import train  # noqa: E402
from train import SCALE, build_model, edges, export_int8, features, load_json, loss_fn, upsample  # noqa: E402

DATASETS = os.path.join(HERE, "datasets")
TRAIN_GLOBS = ("pbvs/challengedataset/train/640_flir_hr/*.jpg", "tau2_101/101ThermalTau2/*")
VAL_GLOBS = ("pbvs/challengedataset/test/640_flir_hr/*.jpg",)
CROP = 256              # Target crop, the input is CROP / SCALE.
BATCH = 16
STEPS = 200             # Steps per epoch.
SPAN = (4.0, 40.0)      # Range of temperatures the 0-255 levels map to, in Celsius (log-uniform).
LEVEL = (10.0, 35.0)    # Temperature of level 0, in Celsius.


def load(globs):
    images = []
    for g in globs:
        for p in sorted(glob.glob(os.path.join(DATASETS, g))):
            i = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if i is not None:
                images.append(i)
    return images


def to_celsius(gray, rng):
    span = np.exp(rng.uniform(np.log(SPAN[0]), np.log(SPAN[1])))
    return (rng.uniform(*LEVEL) + gray * (span / 255.0)).astype(np.float32)


def batch(images, rng):
    out = np.empty((BATCH, CROP, CROP), np.float32)
    for k in range(BATCH):
        i = images[rng.integers(len(images))]
        y, x = rng.integers(i.shape[0] - CROP + 1), rng.integers(i.shape[1] - CROP + 1)
        out[k] = to_celsius(i[y:y + CROP, x:x + CROP], rng)
    return out


def evaluate(predict, hr, degrade):
    lr = degrade(tf.constant(hr), rng=False).numpy()
    lr = lr + np.random.default_rng(0).normal(0, degrade.noise["temporal"], lr.shape).astype(np.float32)
    edge = edges(tf.constant(hr), 1.0).numpy() > 0
    size = (hr.shape[1], hr.shape[2])
    rows = [("bilinear", tf.image.resize(lr[..., None], size, "bilinear")[..., 0].numpy()),
            ("bicubic", tf.image.resize(lr[..., None], size, "bicubic")[..., 0].numpy()),
            ("model", predict(lr))]
    print("%-10s %8s %8s %8s" % ("", "all C", "flat C", "edge C"))
    for name, pred in rows:
        err = np.abs(pred - hr)
        print("%-10s %8.3f %8.3f %8.3f" % (name, err.mean(), err[~edge].mean(), err[edge].mean()), flush=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_dir = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    os.makedirs(out_dir, exist_ok=True)

    images = load(TRAIN_GLOBS)
    rng = np.random.default_rng(1)
    val = np.stack([to_celsius(i[:480, :640], rng) for i in load(VAL_GLOBS)])
    print("images: %d train, %d validation" % (len(images), len(val)), flush=True)
    degrade = train.Degrader(load_json("noise.json", train.DEFAULT_NOISE), load_json("blur.json", train.DEFAULT_BLUR))

    model = build_model()
    print("params", model.count_params(), flush=True)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, STEPS * epochs, alpha=0.02))

    @tf.function(reduce_retracing=True)
    def step(hr):
        hr = train.augment(hr)
        lr = degrade(hr)
        with tf.GradientTape() as tape:
            loss = loss_fn(hr, upsample(lr, model(features(lr), training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    def predict(lr):
        out = []
        for i in range(0, len(lr), 8):
            t = tf.constant(lr[i:i + 8])
            out.append(upsample(t, model(features(t), training=False)).numpy())
        return np.concatenate(out)

    for e in range(epochs):
        total = 0.0
        for _ in range(STEPS):
            total += float(step(tf.constant(batch(images, rng))))
        print("epoch %d/%d loss %.5f" % (e + 1, epochs, total / STEPS), flush=True)
        if (e + 1) % 20 == 0 or e + 1 == epochs:
            evaluate(predict, val, degrade)

    model.save_weights(os.path.join(out_dir, "lepton_sr.weights.h5"))
    # Calibrated on real Lepton frames, the camera's input.
    frames, _ = train.load_frames()
    sample = frames[np.random.default_rng(1).choice(len(frames), min(600, len(frames)), replace=False)]
    path = os.path.join(out_dir, "lepton_sr.tflite")
    export_int8(model, sample, path, train.H, train.W)
    print("saved", path, os.path.getsize(path), "bytes", flush=True)


if __name__ == "__main__":
    main()
