#!/usr/bin/env python3
"""Renders real Lepton frames upscaled 4x: bilinear on the left, then each int8
model, as on the camera.

Usage: render.py <model.tflite>[,<model.tflite>...] <out_dir> <recording.npz>[:frame,...]...

Without frame numbers, renders FRAMES frames spread over the recording.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from train import SCALE, tflite_predictor  # noqa: E402

FRAMES = 3


def colorize(t, lo, hi):
    gray = (np.clip((t - lo) / max(hi - lo, 0.1), 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def label(image, string):
    cv2.putText(image, string, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(image, string, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return image


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    paths = sys.argv[1].split(",")
    predictors = [tflite_predictor(p) for p in paths]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for arg in sys.argv[3:]:
        path, _, picks = arg.partition(":")
        temps = np.load(path)["temps"].astype(np.float32)
        if picks:
            picks = [int(k) for k in picks.split(",")]
        else:
            picks = np.linspace(0, len(temps) - 1, FRAMES + 2).astype(int)[1:-1]
        name = os.path.basename(path)[:-4]
        for k in picks:
            t = temps[k]
            h, w = t.shape
            lo, hi = np.percentile(t, (1, 99.5))
            bilinear = cv2.resize(t, (w * SCALE, h * SCALE), interpolation=cv2.INTER_LINEAR)
            panels = [label(colorize(bilinear, lo, hi), "bilinear")]
            for path, predict in zip(paths, predictors):
                name_ = os.path.basename(os.path.dirname(path)) or "model"
                panels.append(label(colorize(predict(t[None])[0], lo, hi), name_))
            image = np.concatenate(panels, 1)
            out = os.path.join(out_dir, "%s_%04d.png" % (name, k))
            cv2.imwrite(out, image)
            print(out, "%.1f to %.1f C" % (lo, hi))


if __name__ == "__main__":
    main()
