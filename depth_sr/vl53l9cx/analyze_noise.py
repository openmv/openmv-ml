#!/usr/bin/env python3
"""Measures the noise and holes of the VL53L9CX from still recordings.

Usage: analyze_noise.py [noise/*.npz]
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    st = np.load(path)["planes"].astype(np.float64)
    depth, signal, ambient, spads = [st[..., i] for i in range(4)]
    # Second differences of the frames cancel slow camera movement.
    second = depth[2:] - 2 * depth[1:-1] + depth[:-2]
    noise = 1.4826 * np.median(np.abs(second), axis=0) / np.sqrt(6)
    first = 1.4826 * np.median(np.abs(np.diff(depth, axis=0)), axis=0) / np.sqrt(2)
    m = np.median(depth, axis=0)
    kernel = np.ones((3, 3))
    step = cv2.dilate(m, kernel) - cv2.erode(m, kernel)
    return {
        "depth": m, "noise": noise, "first": first, "step": step / np.maximum(m, 1),
        "drift": np.abs(np.median(depth[-10:], 0) - np.median(depth[:10], 0)),
        "holes": (depth == 0).mean(axis=0),
        "photons": (signal * spads).mean(axis=0), "ambient": (ambient * spads).mean(axis=0),
        "signal": signal.mean(axis=0), "spads": spads.mean(axis=0), "frames": len(st),
        "outliers": (np.abs(depth - m) > 0.1 * m + 30).mean(axis=0),
    }


def main():
    paths = sorted(sys.argv[1:] or glob.glob(os.path.join(HERE, "noise", "*.npz")))
    all_zones = []
    for path in paths:
        r = load(path)
        flat = r["step"] < 0.06
        print("%s %3d frames depth %5d/%5d/%5d flat %2.0f%% noise flat %5.1f edge %5.1f drift %4.1f mm "
              "holes %.2f%% outliers %.2f%% ambient %.1f" % (
                  os.path.basename(path)[:-4], r["frames"], *np.percentile(r["depth"], (5, 50, 95)),
                  flat.mean() * 100, np.median(r["noise"][flat]), np.median(r["noise"][~flat]) if (~flat).any() else 0,
                  np.median(r["drift"][flat]), r["holes"].mean() * 100, r["outliers"].mean() * 100,
                  np.median(r["ambient"])))
        all_zones.append(np.stack([r[k].ravel() for k in (
            "depth", "photons", "ambient", "spads", "noise", "step", "holes", "outliers", "signal")], -1))
    z = np.concatenate(all_zones)
    flat = z[:, 5] < 0.06
    f = z[flat & (z[:, 0] > 0)]
    print("\nnoise of %d flat zones, by photons:" % len(f))
    q = np.quantile(f[:, 1], np.linspace(0, 1, 11))
    for lo, hi in zip(q[:-1], q[1:]):
        k = f[(f[:, 1] >= lo) & (f[:, 1] <= hi)]
        print("  photons %7.0f..%7.0f depth %5d noise median %5.1f p90 %5.1f mm outliers %.2f%% holes %.2f%%" % (
            lo, hi, np.median(k[:, 0]), np.median(k[:, 4]), np.percentile(k[:, 4], 90),
            k[:, 7].mean() * 100, k[:, 6].mean() * 100))
    y = np.log(np.maximum(f[:, 4], 0.3))
    for name, cols in (("depth", [0]), ("photons", [1]), ("photons+ambient", [1, 2]), ("photons+ambient+depth", [1, 2, 0]),
                       ("signal", [8]), ("signal+depth", [8, 0])):
        a = np.column_stack([np.log(f[:, c] + 1) for c in cols] + [np.ones(len(f))])
        c, *_ = np.linalg.lstsq(a, y, rcond=None)
        print("  log noise vs %-22s R2 %.2f" % (name, 1 - ((y - a @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
              c.round(2))
    print("\nedges: %.0f%% of zones, noise median %.1f mm, outliers %.2f%%, holes %.2f%%" % (
        (~flat).mean() * 100, np.median(z[~flat, 4]), z[~flat, 7].mean() * 100, z[~flat, 6].mean() * 100))


if __name__ == "__main__":
    main()
