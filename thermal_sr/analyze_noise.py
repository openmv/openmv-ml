#!/usr/bin/env python3
"""Measures the Lepton's noise from still recordings.

Usage: analyze_noise.py <recording.npz>...

The camera and the scene must not move. Per recording, on the longest stretch
without a flat-field correction (FFC):
  temporal   std of each pixel over time (median), after removing the drift
             of the whole frame
  t_columns  std of the mean of each column over time (stripes that change
             every frame), and t_rows the same for rows
  drift      std of the mean of the frames over time
  fpn        std of the fixed pattern: the mean frame minus a blur of it
  columns    std of the mean of each column of the fixed pattern
  rows       std of the mean of each row of the fixed pattern
and, across each FFC, the std of the change of the fixed pattern.
The fixed pattern numbers include the scene's own detail, so they're only
meaningful on a plain wall.

Also prints the temporal noise by temperature, and writes the medians over
all recordings to noise.json, for the simulator.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from check import ffc_events, repeated  # noqa: E402

PATTERN_SIGMA = 3.0  # Blur that separates the fixed pattern from the scene, in pixels.
MIN_FRAMES = 10


def unique(temps):
    """Drops the frames that repeat the previous one."""
    keep = np.concatenate([[True], ~repeated(temps)])
    return temps[keep]


def segments(temps):
    """Splits a recording at its FFCs."""
    cuts = [0] + ffc_events(temps) + [len(temps)]
    return [temps[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def pattern(frames):
    mean = frames.mean(axis=0)
    return mean - cv2.GaussianBlur(mean, (0, 0), PATTERN_SIGMA)


def measure(temps):
    parts = [unique(s) for s in segments(temps)]
    parts = [p for p in parts if len(p) >= MIN_FRAMES]
    if not parts:
        return None
    frames = max(parts, key=len).astype(np.float64)
    drift = frames.mean(axis=(1, 2))
    steady = frames - drift[:, None, None]
    fpn = pattern(frames)
    change = steady - steady.mean(axis=0)
    result = {
        "frames": len(frames),
        "temporal": float(np.median(steady.std(axis=0))),
        "t_columns": float(change.mean(axis=1).std()),
        "t_rows": float(change.mean(axis=2).std()),
        "drift": float(drift.std()),
        "fpn": float(fpn.std()),
        "columns": float(fpn.mean(axis=0).std()),
        "rows": float(fpn.mean(axis=1).std()),
    }
    # How much the fixed pattern changes at each FFC.
    changes = [float((pattern(b.astype(np.float64)) - pattern(a.astype(np.float64))).std())
               for a, b in zip(parts[:-1], parts[1:])]
    if changes:
        result["ffc_change"] = float(np.median(changes))
    # Temporal noise by temperature, in 5 C bins.
    mean = frames.mean(axis=0)
    std = steady.std(axis=0)
    bins = {}
    for t in np.unique(np.floor(mean / 5) * 5):
        sel = (mean >= t) & (mean < t + 5)
        if sel.sum() >= 50:
            bins["%.0f" % t] = float(np.median(std[sel]))
    result["by_temp"] = bins
    return result


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    results = []
    for path in sys.argv[1:]:
        r = measure(np.load(path)["temps"])
        name = os.path.basename(path)
        if r is None:
            print("%s: too few frames without an FFC" % name)
            continue
        results.append(r)
        print("%s: %d frames, temporal %.3f C (columns %.3f, rows %.3f), drift %.3f C, "
              "fpn %.3f C (columns %.3f, rows %.3f)%s" % (
                  name, r["frames"], r["temporal"], r["t_columns"], r["t_rows"], r["drift"], r["fpn"],
                  r["columns"], r["rows"],
            ", ffc change %.3f C" % r["ffc_change"] if "ffc_change" in r else ""))
        print("  temporal by temperature:", "  ".join("%s C: %.3f" % kv for kv in r["by_temp"].items()))
    if not results:
        return
    keys = ("temporal", "t_columns", "t_rows", "drift", "fpn", "columns", "rows", "ffc_change")
    summary = {k: float(np.median([r[k] for r in results if k in r])) for k in keys
               if any(k in r for r in results)}
    print("median:", "  ".join("%s %.3f C" % kv for kv in summary.items()))
    with open(os.path.join(HERE, "noise.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
