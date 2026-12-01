#!/usr/bin/env python3
"""Measures the Lepton's blur from still recordings of a straight edge.

Usage: analyze_blur.py <recording.npz>...

Averages the frames, finds the strongest straight edge, and fits the
temperature across it with a step blurred by a Gaussian. The blur's sigma is
in Lepton pixels. A slightly slanted edge gives samples at many sub-pixel
offsets, so the fit is finer than a pixel. Writes the median to blur.json,
for the simulator.
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from analyze_noise import unique  # noqa: E402

BAND = 6.0          # Distance from the edge that is fitted, in pixels.
EDGE_FRACTION = 0.5  # Gradients above this fraction of the strongest belong to the edge.


def find_edge(image):
    """Returns a point on the edge, its unit normal and its extent along the edge."""
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > EDGE_FRACTION * np.percentile(mag, 99.9))
    w = mag[ys, xs]
    pts = np.stack([xs, ys], 1).astype(np.float64)
    center = (pts * w[:, None]).sum(0) / w.sum()
    cov = np.cov((pts - center).T, aweights=w)
    _, vecs = np.linalg.eigh(cov)
    tangent = vecs[:, 1]
    normal = np.array([-tangent[1], tangent[0]])
    along = (pts[:, 0] - center[0]) * tangent[0] + (pts[:, 1] - center[1]) * tangent[1]
    return center, normal, tangent, (along.min(), along.max())


def step(d, lo, hi, offset, sigma):
    return lo + (hi - lo) * 0.5 * (1 + erf((d - offset) / (np.sqrt(2) * sigma)))


def measure(temps):
    image = unique(temps).astype(np.float64).mean(axis=0)
    center, normal, tangent, (a0, a1) = find_edge(image)
    ys, xs = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64) - center
    d = pts[:, 0] * normal[0] + pts[:, 1] * normal[1]
    along = pts[:, 0] * tangent[0] + pts[:, 1] * tangent[1]
    # Away from the ends of the edge, where it may bend or stop.
    margin = 0.1 * (a1 - a0)
    sel = (np.abs(d) < BAND) & (along > a0 + margin) & (along < a1 - margin)
    d, t = d[sel], image.ravel()[sel]
    lo, hi = np.percentile(t, (5, 95))
    if d[t > (lo + hi) / 2].mean() < d[t <= (lo + hi) / 2].mean():
        d = -d  # Hot on the positive side.
    p, _ = curve_fit(step, d, t, p0=(lo, hi, 0.0, 0.8))
    residual = float(np.std(t - step(d, *p)))
    angle = float(np.degrees(np.arctan2(tangent[0], tangent[1])))
    return {"sigma": float(abs(p[3])), "contrast": float(p[1] - p[0]), "residual": residual,
            "angle": angle, "samples": int(sel.sum())}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sigmas = []
    for path in sys.argv[1:]:
        r = measure(np.load(path)["temps"])
        name = os.path.basename(path)
        # A slant of less than a degree samples few sub-pixel offsets.
        slant = min(abs(r["angle"]) % 90, 90 - abs(r["angle"]) % 90)
        print("%s: sigma %.2f px, contrast %.1f C, fit residual %.3f C, edge angle %.1f deg, %d samples%s" % (
            name, r["sigma"], r["contrast"], r["residual"], r["angle"], r["samples"],
            "  (edge within 1 degree of the pixel grid, less precise)" if slant < 1 else ""))
        sigmas.append(r["sigma"])
    print("median sigma: %.2f px" % np.median(sigmas))
    with open(os.path.join(HERE, "blur.json"), "w") as f:
        json.dump({"sigma": float(np.median(sigmas))}, f, indent=2)


if __name__ == "__main__":
    main()
