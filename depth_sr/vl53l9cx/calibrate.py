#!/usr/bin/env python3
"""Calibrates the VL53L9CX to the color sensor from captures of ordinary scenes.

Usage: calibrate.py [calib/*.npz]

Zones are projected into the color image using their (radial) depth. The
focal length, distortion, rotation and translation that best align the edges
of the zones (IR and depth) with the edges of the color image are found.
Writes calib.json, which is validated on scenes that were left out.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 54, 42
CW, CH = 640, 400
# Slope per zone, from the 55 degree horizontal FoV. The zones are square.
PITCH = np.tan(np.radians(55.0 / 2)) / (W / 2)
SS = 3              # Samples per zone (per axis).
# Focal length, zone distortion, rotation, translation, vertical scale, color
# optical center offset (pixels), and zone optical center offset (slopes).
NAMES = ("f", "k1", "rx", "ry", "rz", "tx", "ty", "a", "cx", "cy", "x0", "y0")
START = np.array([470.0, 0.35, 0.0, 0.0, 0.0, 8.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
STEP = np.array([40.0, 0.1, 0.06, 0.06, 0.03, 15.0, 15.0, 0.03, 10.0, 10.0, 0.02, 0.02])
# Expected spread of each parameter around START, a weak prior.
PRIOR = np.array([100.0, 0.3, 0.1, 0.1, 0.1, 10.0, 10.0, 0.04, 20.0, 20.0, 0.04, 0.04])
PRIOR_WEIGHT = 0.0005
MIN_DEPTH = 150
MAX_JITTER = 20     # Max depth jitter of a scene in mm.


def zone_rays(x, y):
    """Undistorted ray slopes of the zone coordinates, zone centers are integers."""
    X = (np.asarray(x) + 0.5 - W / 2) * PITCH
    Y = (np.asarray(y) + 0.5 - H / 2) * PITCH
    return np.stack([X, Y], -1)


def project(params, rays, depth):
    f, k1, rx, ry, rz, tx, ty, a, cx, cy, x0, y0 = params
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz]))
    # The zones have the distortion (barrel), and depth is radial.
    xy = rays - np.array([x0, y0])
    xy = xy * (1 + k1 * (xy ** 2).sum(-1, keepdims=True))
    p = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
    p *= (depth / np.linalg.norm(p, axis=-1))[..., None]
    p = p @ R.T + np.array([tx, ty, 0.0])
    u, v = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    return CW / 2 - 0.5 + cx + f * u, CH / 2 - 0.5 + cy + f * a * v


def grad(image, sigma):
    g = cv2.GaussianBlur(image, (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def local_norm(g, sigma):
    """Equalizes the edge strength over the image, so a few strong edges don't win."""
    mean = cv2.GaussianBlur(g, (0, 0), sigma)
    return np.minimum(g / (mean + 0.1 * g.mean() + 1e-6), 4.0)


class Scene:
    def __init__(self, path):
        data = np.load(path)
        self.path = path
        self.name = os.path.basename(path)[:-4]
        depth = np.median(data["planes"][..., 0], axis=0).astype(np.float32)
        signal = data["planes"][..., 1].mean(axis=0)
        self.color = data["color"]
        self.jitter = float(np.median(data["planes"][..., 0].std(axis=0)))

        # Reflectivity, without the falloff with the distance.
        logr = np.log(np.maximum(signal * (depth / 1000) ** 2, 1e-3)).astype(np.float32)
        logr = np.clip(logr, np.median(logr) - 3, np.median(logr) + 3)
        logd = np.log(np.maximum(depth, MIN_DEPTH))

        def up(image):
            return cv2.resize(image, (W * SS, H * SS), interpolation=cv2.INTER_CUBIC)

        gi = local_norm(grad(up(logr), SS * 0.6), SS * 6)
        gd = local_norm(grad(up(logd), SS * 0.6), SS * 6)
        self.edges = np.maximum(gi, gd)
        # Edges belong to the near surface, which occludes the far one.
        near = cv2.erode(depth, np.ones((3, 3), np.uint8))
        ys, xs = np.mgrid[0:H * SS, 0:W * SS]
        x, y = (xs + 0.5) / SS - 0.5, (ys + 0.5) / SS - 0.5
        self.rays = zone_rays(x, y)
        self.depth = cv2.resize(near, (W * SS, H * SS), interpolation=cv2.INTER_NEAREST)
        self.valid = depth.min() >= 0 and cv2.resize((near > MIN_DEPTH).astype(np.uint8), (W * SS, H * SS),
                                                     interpolation=cv2.INTER_NEAREST) > 0
        lab = cv2.cvtColor(self.color, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.levels = {}
        for sigma in (12, 6, 3.5):
            g = sum(grad(lab[..., i], sigma * 0.7) for i in range(3))
            self.levels[sigma] = local_norm(g, sigma * 6)
        self.zones = depth, signal

    def score(self, params, sigma):
        u, v = project(params, self.rays, self.depth)
        inside = self.valid & (u > 4) & (u < CW - 5) & (v > 4) & (v < CH - 5)
        if inside.mean() < 0.3:
            return -1.0
        warped = cv2.remap(self.levels[sigma], u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        a, b = self.edges[inside], warped[inside]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def total(params, scenes, sigma):
    prior = PRIOR_WEIGHT * (((params - START) / PRIOR) ** 2).sum()
    return prior - np.mean([s.score(params, sigma) for s in scenes])


def fit(scenes, verbose=False):
    best = None
    rng = np.random.default_rng(0)
    # Coarse search on blurred edges, then refine.
    starts = [START + STEP * rng.uniform(-1.5, 1.5, len(START)) * (np.arange(len(START)) != 1) for _ in range(150)]
    starts = sorted(starts, key=lambda p: total(p, scenes, 12))[:6]
    for p in starts:
        for sigma in (12, 6, 3.5):
            scale = {12: 0.5, 6: 0.2, 3.5: 0.08}[sigma]
            simplex = np.vstack([p] + [p + np.eye(len(p))[i] * STEP * scale for i in range(len(p))])
            r = minimize(total, p, args=(scenes, sigma), method="Nelder-Mead",
                         options={"initial_simplex": simplex, "maxiter": 400, "xatol": 1e-4, "fatol": 1e-5})
            p = r.x
        if verbose:
            print("  score %.4f" % -r.fun, " ".join("%s %.4g" % v for v in zip(NAMES, p)), flush=True)
        if best is None or r.fun < best.fun:
            best = r
    return best.x, -best.fun


def main():
    paths = sorted(sys.argv[1:] or glob.glob(os.path.join(HERE, "calib", "*.npz")))
    scenes = []
    for path in paths:
        scene = Scene(path)
        # Windows and mirrors have unstable depth.
        if scene.jitter > MAX_JITTER:
            print("skipping %s, depth jitter %.0f mm" % (scene.name, scene.jitter))
        else:
            scenes.append(scene)

    print("fit on all %d scenes:" % len(scenes))
    params, score = fit(scenes, verbose=True)
    for s in scenes:
        print("  %s: %.3f" % (s.path, s.score(params, 3.5)))

    # Two halves, fit independently, must agree on where the zones land, and
    # each must score the other's scenes as well as a fit on all of them.
    halves = [fit(scenes[i::2])[0] for i in range(2)]
    for i in range(2):
        other = scenes[1 - i::2]
        print("half %d:" % i, " ".join("%s %.4g" % v for v in zip(NAMES, halves[i])))
        print("  score on the other half: %.4f, of the full fit: %.4f" % (
            -total(halves[i], other, 3.5), -total(params, other, 3.5)))
    grid = np.stack(np.meshgrid(np.linspace(2, W - 3, 9), np.linspace(2, H - 3, 7)), -1)
    rays = zone_rays(grid[..., 0], grid[..., 1])
    for depth in (400, 1000, 3000):
        d = np.full(grid.shape[:2], float(depth))
        (u0, v0), (u1, v1) = project(halves[0], rays, d), project(halves[1], rays, d)
        e = np.hypot(u0 - u1, v0 - v1)
        print("halves differ at %d mm: mean %.1f max %.1f color pixels" % (depth, e.mean(), e.max()))

    with open(os.path.join(HERE, "calib.json"), "w") as f:
        json.dump(dict(zip(NAMES, params), pitch=PITCH, color_size=(CW, CH), score=score), f, indent=2)


if __name__ == "__main__":
    main()
