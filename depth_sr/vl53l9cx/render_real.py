# Runs a model on real captures: color, zones, bilinear, model with and without color.
# Usage: python -I render_real.py <model.tflite> <out.png> <capture.npz>...
import json
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import train as t

PITCH = np.tan(np.radians(55.0 / 2)) / (t.ZW / 2)


def warp_color(color, zones, p):
    """Samples the color image at each output pixel, as seen by the zones."""
    ys, xs = np.mgrid[0:t.OH, 0:t.OW]
    x, y = (xs + 0.5) / t.SCALE, (ys + 0.5) / t.SCALE
    rays = np.stack([(x - t.ZW / 2) * PITCH, (y - t.ZH / 2) * PITCH], -1) - [p["x0"], p["y0"]]
    xy = rays * (1 + p["k1"] * (rays ** 2).sum(-1, keepdims=True))
    d = cv2.resize(zones, (t.OW, t.OH), interpolation=cv2.INTER_LINEAR)
    q = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
    q *= (np.maximum(d, 100) / np.linalg.norm(q, axis=-1))[..., None]
    R, _ = cv2.Rodrigues(np.array([p["rx"], p["ry"], p["rz"]]))
    q = q @ R.T + [p["tx"], p["ty"], 0]
    h, w = color.shape[:2]
    u = w / 2 - 0.5 + p["cx"] + p["f"] * q[..., 0] / q[..., 2]
    v = h / 2 - 0.5 + p["cy"] + p["f"] * p["a"] * q[..., 1] / q[..., 2]
    return cv2.remap(cv2.GaussianBlur(color, (0, 0), 0.8), u.astype(np.float32), v.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    model, out, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    with open(os.path.join(HERE, "calib.json")) as f:
        p = json.load(f)
    predict = t.tflite_predictor(model, "_color" in os.path.basename(model))
    rows = []
    for path in paths:
        data = np.load(path)
        zones = data["planes"][-1][..., 0].astype(np.float32)  # One frame, as on the camera.
        color = warp_color(data["color"], zones, p)
        rgb = color[..., ::-1].astype(np.float32)[None] / 255
        with_c = predict(zones[None], rgb)[0]
        without = predict(zones[None], np.zeros_like(rgb))[0]
        bil = cv2.resize(zones, (t.OW, t.OH), interpolation=cv2.INTER_LINEAR)
        near = cv2.resize(zones, (t.OW, t.OH), interpolation=cv2.INTER_NEAREST)
        lo, hi = np.percentile(zones, (2, 98))
        lo, hi = np.log(max(lo, 50)), np.log(max(hi, lo * 1.1))
        tint = lambda m: cv2.applyColorMap(255 - (np.clip((np.log(np.maximum(m, 1)) - lo) / (hi - lo), 0, 1) * 255)
                                           .astype(np.uint8), cv2.COLORMAP_TURBO)
        rows.append(np.hstack([color, tint(near), tint(bil), tint(without), tint(with_c)]))
    cv2.imwrite(out, cv2.resize(np.vstack(rows), None, fx=1.8, fy=1.8, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
