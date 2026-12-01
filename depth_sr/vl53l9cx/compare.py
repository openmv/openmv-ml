# Compares the depth-only and color models on real captures.
# Usage: python -I compare.py <out.png> <capture.npz>...
import json
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import train as t
import render_real as r

SIZE = 2.2


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    with open(os.path.join(HERE, "calib.json")) as f:
        calib = json.load(f)
    depth_only = t.tflite_predictor("models/hypersim/vl53l9cx_sr.tflite", False)
    with_color = t.tflite_predictor("models/hypersim/vl53l9cx_sr_color.tflite", True)
    rows = []
    for path in paths:
        data = np.load(path)
        zones = data["planes"][-1][..., 0].astype(np.float32)
        color = r.warp_color(data["color"], zones, calib)
        a = depth_only(zones[None], None)[0]
        b = with_color(zones[None], color[..., ::-1].astype(np.float32)[None] / 255)[0]
        raw = cv2.resize(zones, (t.OW, t.OH), interpolation=cv2.INTER_NEAREST)
        lo, hi = np.percentile(zones, (2, 98))
        lo, hi = np.log(max(lo, 50)), np.log(max(hi, lo * 1.1))
        tint = lambda m: cv2.applyColorMap(255 - (np.clip((np.log(np.maximum(m, 1)) - lo) / (hi - lo), 0, 1) * 255)
                                           .astype(np.uint8), cv2.COLORMAP_TURBO)
        # Where they differ by more than 5%, in white.
        diff = (np.abs(a - b) > 0.05 * np.minimum(a, b)).astype(np.uint8) * 255
        rows.append(np.hstack([color, tint(raw), tint(a), tint(b), cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)]))
        print(os.path.basename(path), "differ in %.1f%% of the pixels" % (diff.mean() / 2.55))
    image = cv2.resize(np.vstack(rows), None, fx=SIZE, fy=SIZE, interpolation=cv2.INTER_NEAREST)
    for i, name in enumerate(("color", "raw zones", "depth only", "with color", "difference")):
        cv2.putText(image, name, (int(i * t.OW * SIZE) + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(image, name, (int(i * t.OW * SIZE) + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(out, image)


if __name__ == "__main__":
    main()
