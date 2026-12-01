# Builds VL53L9CX-like training data from the Hypersim subset, which has exact edges.
# Usage: python -I prep_hypersim.py <hypersim_dir> <out_dir> [misalign]
import glob
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import prep
from prep import OH, OW, SCALE, SUB, ZH, ZW

TRAIN_CROPS, VAL_CROPS = 8, 3
MISALIGN = 1.5          # Max color misalignment, in output pixels (4 per zone).
rng = np.random.default_rng(0)


def sample(color, depth):
    h, w = depth.shape
    cw = int(rng.integers(int(w * 0.5), int(min(w, h * OW / OH)) + 1))
    ch = cw * OH // OW
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    c, d = color[y:y + ch, x:x + cw], depth[y:y + ch, x:x + cw].astype(np.float32)
    valid = d > 0
    d = np.where(valid, d * np.exp(rng.uniform(np.log(0.12), np.log(1.2))), 10000.0).astype(np.float32)
    zones = prep.simulate(cv2.resize(d, (ZW * SUB, ZH * SUB), interpolation=cv2.INTER_NEAREST))
    target = np.minimum(cv2.resize(d, (OW, OH), interpolation=cv2.INTER_NEAREST), 10000.0)
    valid = cv2.resize(valid.astype(np.uint8), (OW, OH), interpolation=cv2.INTER_NEAREST)
    a = np.eye(2, 3, dtype=np.float32)
    a[:, :2] += rng.normal(0, 0.003 * (MISALIGN > 0), (2, 2))
    a[:, 2] = rng.uniform(-MISALIGN, MISALIGN, 2) - (a[:, :2] - np.eye(2)) @ np.array([OW / 2, OH / 2])
    c = cv2.resize(c, (OW, OH), interpolation=cv2.INTER_AREA)
    c = cv2.warpAffine(c, a, (OW, OH), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        zones, target, valid, c = (np.flip(t, 1) for t in (zones, target, valid, c))
    return zones, c, target, valid


def main():
    global MISALIGN
    src, dst = sys.argv[1], sys.argv[2]
    MISALIGN = float(sys.argv[3]) if len(sys.argv) > 3 else MISALIGN
    os.makedirs(dst, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(src, "*.png")))
    scene = lambda p: "_".join(os.path.basename(p).split("_")[:3])
    scenes = sorted({scene(p) for p in paths})
    val_scenes = set(scenes[::12])
    for name, crops in (("val", VAL_CROPS), ("train", TRAIN_CROPS)):
        ids = [p for p in paths if (scene(p) in val_scenes) == (name == "val")]
        rng.shuffle(ids)
        n = len(ids) * crops
        out = {k: np.lib.format.open_memmap(os.path.join(dst, "%s_%s.npy" % (name, k)), "w+", t, (n, *s)) for k, t, s in (
            ("zones", np.float32, (ZH, ZW)), ("color", np.uint8, (OH, OW, 3)),
            ("target", np.float16, (OH, OW)), ("valid", np.uint8, (OH, OW)))}
        k = 0
        for j, path in enumerate(ids):
            depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            color = cv2.imread(path[:-4] + ".jpg")[..., ::-1]
            for _ in range(crops):
                for key, value in zip(("zones", "color", "target", "valid"), sample(color, depth)):
                    out[key][k] = value
                k += 1
            if j % 500 == 0:
                print(name, j, len(ids), flush=True)


if __name__ == "__main__":
    main()
