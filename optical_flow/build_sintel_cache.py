# Build gray evaluation caches from the MPI Sintel training split (clean and final passes), in
# the same format as build_tartanair_cache.py, for comparing models on data none of them trained
# on. Frames (1024x436) and flow are resized to --size (default 376x160, so the validation center
# crop of flow_data, 229x160 cache pixels, covers the full frame height); flow is scaled to match.
# Pixels marked in training/invalid are left out (valid 0).
#
#   python -I build_sintel_cache.py --src datasets/sintel --out datasets/cache
#
# Output: <out>/sintel_{clean,final}_gray/{im0,im1}.npy uint8 [N,h,w], flow.npy float16
# [N,h,w,2], valid.npy uint8 [N,h,w], names.txt (scene/frame per row).
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_flo(path):
    with open(path, "rb") as f:
        if np.fromfile(f, np.float32, 1)[0] != 202021.25:
            raise ValueError(f"{path}: not a .flo file")
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True, help="unzipped MPI-Sintel-complete")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", default="376x160", help="stored WxH")
    a = p.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    train = a.src / "training"
    rows = []
    for scene in sorted(d.name for d in (train / "flow").iterdir()):
        for flo in sorted((train / "flow" / scene).glob("frame_*.flo")):
            i = int(flo.stem.split("_")[1])
            rows.append((scene, i))
    for render in ("clean", "final"):
        out = a.out / f"sintel_{render}_gray"
        out.mkdir(parents=True, exist_ok=True)
        n = len(rows)
        im0 = np.lib.format.open_memmap(out / "im0.npy", "w+", np.uint8, (n, h, w))
        im1 = np.lib.format.open_memmap(out / "im1.npy", "w+", np.uint8, (n, h, w))
        flow = np.lib.format.open_memmap(out / "flow.npy", "w+", np.float16, (n, h, w, 2))
        valid = np.lib.format.open_memmap(out / "valid.npy", "w+", np.uint8, (n, h, w))
        for j, (scene, i) in enumerate(rows):
            g = [cv2.imread(str(train / render / scene / f"frame_{k:04d}.png"), cv2.IMREAD_GRAYSCALE)
                 for k in (i, i + 1)]
            f = read_flo(train / "flow" / scene / f"frame_{i:04d}.flo")
            sh, sw = f.shape[:2]
            inv = cv2.imread(str(train / "invalid" / scene / f"frame_{i:04d}.png"), cv2.IMREAD_GRAYSCALE)
            v = np.ones((sh, sw), np.float32) if inv is None else (inv == 0).astype(np.float32)
            im0[j] = cv2.resize(g[0], (w, h), interpolation=cv2.INTER_AREA)
            im1[j] = cv2.resize(g[1], (w, h), interpolation=cv2.INTER_AREA)
            flow[j] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) * np.float32([w / sw, h / sh])
            valid[j] = cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA) > 0.999
        for x in (im0, im1, flow, valid):
            x.flush()
        (out / "names.txt").write_text("".join(f"{s}/{i:04d}\n" for s, i in rows))
        mag = np.linalg.norm(np.asarray(flow, np.float32), axis=-1)
        print(f"{out}: {n} pairs {w}x{h}; mean |flow| {mag.mean():.2f} px, valid {np.asarray(valid).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
