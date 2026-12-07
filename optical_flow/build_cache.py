# Build a compact, RAM-loadable training cache from the AutoFlow shards (prep_autoflow.py):
# frames area-resized by --scale (optionally to gray), flow resized the same way and scaled.
#
#   python -I build_cache.py --src datasets/autoflow --out datasets/cache/autoflow_s050_gray \
#       --scale 0.5 --gray [--workers 16]
#
# Output: <out>/{im0,im1}.npy uint8 [N,h,w] (gray) or [N,h,w,3] (RGB), flow.npy float16 [N,h,w,2],
# names.txt (part/shard/sample per row, in the same order).
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def resize_shard(args):
    shard, out, start, scale, gray = args
    im0 = np.load(f"{shard}/im0.npy", mmap_mode="r")
    im1 = np.load(f"{shard}/im1.npy", mmap_mode="r")
    flow = np.load(f"{shard}/flow.npy", mmap_mode="r")
    o0 = np.load(f"{out}/im0.npy", mmap_mode="r+")
    o1 = np.load(f"{out}/im1.npy", mmap_mode="r+")
    of = np.load(f"{out}/flow.npy", mmap_mode="r+")
    h, w = of.shape[1:3]
    for i in range(im0.shape[0]):
        for src, dst in ((im0, o0), (im1, o1)):
            img = cv2.resize(np.asarray(src[i]), (w, h), interpolation=cv2.INTER_AREA)
            dst[start + i] = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if gray else img
        f = cv2.resize(np.asarray(flow[i], np.float32), (w, h), interpolation=cv2.INTER_AREA)
        of[start + i] = f * np.float32([w / flow.shape[2], h / flow.shape[1]])
    for a in (o0, o1, of):
        a.flush()
    names = (Path(shard) / "names.txt").read_text().split()
    return [f"{Path(shard).parent.name}/{Path(shard).name}/{n}" for n in names]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--size", help="WxH output size instead of --scale (the aspect ratio may change)")
    p.add_argument("--gray", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    shards = sorted(str(s) for s in a.src.glob("*/shard_*") if (s / "names.txt").exists())
    sizes = [np.load(f"{s}/flow.npy", mmap_mode="r").shape for s in shards]
    n = sum(s[0] for s in sizes)
    h, w = round(sizes[0][1] * a.scale), round(sizes[0][2] * a.scale)
    if a.size:
        w, h = map(int, a.size.split("x"))
    a.out.mkdir(parents=True, exist_ok=True)
    img_shape = (n, h, w) if a.gray else (n, h, w, 3)
    for k in ("im0", "im1"):
        np.lib.format.open_memmap(a.out / f"{k}.npy", "w+", np.uint8, img_shape)
    np.lib.format.open_memmap(a.out / "flow.npy", "w+", np.float16, (n, h, w, 2))
    starts = np.cumsum([0] + [s[0] for s in sizes[:-1]])
    print(f"{len(shards)} shards, {n} samples -> {a.out} at {h}x{w}{' gray' if a.gray else ''}", flush=True)
    names = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, nm in enumerate(ex.map(resize_shard, [(s, str(a.out), int(st), a.scale, a.gray)
                                                     for s, st in zip(shards, starts)])):
            names += nm
            print(f"  {i + 1}/{len(shards)}", flush=True)
    (a.out / "names.txt").write_text("".join(x + "\n" for x in names))
    print("done", flush=True)


if __name__ == "__main__":
    main()
