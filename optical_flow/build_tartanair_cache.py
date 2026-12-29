# Build training caches from the converted TartanAir trajectories (prep_tartanair.py): every
# --stride-th flow pair of each trajectory, the held-out environments in a separate validation
# cache. Gray at 320x240 by default; --color for RGB, --size WxH to resize.
#
#   python -I build_tartanair_cache.py --src datasets/tartanair --out datasets/cache \
#       [--stride 10] [--holdout office] [--val 1000] [--color] [--size 208x160] [--workers 16]
#
# Output: <out>/tartanair_{gray,rgb}[_WxH]_{train,val}/{im0,im1}.npy uint8 [N,h,w] gray or
# [N,h,w,3] RGB, flow.npy float16 [N,h,w,2], valid.npy uint8 [N,h,w] (1 where the TartanAir mask
# is 0, else 0: those pixels are left out of the loss; resized, a pixel is valid only if all of
# its source pixels are), names.txt (env/level/traj/pair per row).
# Prints how many pairs are dark (mean brightness < 20) and near-still (median |flow| < 0.25 px).
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def list_pairs(traj, stride, offset):
    pairs = np.load(traj / "pairs.npy", mmap_mode="r")
    return [(str(traj), int(i)) for i in range(offset % stride, len(pairs), stride)]


def write_chunk(args):
    out, start, rows, color, size = args
    im0 = np.load(f"{out}/im0.npy", mmap_mode="r+")
    im1 = np.load(f"{out}/im1.npy", mmap_mode="r+")
    flow = np.load(f"{out}/flow.npy", mmap_mode="r+")
    valid = np.load(f"{out}/valid.npy", mmap_mode="r+")
    stats = []
    cur, arrays = None, None
    for k, (traj, i) in enumerate(rows):
        if traj != cur:
            cur = traj
            t = Path(traj)
            arrays = {n: np.load(t / f"{n}.npy", mmap_mode="r")
                      for n in ("images", "flow", "mask", "pairs", "frames")}
        a, b = arrays["pairs"][i]
        g0, g1 = np.asarray(arrays["images"][a]), np.asarray(arrays["images"][b])
        if not color:
            g0, g1 = cv2.cvtColor(g0, cv2.COLOR_RGB2GRAY), cv2.cvtColor(g1, cv2.COLOR_RGB2GRAY)
        f = np.asarray(arrays["flow"][i])
        v = (np.asarray(arrays["mask"][i]) == 0).astype(np.uint8)
        if size:
            w, h = size
            sh, sw = f.shape[:2]
            g0 = cv2.resize(g0, (w, h), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(g1, (w, h), interpolation=cv2.INTER_AREA)
            f = cv2.resize(f.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * np.float32([w / sw, h / sh])
            v = (cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.999).astype(np.uint8)
        j = start + k
        im0[j], im1[j], flow[j], valid[j] = g0, g1, f, v
        speed = np.linalg.norm(f.astype(np.float32), axis=-1)
        stats.append((float(g0.mean()), float(np.median(speed[v > 0])) if v.any() else 0.0, float(v.mean())))
    for x in (im0, im1, flow, valid):
        x.flush()
    # env/level/traj/pair index
    names = [f"{'/'.join(Path(t).parts[-3:])}/{i}" for t, i in rows]
    return names, stats


def build(out, rows, workers, color=False, size=None):
    out.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    w, h = size if size else (320, 240)
    for k in ("im0", "im1"):
        np.lib.format.open_memmap(out / f"{k}.npy", "w+", np.uint8, (n, h, w, 3) if color else (n, h, w))
    np.lib.format.open_memmap(out / "flow.npy", "w+", np.float16, (n, h, w, 2))
    np.lib.format.open_memmap(out / "valid.npy", "w+", np.uint8, (n, h, w))
    chunk = 500
    jobs = [(str(out), s, rows[s:s + chunk], color, size) for s in range(0, n, chunk)]
    names, stats = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (nm, st) in enumerate(ex.map(write_chunk, jobs)):
            names += nm
            stats += st
            print(f"  {out.name}: {min((i + 1) * chunk, n)}/{n}", flush=True)
    (out / "names.txt").write_text("".join(x + "\n" for x in names))
    s = np.array(stats)
    print(f"{out.name}: {n} pairs; dark (mean < 20) {np.mean(s[:, 0] < 20):.1%}, "
          f"very dark (< 8) {np.mean(s[:, 0] < 8):.1%}; near-still (median |flow| < 0.25 px) "
          f"{np.mean(s[:, 1] < 0.25):.1%}; valid pixels {s[:, 2].mean():.1%}; "
          f"brightness p1/p50 {np.percentile(s[:, 0], 1):.0f}/{np.percentile(s[:, 0], 50):.0f}; "
          f"median speed p50/p99 {np.percentile(s[:, 1], 50):.2f}/{np.percentile(s[:, 1], 99):.2f} px",
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10, help="every stride-th pair of a trajectory")
    p.add_argument("--holdout", nargs="*", default=["office"], help="environments for validation")
    p.add_argument("--val", type=int, default=1000, help="validation pairs, spread over the holdout")
    p.add_argument("--color", action="store_true", help="RGB frames (default gray)")
    p.add_argument("--size", help="WxH output size (default the converted 320x240)")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    size = tuple(map(int, a.size.split("x"))) if a.size else None
    tag = ("rgb" if a.color else "gray") + (f"_{a.size}" if a.size else "")

    trajs = sorted(t for t in a.src.glob("*/*/P*") if (t / "pairs.npy").exists())
    rng = np.random.default_rng(0)
    train, val = [], []
    for t in trajs:
        env = t.parts[-3]
        if env in a.holdout:
            val += list_pairs(t, 1, 0)
        else:
            train += list_pairs(t, a.stride, int(rng.integers(a.stride)))
    val = [val[i] for i in np.sort(rng.choice(len(val), min(a.val, len(val)), replace=False))]
    print(f"{len(trajs)} trajectories; train {len(train)} pairs (stride {a.stride}), "
          f"val {len(val)} pairs from {a.holdout}", flush=True)
    build(a.out / f"tartanair_{tag}_val", val, a.workers, a.color, size)
    build(a.out / f"tartanair_{tag}_train", train, a.workers, a.color, size)


if __name__ == "__main__":
    main()
