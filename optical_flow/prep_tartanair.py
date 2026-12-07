# Convert one TartanAir v1 environment/level (image_left.zip, flow_flow.zip, flow_mask.zip) into
# per-trajectory memory-mappable arrays at half resolution, reading straight from the zips
# (zipfile checks each member's CRC).
#
#   python -I prep_tartanair.py --image-zip X_image_left.zip --flow-zip X_flow_flow.zip \
#       --mask-zip X_flow_mask.zip --out datasets/tartanair [--workers 16]
#
# Output: <out>/<env>/<level>/<traj>/
#   images.npy uint8 [F,240,320,3] RGB (area resize of the 640x480 frames)
#   flow.npy float16 [P,240,320,2] (2x2 mean of the float32 flow, halved, so in output pixels)
#   mask.npy uint8 [P,240,320] (2x2 max of the raw mask values, not interpreted)
#   pairs.npy int32 [P,2] (row indices into images.npy of each flow's two frames)
#   frames.npy int32 [F] (original frame numbers)
import argparse
import io
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

H, W = 240, 320


def read_npy(z, name):
    return np.load(io.BytesIO(z.read(name)), allow_pickle=False)


def pool2(x, op):
    h, w = x.shape[:2]
    x = x.reshape(h // 2, 2, w // 2, 2, *x.shape[2:])
    return op(op(x, axis=3), axis=1)


def convert_traj(args):
    image_zip, flow_zip, mask_zip, traj, frames, flows, out_dir = args
    out_dir = Path(out_dir)
    if (out_dir / "pairs.npy").exists():
        return traj, len(frames), len(flows), "skip"
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    index = {f: i for i, f in enumerate(frames)}
    with zipfile.ZipFile(image_zip) as zi:
        images = np.lib.format.open_memmap(tmp / "images.npy", "w+", np.uint8, (len(frames), H, W, 3))
        for i, f in enumerate(frames):
            img = cv2.imdecode(np.frombuffer(zi.read(f"{traj}/image_left/{f:06d}_left.png"), np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None or img.shape != (480, 640, 3):
                raise ValueError(f"bad image {traj} {f}")
            images[i] = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        images.flush()
        del images
    pairs = np.array([(index[a], index[b]) for a, b in flows], np.int32)
    with zipfile.ZipFile(flow_zip) as zf, zipfile.ZipFile(mask_zip) as zm:
        flow = np.lib.format.open_memmap(tmp / "flow.npy", "w+", np.float16, (len(flows), H, W, 2))
        mask = np.lib.format.open_memmap(tmp / "mask.npy", "w+", np.uint8, (len(flows), H, W))
        for i, (a, b) in enumerate(flows):
            f = read_npy(zf, f"{traj}/flow/{a:06d}_{b:06d}_flow.npy")
            m = read_npy(zm, f"{traj}/flow/{a:06d}_{b:06d}_mask.npy")
            if f.shape != (480, 640, 2) or m.shape != (480, 640):
                raise ValueError(f"bad flow/mask shape {traj} {a}_{b}: {f.shape} {m.shape}")
            # Some masked pixels (mask 100 seen) hold garbage flow (up to 3.6e8). Zero it where
            # the mask flags the pixel, and refuse it anywhere else.
            f = f.astype(np.float32)
            bad = ~np.isfinite(f).all(-1) | (np.abs(f).max(-1) > 10000)
            if bad.any():
                if (m[bad] == 0).any():
                    raise ValueError(f"bad flow at unmasked pixels {traj} {a}_{b}")
                f[bad] = 0
            f = pool2(f, np.mean) * 0.5
            if not np.isfinite(f).all() or np.abs(f).max() > 65000:
                raise ValueError(f"flow out of float16 range {traj} {a}_{b}")
            flow[i] = f
            mask[i] = pool2(m, np.max)
        flow.flush(), mask.flush()
        del flow, mask
    np.save(tmp / "frames.npy", np.array(frames, np.int32))
    np.save(tmp / "pairs.npy", pairs)
    tmp.rename(out_dir)
    return traj, len(frames), len(flows), "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image-zip", type=Path, required=True)
    p.add_argument("--flow-zip", type=Path, required=True)
    p.add_argument("--mask-zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    frames, flows, masks = defaultdict(list), defaultdict(list), set()
    with zipfile.ZipFile(a.image_zip) as z:
        for n in z.namelist():
            m = re.fullmatch(r"(.+/P\d+)/image_left/(\d+)_left\.png", n)
            if m:
                frames[m[1]].append(int(m[2]))
    with zipfile.ZipFile(a.flow_zip) as z:
        for n in z.namelist():
            m = re.fullmatch(r"(.+/P\d+)/flow/(\d+)_(\d+)_flow\.npy", n)
            if m:
                flows[m[1]].append((int(m[2]), int(m[3])))
    with zipfile.ZipFile(a.mask_zip) as z:
        for n in z.namelist():
            m = re.fullmatch(r"(.+/P\d+)/flow/(\d+)_(\d+)_mask\.npy", n)
            if m:
                masks.add((m[1], int(m[2]), int(m[3])))

    jobs = []
    for traj in sorted(flows):
        fr = sorted(frames[traj])
        fl = sorted(flows[traj])
        have = set(fr)
        missing = [(x, y) for x, y in fl if x not in have or y not in have or (traj, x, y) not in masks]
        if missing:
            raise ValueError(f"{traj}: {len(missing)} flows without frames or masks, e.g. {missing[:3]}")
        jobs.append((str(a.image_zip), str(a.flow_zip), str(a.mask_zip), traj, fr, fl, str(a.out / traj)))
    print(f"{a.flow_zip.name}: {len(jobs)} trajectories, {sum(len(j[5]) for j in jobs)} flows", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for traj, nf, np_, status in ex.map(convert_traj, jobs):
            print(f"  {traj}: {nf} frames, {np_} flows {status}", flush=True)
    print(f"{a.flow_zip.name}: done", flush=True)


if __name__ == "__main__":
    main()
