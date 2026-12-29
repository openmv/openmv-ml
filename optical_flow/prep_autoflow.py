# Convert one AutoFlow zip (static_40k_png_<k>_of_4.zip) into shards of memory-mappable arrays,
# reading straight from the zip (zipfile checks each member's CRC).
#
#   python -I prep_autoflow.py --zip static_40k_png_1_of_4.zip --out datasets/autoflow [--workers 16]
#
# Output: <out>/<zip stem>/shard_NNN/{im0,im1}.npy uint8 [N,448,576,3] RGB, flow.npy float16
# [N,448,576,2] (forward flow im0 -> im1, pixels), names.txt (sample folder per row).
import argparse
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SHARD = 1000
FLO_MAGIC = 202021.25


def read_png(z, name):
    img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode {name}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_flo(z, name):
    raw = z.read(name)
    magic = np.frombuffer(raw, np.float32, 1)[0]
    w, h = np.frombuffer(raw, np.int32, 2, 4)
    if magic != FLO_MAGIC or len(raw) != 12 + w * h * 8:
        raise ValueError(f"bad .flo {name}")
    return np.frombuffer(raw, np.float32, h * w * 2, 12).reshape(h, w, 2)


def write_shard(args):
    zip_path, out_dir, samples = args
    out_dir = Path(out_dir)
    done = out_dir / "names.txt"
    if done.exists():
        return out_dir.name, len(samples), "skip"
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        first = read_png(z, samples[0] + "im0.png")
        h, w = first.shape[:2]
        n = len(samples)
        im0 = np.lib.format.open_memmap(tmp / "im0.npy", "w+", np.uint8, (n, h, w, 3))
        im1 = np.lib.format.open_memmap(tmp / "im1.npy", "w+", np.uint8, (n, h, w, 3))
        flow = np.lib.format.open_memmap(tmp / "flow.npy", "w+", np.float16, (n, h, w, 2))
        for i, s in enumerate(samples):
            a, b, f = read_png(z, s + "im0.png"), read_png(z, s + "im1.png"), read_flo(z, s + "forward.flo")
            if a.shape != (h, w, 3) or b.shape != (h, w, 3) or f.shape != (h, w, 2):
                raise ValueError(f"shape mismatch in {s}")
            if not np.isfinite(f).all() or np.abs(f).max() > 65000:
                raise ValueError(f"flow out of float16 range in {s}")
            im0[i], im1[i], flow[i] = a, b, f
        im0.flush(), im1.flush(), flow.flush()
        del im0, im1, flow
    (tmp / "names.txt").write_text("".join(s.rstrip("/").rsplit("/", 1)[-1] + "\n" for s in samples))
    tmp.rename(out_dir)
    return out_dir.name, n, "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    with zipfile.ZipFile(a.zip) as z:
        names = set(z.namelist())
    samples = sorted({n.rsplit("/", 1)[0] + "/" for n in names if n.endswith("forward.flo")})
    for s in samples:
        for f in ("im0.png", "im1.png"):
            if s + f not in names:
                raise ValueError(f"missing {s + f}")
    out = a.out / a.zip.stem
    jobs = [(str(a.zip), str(out / f"shard_{i // SHARD:03d}"), samples[i:i + SHARD])
            for i in range(0, len(samples), SHARD)]
    print(f"{a.zip.name}: {len(samples)} samples, {len(jobs)} shards -> {out}", flush=True)
    total = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for name, n, status in ex.map(write_shard, jobs):
            total += n
            print(f"  {name}: {n} {status}", flush=True)
    print(f"{a.zip.name}: done, {total} samples", flush=True)


if __name__ == "__main__":
    main()
