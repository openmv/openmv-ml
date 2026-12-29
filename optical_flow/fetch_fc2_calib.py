# Fetch a few random FlyingChairs2 training pairs (upstream NanoFlowNet's training data) for
# calibrating upstream's INT8 model in comparisons (eval_sintel.py), without downloading the
# 33.5 GB archive: the zip is read over HTTP ranges (remotezip) and only the frames are fetched.
# Not used for training. Stored as a gray cache like build_tartanair_cache.py (frames resized from
# 512x384 to --size; flow.npy is zeros, calibration only needs the frames).
#
#   python -I fetch_fc2_calib.py --out datasets/cache/fc2_gray_calib [--pairs 250]
import argparse
from pathlib import Path

import cv2
import numpy as np
from remotezip import RemoteZip

URL = "https://lmb.informatik.uni-freiburg.de/data/FlyingChairs2.zip"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=250)
    p.add_argument("--size", default="240x180", help="stored WxH (4:3, like the source)")
    a = p.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    with RemoteZip(URL) as z:
        ids = sorted({n.split("/")[-1].split("-")[0] for n in z.namelist()
                      if n.startswith("FlyingChairs2/train/") and n.endswith("-img_0.png")})
        pick = sorted(np.random.default_rng(0).choice(len(ids), a.pairs, replace=False))
        a.out.mkdir(parents=True, exist_ok=True)
        im = {k: np.zeros((a.pairs, h, w), np.uint8) for k in ("im0", "im1")}
        for j, i in enumerate(pick):
            for k, name in (("im0", "img_0"), ("im1", "img_1")):
                buf = np.frombuffer(z.read(f"FlyingChairs2/train/{ids[i]}-{name}.png"), np.uint8)
                g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                im[k][j] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    for k, v in im.items():
        np.save(a.out / f"{k}.npy", v)
    np.save(a.out / "flow.npy", np.zeros((a.pairs, h, w, 2), np.float16))
    (a.out / "names.txt").write_text("".join(f"train/{ids[i]}\n" for i in pick))
    print(f"{a.out}: {a.pairs} FlyingChairs2 training pairs {w}x{h}", flush=True)


if __name__ == "__main__":
    main()
