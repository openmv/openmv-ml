# Builds VL53L9CX-like training data from the NYU Depth v2 labeled dataset.
# Usage: python -I prep.py <nyu_depth_v2_labeled.mat> <out_dir>
import os
import sys
import cv2
import h5py
import numpy as np

ZW, ZH, SCALE = 54, 42, 4
OW, OH = ZW * SCALE, ZH * SCALE
SUB = 12                # Depth samples per zone (per axis).
PITCH = np.tan(np.radians(55.0 / 2)) / (ZW / 2)
BORDER = 12             # NYU images have a white border.
TRAIN_CROPS, VAL_CROPS = 12, 4
VAL_FRACTION = 0.1      # Of the scenes.
MISALIGN = 3.0          # Max color misalignment, in output pixels (4 per zone).

rng = np.random.default_rng(0)


def simulate(hr):
    """Zones (mm) from depth samples (ZH * SUB, ZW * SUB) in mm, using the noise
    measured by analyze_noise.py."""
    s = hr.reshape(ZH, SUB, ZW, SUB).transpose(0, 2, 1, 3).reshape(ZH, ZW, -1)
    s = np.sort(s, axis=-1)
    w = 1.0 / np.maximum(s, 50.0) ** 2
    # Surfaces closer than the pulse resolution merge, else the strongest is reported.
    merge = rng.uniform(60, 300)
    gap = np.diff(s, axis=-1)
    i = gap.argmax(-1)[..., None]
    split = np.take_along_axis(gap, i, -1)[..., 0] > merge
    near = np.arange(s.shape[-1]) <= i
    def mean(mask):
        return (s * w * mask).sum(-1) / np.maximum((w * mask).sum(-1), 1e-12)
    wn, wf = (w * near).sum(-1), (w * ~near).sum(-1)
    dn, df, both = mean(near), mean(~near), mean(np.ones_like(near))
    zones = np.where(split, np.where(wn >= wf, dn, df), both)
    # Some edge zones report a distance between both surfaces, or the other one.
    r = rng.random(zones.shape)
    t = rng.random(zones.shape)
    zones = np.where(split & (r < 0.10), dn + (df - dn) * t, zones)
    zones = np.where(split & (r >= 0.10) & (r < 0.15), np.where(wn >= wf, df, dn), zones)

    # Noise depends on the photons, the sensor limits them up close.
    refl = cv2.resize(rng.uniform(0.1, 1.0, (6, 8)).astype(np.float32), (ZW, ZH), interpolation=cv2.INTER_LINEAR)
    photons = np.minimum(3.5e9 * refl / zones ** 2, 3500.0)
    sigma = np.sqrt(3.0 ** 2 + (100.0 ** 2) / np.maximum(photons, 4.0)) * rng.uniform(0.7, 1.3)
    zones = zones + rng.normal(0, 1, zones.shape) * sigma
    # Rare outliers where the signal is weak.
    out = rng.random(zones.shape) < 0.02 * (photons < 400)
    zones = np.where(out, zones * rng.uniform(0.7, 1.3, zones.shape), zones)
    return np.clip(zones, 50.0, 10000.0).astype(np.float32)


def sample(color, depth, raw):
    """Returns zones, color, target depth and its valid mask, of a random crop."""
    h, w = depth.shape
    cw = int(rng.integers(int(w * 0.55), int(min(w, h * OW / OH)) + 1))
    ch = cw * OH // OW
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    c, d, v = (a[y:y + ch, x:x + cw] for a in (color, depth, raw))

    # Distance is radial, over the sensor's field of view.
    gx, gy = np.meshgrid((np.arange(cw) + 0.5) / cw * ZW - ZW / 2, (np.arange(ch) + 0.5) / ch * ZH - ZH / 2)
    d = d * np.sqrt(1 + (gx * PITCH) ** 2 + (gy * PITCH) ** 2)
    # Mix close and far scenes, NYU is mostly 2-5 m away.
    d = (d * 1000 * np.exp(rng.uniform(np.log(0.2), np.log(1.3)))).astype(np.float32)

    zones = simulate(cv2.resize(d, (ZW * SUB, ZH * SUB), interpolation=cv2.INTER_NEAREST))
    target = cv2.resize(d, (OW, OH), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(v.astype(np.uint8), (OW, OH), interpolation=cv2.INTER_NEAREST)

    # The calibration isn't perfect.
    a = np.eye(2, 3, dtype=np.float32)
    a[:, :2] += rng.normal(0, 0.005, (2, 2))
    a[:, 2] = rng.uniform(-MISALIGN, MISALIGN, 2) - (a[:, :2] - np.eye(2)) @ np.array([OW / 2, OH / 2])
    c = cv2.resize(c, (OW, OH), interpolation=cv2.INTER_AREA)
    c = cv2.warpAffine(c, a, (OW, OH), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        zones, target, valid, c = (np.flip(t, 1) for t in (zones, target, valid, c))
    return zones, c, target, valid


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    with h5py.File(src, "r") as f:
        scenes = ["".join(chr(int(c)) for c in f[r][:].ravel()) for r in f["scenes"][0]]
        # Scenes are split, so the same room isn't in both sets.
        rooms = sorted({s.rsplit("_", 1)[0] for s in scenes})
        rng.shuffle(rooms)
        val_rooms = set(rooms[:max(1, int(len(rooms) * VAL_FRACTION))])
        is_val = np.array([s.rsplit("_", 1)[0] in val_rooms for s in scenes])
        print("rooms", len(rooms), "train images", (~is_val).sum(), "val images", is_val.sum(), flush=True)
        for name, mask, crops in (("val", is_val, VAL_CROPS), ("train", ~is_val, TRAIN_CROPS)):
            ids = np.flatnonzero(mask)
            rng.shuffle(ids)
            n = len(ids) * crops
            arrays = {
                "zones": np.lib.format.open_memmap(os.path.join(dst, name + "_zones.npy"), "w+", np.float32, (n, ZH, ZW)),
                "color": np.lib.format.open_memmap(os.path.join(dst, name + "_color.npy"), "w+", np.uint8, (n, OH, OW, 3)),
                "target": np.lib.format.open_memmap(os.path.join(dst, name + "_target.npy"), "w+", np.float16, (n, OH, OW)),
                "valid": np.lib.format.open_memmap(os.path.join(dst, name + "_valid.npy"), "w+", np.uint8, (n, OH, OW)),
            }
            k = 0
            for j, i in enumerate(ids):
                b = BORDER
                color = np.array(f["images"][i]).transpose(2, 1, 0)[b:-b, b:-b]
                depth = np.array(f["depths"][i]).T.astype(np.float32)[b:-b, b:-b]
                raw = np.array(f["rawDepths"][i]).T[b:-b, b:-b] > 0
                for _ in range(crops):
                    out = sample(color, depth, raw)
                    for key, value in zip(("zones", "color", "target", "valid"), out):
                        arrays[key][k] = value
                    k += 1
                if j % 100 == 0:
                    print(name, j, len(ids), flush=True)


if __name__ == "__main__":
    main()
