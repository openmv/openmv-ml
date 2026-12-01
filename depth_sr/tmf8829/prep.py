# Builds TMF8829-like training pairs from the NYU Depth v2 labeled dataset.
# Usage: python -I prep.py <nyu_depth_v2_labeled.mat> <out.npz>
import sys
import h5py
import numpy as np
import tensorflow as tf

ZW, ZH = 48, 32        # Sensor zones.
SCALE = 4              # Output upscale.
OW, OH = ZW * SCALE, ZH * SCALE
MAX_MM = 6000.0        # Depth normalization, the default mode sees up to 5.7 m.
TRAIN_CROPS = 10
VAL_CROPS = 4
VAL_IMAGES = 149

rng = np.random.default_rng(0)


def random_crop(depth):
    # Random 3:2 crop, scaled and flipped.
    h, w = depth.shape
    cw = int(rng.integers(384, w + 1))
    ch = cw * 2 // 3
    x = int(rng.integers(0, w - cw + 1))
    y = int(rng.integers(0, h - ch + 1))
    crop = depth[y:y + ch, x:x + cw]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    gt = tf.image.resize(crop[None, :, :, None], (OH, OW), method="area").numpy()[0, :, :, 0]
    # Mix close and far scenes, NYU is mostly 2-5 m away.
    return gt * np.exp(rng.uniform(np.log(0.15), np.log(1.2)))


def simulate(gt):
    # Zones report the dominant surface of their block, so use the median.
    blocks = gt.reshape(ZH, SCALE, ZW, SCALE).transpose(0, 2, 1, 3).reshape(ZH, ZW, -1)
    zones = np.median(blocks, axis=2)
    spread = blocks.max(axis=2) - blocks.min(axis=2)

    # Distance proportional noise.
    zones = zones + rng.normal(0.0, 1.0, zones.shape) * (0.005 + 0.01 * zones)

    # The sensor can't see where the signal (reflectivity / distance^2) is too weak,
    # with a smooth reflectivity field so it's like on dark surfaces, or out of range.
    refl = rng.uniform(0.05, 1.0, (4, 6, 1)).astype(np.float32)
    threshold = rng.uniform(0.08, 0.6)

    def observable(depth, h, w):
        r = tf.image.resize(refl[None], (h, w), method="bilinear").numpy()[0, :, :, 0]
        return ((r / np.maximum(depth, 0.01) ** 2) >= threshold) & (depth > 0.01) & (depth < 5.7)

    valid = observable(zones, ZH, ZW)

    # Small holes the model should fill: mixed edge zones have weaker peaks, plus
    # random dropouts.
    valid &= ~((spread > 0.15) & (rng.random(zones.shape) < 0.3))
    valid &= rng.random(zones.shape) >= rng.uniform(0.0, 0.05)

    depth = np.where(valid, zones * 1000.0 / MAX_MM, 0.0)
    x = np.stack([depth, valid.astype(np.float32)], axis=-1).astype(np.float32)

    # The target has no target (0) where the sensor can't see, so the model fills
    # the small holes only.
    y = np.where(observable(gt, OH, OW), np.clip(gt * 1000.0 / MAX_MM, 0.0, 1.0), 0.0)
    return x, y[:, :, None].astype(np.float16)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with h5py.File(src, "r") as f:
        # Stored as (N, W, H) in meters, already filled.
        depths = f["depths"]
        n = depths.shape[0]
        order = rng.permutation(n)
        x_train, y_train, x_val, y_val = [], [], [], []

        for k, i in enumerate(order):
            depth = np.array(depths[i]).T.astype(np.float32)
            val = k < VAL_IMAGES
            for _ in range(VAL_CROPS if val else TRAIN_CROPS):
                gt = random_crop(depth)
                x, y = simulate(gt)
                (x_val if val else x_train).append(x)
                (y_val if val else y_train).append(y)
            if k % 100 == 0:
                print("%d/%d" % (k, n), flush=True)

    np.savez(dst, x_train=np.array(x_train), y_train=np.array(y_train),
             x_val=np.array(x_val), y_val=np.array(y_val))
    print("train", len(x_train), "val", len(x_val))


if __name__ == "__main__":
    main()
