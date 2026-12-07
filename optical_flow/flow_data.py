# Data and evaluation shared by train_nano.py and export_nano.py.
#
# Caches (build_cache.py, build_tartanair_cache.py): gray frames im0/im1 uint8 [N,h,w], flow
# float16 [N,h,w,2] in cache pixels (frame 0 -> frame 1), and for TartanAir valid uint8 [N,h,w]
# (0 where the flow is unknown). On the device the model sees (pixel - 128) / 128.
import numpy as np
import tensorflow as tf

IN_H, IN_W = 112, 160
VAL_SCALE = 0.7  # validation and calibration: center crop of (IN_H, IN_W) / VAL_SCALE cache pixels


def pack(im0, im1, flow, valid=None, threads=16):
    """[N,h,w] uint8 frames and [N,h,w,2] flow -> one float16 [N,h,w,4] array (im0, im1, u, v),
    with the flow NaN where valid == 0 (the sampler leaves those pixels out of the loss)."""
    from concurrent.futures import ThreadPoolExecutor

    out = np.empty(flow.shape[:3] + (4,), np.float16)

    def chunk(i):
        j = min(i + 500, out.shape[0])
        out[i:j, ..., 0], out[i:j, ..., 1], out[i:j, ..., 2:] = im0[i:j], im1[i:j], flow[i:j]
        if valid is not None:
            out[i:j, ..., 2:][np.asarray(valid[i:j]) == 0] = np.nan

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(chunk, range(0, out.shape[0], 500)))
    return out


def load(path, ids=None):
    """A cache (or the rows ids of it) packed as above."""
    keys = ("im0", "im1", "flow") + (("valid",) if (path / "valid.npy").exists() else ())
    a = {k: np.load(path / f"{k}.npy", mmap_mode="r") for k in keys}
    pick = (lambda x: np.asarray(x)) if ids is None else (lambda x: np.asarray(x[ids]))
    return pack(pick(a["im0"]), pick(a["im1"]), pick(a["flow"]), pick(a["valid"]) if "valid" in a else None)


def make_sampler(data, smin, smax):
    """data: float16 tf.Variable [N,h,w,4] from pack(). Returns sample(idx, augment) ->
    (inputs [B,112,160,2] in -1..1, flow [B,112,160,2] px, valid [B,112,160,1] 1/0).
    augment: random crop at scale smin..smax with a +/-10% aspect stretch, flips, and
    photometric changes; else the center crop at VAL_SCALE. A pixel is invalid if its resized
    flow touched a NaN (unknown)."""
    h, w = int(data.shape[1]), int(data.shape[2])

    def sample(idx, augment):
        b = tf.shape(idx)[0]
        x = tf.cast(tf.gather(data, idx), tf.float32)
        if augment:
            s = tf.random.uniform([b], smin, smax)
            stretch = tf.exp(tf.random.uniform([b], -0.1, 0.1))
            ch = tf.minimum(IN_H / (s * stretch), h - 1.0)
            cw = tf.minimum(IN_W / (s / stretch), w - 1.0)
            y0 = tf.random.uniform([b]) * (h - 1.0 - ch)
            x0 = tf.random.uniform([b]) * (w - 1.0 - cw)
        else:
            s = tf.fill([b], VAL_SCALE)
            ch, cw = IN_H / s, IN_W / s
            y0, x0 = (h - 1.0 - ch) / 2, (w - 1.0 - cw) / 2
        boxes = tf.stack([y0 / (h - 1), x0 / (w - 1), (y0 + ch) / (h - 1), (x0 + cw) / (w - 1)], 1)
        x = tf.image.crop_and_resize(x, boxes, tf.range(b), (IN_H, IN_W), "bilinear")
        # crop_and_resize maps the box extent (in source pixel steps) to out_size - 1 steps.
        sx = (IN_W - 1) / cw
        sy = (IN_H - 1) / ch
        a, c = x[..., 0:1], x[..., 1:2]
        f = x[..., 2:4] * tf.stack([sx, sy], -1)[:, None, None, :]
        v = tf.cast(tf.reduce_all(tf.math.is_finite(f), -1, keepdims=True), tf.float32)
        f = tf.where(v > 0, f, 0.0)
        if augment:
            hf = tf.random.uniform([b, 1, 1, 1]) < 0.5
            a, c = tf.where(hf, a[:, :, ::-1], a), tf.where(hf, c[:, :, ::-1], c)
            f = tf.where(hf, f[:, :, ::-1] * [-1.0, 1.0], f)
            v = tf.where(hf, v[:, :, ::-1], v)
            vf = tf.random.uniform([b, 1, 1, 1]) < 0.5
            a, c = tf.where(vf, a[:, ::-1], a), tf.where(vf, c[:, ::-1], c)
            f = tf.where(vf, f[:, ::-1] * [1.0, -1.0], f)
            v = tf.where(vf, v[:, ::-1], v)
            # Photometric: shared contrast/brightness, small per-frame differences, sensor noise.
            con = tf.random.uniform([b, 1, 1, 1], 0.6, 1.4)
            bri = tf.random.uniform([b, 1, 1, 1], 0.8, 1.2)
            out = []
            for img in (a, c):
                img = ((img - 128.0) * con * tf.random.uniform([b, 1, 1, 1], 0.95, 1.05) + 128.0) \
                    * bri * tf.random.uniform([b, 1, 1, 1], 0.95, 1.05)
                img += tf.random.normal(tf.shape(img)) * tf.random.uniform([b, 1, 1, 1], 0.0, 3.0)
                out.append(tf.clip_by_value(img, 0.0, 255.0))
            a, c = out
        return (tf.concat([a, c], -1) - 128.0) / 128.0, f, v

    return sample


NEAR_BLACK = (0.3, 6.0)  # mean level range (0..255) of the near-black zero-motion pairs
MODES = (0.4, 0.65, 0.85)  # zero-motion mode thresholds: static, dark, near-black, flat


def mode_masks(mode):
    """(dark, near-black, flat) masks of zero-motion mode draws in 0..1."""
    return ((mode >= MODES[0]) & (mode < MODES[1]), (mode >= MODES[1]) & (mode < MODES[2]), mode >= MODES[2])


def zero_motion(x, seed=None):
    """Zero-motion pairs from inputs x [B,112,160,2] (-1..1): each pair becomes one image twice,
    each copy with its own sensor noise, labelled with zero flow everywhere. The image is
    frame 0 (static scene, 40%), frame 0 at a dark exposure brightened again by the camera's
    gain (dark scene, 25%), frame 0 nearly black (mean NEAR_BLACK levels, not brightened: a
    dark room at the sensor's gain limit, where noise is as large as the content; 20%), or one
    flat gray level from black to white (flat scene, 15%). Noise: shot noise with variance
    gain * signal plus read noise, rounded and clipped like a sensor's output.
    Returns (inputs, flow, valid)."""
    rnd = tf.random.stateless_uniform if seed is not None else None
    b = tf.shape(x)[0]

    def uni(shape, lo, hi, k):
        if seed is None:
            return tf.random.uniform(shape, lo, hi)
        return rnd(shape, [seed, k], lo, hi)

    def normal(shape, k):
        return tf.random.normal(shape) if seed is None else tf.random.stateless_normal(shape, [seed, k])

    img = x[..., 0:1] * 128.0 + 128.0
    mode = uni([b, 1, 1, 1], 0.0, 1.0, 1)
    k = tf.exp(uni([b, 1, 1, 1], np.log(0.03), np.log(0.5), 2))  # dark exposure
    level = uni([b, 1, 1, 1], 0.0, 255.0, 3)  # flat gray level
    target = uni([b, 1, 1, 1], *NEAR_BLACK, 7)  # near-black mean level
    dark, black, flat = mode_masks(mode)
    k = tf.where(dark, k, 1.0)
    scale = target / tf.maximum(tf.reduce_mean(img, [1, 2, 3], keepdims=True), 1.0)
    base = tf.where(flat, level * tf.ones_like(img), img * tf.where(black, scale, k))
    gain = uni([b, 1, 1, 1], 0.5, 2.0, 4)  # DN per electron
    read = tf.where(black, uni([b, 1, 1, 1], 1.0, 3.0, 8), uni([b, 1, 1, 1], 0.5, 3.0, 5))  # DN
    out = []
    for j in range(2):
        noisy = base + normal(tf.shape(img), 6 + 10 * j) * tf.sqrt(gain * base + read * read)
        noisy = tf.round(tf.clip_by_value(noisy, 0.0, 255.0))
        noisy = tf.round(tf.clip_by_value(noisy / k, 0.0, 255.0))  # the camera's gain, 1 / k
        out.append(noisy)
    inputs = (tf.concat(out, -1) - 128.0) / 128.0
    return inputs, tf.zeros(tf.concat([tf.shape(x)[:3], [2]], 0)), tf.ones(tf.concat([tf.shape(x)[:3], [1]], 0))


def val_arrays(sample, n, batch=100):
    """The validation inputs, flow and valid mask of rows 0..n-1 of a sampler's data (numpy)."""
    parts = [sample(tf.range(i, min(i + batch, n)), False) for i in range(0, n, batch)]
    return tuple(np.concatenate([p[j].numpy() for p in parts]) for j in range(3))


def n6_dark_pairs(path):
    """Consecutive frame pairs of a real dark static scene (npz rgb [N,160,208,3] uint8, N6
    camera, 24 dB gain), as gray center crops [N-1,112,160,2] in -1..1."""
    rgb = np.load(path)["rgb"].astype(np.float32)
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    t, l = (rgb.shape[1] - IN_H) // 2, (rgb.shape[2] - IN_W) // 2
    y = (np.round(y[:, t:t + IN_H, l:l + IN_W]) - 128.0) / 128.0
    return np.stack([y[:-1], y[1:]], -1)


def static_sets(x, seed=1234, n6_dark=None):
    """False-motion test inputs from validation inputs x: zero_motion() pairs with a fixed seed,
    split by kind: static (frame 0 twice, own noise), dark, flat; plus a black and a gray pair."""
    xs, _, _ = (t.numpy() for t in zero_motion(tf.constant(x), seed=seed))
    mode = tf.random.stateless_uniform([len(x), 1, 1, 1], [seed, 1], 0.0, 1.0).numpy().ravel()
    dark, black, flat = (m.numpy() for m in mode_masks(tf.constant(mode)))
    return {"static": xs[mode < MODES[0]], "dark": xs[dark], "nblack": xs[black], "flat": xs[flat],
            "black": np.full((1, IN_H, IN_W, 2), -1.0, np.float32),
            "gray8": np.full((1, IN_H, IN_W, 2), (8 - 128) / 128, np.float32),
            **({"n6dark": n6_dark_pairs(n6_dark)} if n6_dark else {})}


def evaluate(predict, sets, static, batch=50):
    """One set of metrics for training and export alike. predict(x [B,112,160,2]) -> flow
    [B,h,w,2] at the model's output resolution (numpy). sets: {name: (x, flow, valid)} scored by
    the end-point error at 112x160 (the prediction resized bilinearly, as in the loss), averaged
    over all valid pixels. static: {name: x} of zero-motion inputs, scored by the mean predicted
    speed and the share of cells moving more than 0.5 px. Returns (dict of numbers, text)."""
    res, text = {}, []
    for name, (x, y, v) in sets.items():
        err = valid = 0.0
        for i in range(0, len(x), batch):
            p = tf.image.resize(predict(x[i:i + batch]), (IN_H, IN_W), "bilinear").numpy()
            e = np.sqrt(np.square(p - y[i:i + batch]).sum(-1, keepdims=True))
            err += float((e * v[i:i + batch]).sum())
            valid += float(v[i:i + batch].sum())
        res[name] = err / max(valid, 1.0)
        text.append(f"{name} EPE {res[name]:.3f}")
    moving = []
    for name, x in static.items():
        speeds = np.concatenate([np.linalg.norm(predict(x[i:i + batch]), axis=-1).ravel()
                                 for i in range(0, len(x), batch)])
        res[name] = float(speeds.mean())
        res[name + "_moving"] = float((speeds > 0.5).mean())
        moving.append(f"{name} {res[name]:.2f} px ({100 * res[name + '_moving']:.0f}%)")
    return res, " | ".join(text) + " | false motion " + ", ".join(moving)
