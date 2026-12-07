# Compare flow models (upstream NanoFlowNet and ours) on MPI Sintel, which none of them trained on,
# in common units: each model gets its native input from the original 1024x436 frames (a centered
# region with the model's aspect, full height, resized with INTER_AREA; gray, or color for a model
# with 3-channel inputs), its flow is resized back to that region in original pixels, and every
# model is scored on the same pixels: the region all models see. Sintel's invalid pixels are left
# out. EPE in original pixels.
#
# Models (--models, any number), each NAME=KIND:PATH:
#   upstream:weights.h5    upstream NanoFlowNet float (output / its loader's resize factor)
#   upstream-int8:weights.h5   the same, INT8, calibrated on --calib-cache (FlyingChairs2)
#   tflite:model.tflite     an INT8 model with two frame inputs (ours), flow = the 2-channel output
#
#   python -I eval_sintel_all.py --sintel datasets/sintel --calib-cache datasets/cache/fc2_gray_calib \
#       --models up=upstream:...nanoflownet.h5 nano=tflite:lib/models/nanoflownet_112x160.tflite ...
import argparse
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow_data as D  # noqa: E402
from build_sintel_cache import read_flo  # noqa: E402
from eval_sintel import int8, upstream_model  # noqa: E402

SH, SW = 436, 1024  # Sintel frames


def region(w, h):
    """The centered, full-height region of a Sintel frame with aspect w:h: (x0, width)."""
    rw = int(round(SH * w / h))
    return (SW - rw) // 2, rw


class Tflite:
    def __init__(self, raw):
        self.it = tf.lite.Interpreter(model_content=raw, num_threads=8)
        self.it.allocate_tensors()
        self.ins = sorted(self.it.get_input_details(), key=lambda d: "frame1" in d["name"])
        self.out = [o for o in self.it.get_output_details() if o["shape"][-1] == 2][0]
        _, self.h, self.w, c = self.ins[0]["shape"]
        self.color = c == 3 or (len(self.ins) == 1 and c == 6)

    def __call__(self, f0, f1):
        # f0, f1: uint8 frames at (h, w) gray or RGB; the device feeds pixel - 128.
        if len(self.ins) == 2:
            for d, f in zip(self.ins, (f0, f1)):
                s, z = d["quantization"]
                x = (f.astype(np.float32) - 128.0) / 128.0
                q = np.round(x / s + z)
                self.it.set_tensor(d["index"], np.clip(q, -128, 127).astype(np.int8).reshape(d["shape"]))
        else:
            d = self.ins[0]
            s, z = d["quantization"]
            x = (np.stack([f0, f1], -1).astype(np.float32) - 128.0) / 128.0
            self.it.set_tensor(d["index"], np.clip(np.round(x / s + z), -128, 127).astype(np.int8)[None])
        self.it.invoke()
        s, z = self.out["quantization"]
        return (self.it.get_tensor(self.out["index"])[0].astype(np.float32) - z) * s


class Keras:
    def __init__(self, model):
        self.model, self.h, self.w, self.color = model, D.IN_H, D.IN_W, False

    def __call__(self, f0, f1):
        x = (np.stack([f0, f1], -1).astype(np.float32) - 128.0) / 128.0
        return self.model(x[None], training=False)[0].numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sintel", type=Path, required=True, help="unzipped MPI-Sintel-complete")
    p.add_argument("--calib-cache", type=Path, help="FlyingChairs2 gray cache for upstream-int8")
    p.add_argument("--models", nargs="+", required=True, help="NAME=KIND:PATH")
    p.add_argument("--limit", type=int, default=0, help="first N pairs only (testing)")
    a = p.parse_args()
    tf.config.set_visible_devices([], "GPU")

    models = {}
    calib = None
    for spec in a.models:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        if kind == "upstream":
            models[name] = Keras(upstream_model(Path(path)))
        elif kind == "upstream-int8":
            if calib is None:
                n = np.load(a.calib_cache / "flow.npy", mmap_mode="r").shape[0]
                data = tf.Variable(D.load(a.calib_cache, np.arange(n)), trainable=False)
                calib = D.val_arrays(D.make_sampler(data, 0.56, 0.9), n)[0]
            models[name] = Tflite(int8(upstream_model(Path(path)), calib))
        elif kind == "tflite":
            models[name] = Tflite(Path(path).read_bytes())
        else:
            raise ValueError(f"unknown kind {kind}")
    regions = {k: region(m.w, m.h) for k, m in models.items()}
    cx0 = max(x0 for x0, _ in regions.values())
    cx1 = min(x0 + rw for x0, rw in regions.values())
    print("regions: " + ", ".join(f"{k} {m.w}x{m.h} {'color' if m.color else 'gray'} from x {x0}..{x0 + rw}"
                                  for (k, m), (x0, rw) in zip(models.items(), regions.values()))
          + f"; scored on x {cx0}..{cx1} (all rows)", flush=True)

    train = a.sintel / "training"
    pairs = [(s.name, int(f.stem.split("_")[1])) for s in sorted((train / "flow").iterdir())
             for f in sorted(s.glob("frame_*.flo"))]
    if a.limit:
        pairs = pairs[:a.limit]
    for render in ("clean", "final"):
        err = {k: 0.0 for k in models}
        count, zero = 0, 0.0
        for scene, i in pairs:
            rgb = [cv2.cvtColor(cv2.imread(str(train / render / scene / f"frame_{k:04d}.png")), cv2.COLOR_BGR2RGB)
                   for k in (i, i + 1)]
            gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
            gt = read_flo(train / "flow" / scene / f"frame_{i:04d}.flo")
            inv = cv2.imread(str(train / "invalid" / scene / f"frame_{i:04d}.png"), cv2.IMREAD_GRAYSCALE)
            valid = np.ones((SH, SW), bool) if inv is None else inv == 0
            valid = valid[:, cx0:cx1]
            count += int(valid.sum())
            zero += float(np.linalg.norm(gt[:, cx0:cx1], axis=-1)[valid].sum())
            for k, m in models.items():
                x0, rw = regions[k]
                src = rgb if m.color else gray
                f0, f1 = (cv2.resize(f[:, x0:x0 + rw], (m.w, m.h), interpolation=cv2.INTER_AREA) for f in src)
                flow = m(f0, f1)
                up = cv2.resize(flow, (rw, SH), interpolation=cv2.INTER_LINEAR) * np.float32([rw / m.w, SH / m.h])
                e = np.linalg.norm(up[:, cx0 - x0:cx1 - x0] - gt[:, cx0:cx1], axis=-1)
                err[k] += float(e[valid].sum())
        print(f"{render} ({len(pairs)} pairs, EPE in 1024x436 pixels; zero flow {zero / count:.3f}): "
              + " | ".join(f"{k} {err[k] / count:.3f}" for k in models), flush=True)


if __name__ == "__main__":
    main()
