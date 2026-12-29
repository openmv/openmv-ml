# Compare NanoFlowNet models on MPI Sintel (build_sintel_cache.py), which none of them trained
# on: upstream's released NanoFlowNet (float and INT8) and ours (float weights and the INT8
# .tflite). Same inputs, crop (flow_data's validation center crop) and pixel-weighted EPE for all.
#
# Upstream's model predicts flow in its training data's original pixels (see
# eval_upstream_nano.py); its output is divided by min(510 / H, 960 / W) here. Its INT8 version is
# calibrated like export_nano.py, on --calib-cache pairs: its own training data, FlyingChairs2
# (fetch_fc2_calib.py).
#
#   python -I eval_sintel.py --sintel datasets/cache --calib-cache datasets/cache/fc2_gray_calib \
#       --ours nanoflownet:runs/nanoflownet_v6/best.weights.h5:lib/models/nanoflownet_112x160.tflite
import argparse
import importlib.util
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow_data as D  # noqa: E402
import nanoflownet_model  # noqa: E402

UPSTREAM = HERE / "nanoflownet" / "upstream" / "nanoflownet-cnns"


def upstream_model(weights, scale=None):
    """Upstream's flow output in input pixels: divided by its loader's resize factor, or
    multiplied by scale if given."""
    spec = importlib.util.spec_from_file_location("upstream_nanoflownet", UPSTREAM / "models" / "nanoflownet.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    U.FILTER_FACTOR = 2
    train = U.NanoFlowNet(D.IN_H, D.IN_W, training=True)
    train.load_weights(str(weights))
    x = tf.keras.Input((D.IN_H, D.IN_W, 2), batch_size=1)
    s = 1.0 / min(510 / D.IN_H, 960 / D.IN_W) if scale is None else scale
    return tf.keras.Model(x, tf.keras.layers.Rescaling(s)(train(x)[0]))


def keras_predict(model):
    return lambda b: np.concatenate([model(b[i:i + 1], training=False).numpy() for i in range(len(b))])


def tflite_predict(raw):
    it = tf.lite.Interpreter(model_content=raw, num_threads=8)
    it.allocate_tensors()
    ins = sorted(it.get_input_details(), key=lambda d: "frame1" in d["name"])
    o = it.get_output_details()[0]
    (si, zi), (so, zo) = ins[0]["quantization"], o["quantization"]

    def predict(b):
        out = []
        for k in range(len(b)):
            if len(ins) == 1:
                it.set_tensor(ins[0]["index"], np.clip(np.round(b[k:k + 1] / si + zi), -128, 127).astype(np.int8))
            else:
                for c, d in enumerate(ins):
                    q = np.round(b[k:k + 1, ..., c:c + 1] / si + zi)
                    it.set_tensor(d["index"], np.clip(q, -128, 127).astype(np.int8))
            it.invoke()
            out.append((it.get_tensor(o["index"]).astype(np.float32) - zo) * so)
        return np.concatenate(out)

    return predict


def int8(model, calib):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sintel", type=Path, required=True, help="dir with sintel_{clean,final}_gray caches")
    p.add_argument("--calib-cache", type=Path, required=True, help="cache for upstream's INT8 calibration")
    p.add_argument("--calib", type=int, default=500)
    p.add_argument("--upstream", type=Path, nargs="+",
                   default=[UPSTREAM / "pretrained_models" / "nanoflownet" / n for n in ("nanoflownet.h5", "model-best.h5")],
                   help="upstream checkpoints (all are reported)")
    p.add_argument("--ours", nargs="*", default=[], help="variant:float_weights:int8_tflite (arch mul)")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")

    sets = {}
    for render in ("clean", "final"):
        var = tf.Variable(D.load(a.sintel / f"sintel_{render}_gray"), trainable=False)
        sets[render] = D.val_arrays(D.make_sampler(var, 0.56, 0.9), int(var.shape[0]))
    n = np.load(a.calib_cache / "flow.npy", mmap_mode="r").shape[0]
    ids = np.sort(np.random.default_rng(0).choice(n, min(a.calib, n), replace=False))
    calib = D.val_arrays(D.make_sampler(tf.Variable(D.load(a.calib_cache, ids), trainable=False), 0.56, 0.9), len(ids))[0]

    def report(name, predict):
        res, _ = D.evaluate(predict, sets, {})
        print(f"{name:40s} Sintel clean EPE {res['clean']:.3f} | final EPE {res['final']:.3f}", flush=True)

    def best_scale(model):
        # The output scale that minimizes the squared error on all Sintel pairs (both passes): an
        # oracle setting that gives upstream every benefit of the doubt on its output units.
        num = den = 0.0
        for x, y, v in sets.values():
            for i in range(0, len(x), 50):
                pr = tf.image.resize(keras_predict(model)(x[i:i + 50]), (D.IN_H, D.IN_W), "bilinear").numpy()
                m = v[i:i + 50]
                num += float((pr * y[i:i + 50] * m).sum())
                den += float((pr * pr * m).sum())
        return num / den

    for w in a.upstream:
        up = upstream_model(w)
        name = f"upstream {w.name}"
        report(f"{name}, float", keras_predict(up))
        report(f"{name}, INT8 (FC2 calib)", tflite_predict(int8(up, calib)))
        k = best_scale(upstream_model(w, 1.0))
        up = upstream_model(w, k)
        report(f"{name}, float, oracle scale {k:.4f}", keras_predict(up))
        report(f"{name}, INT8, oracle scale", tflite_predict(int8(up, calib)))
    for spec in a.ours:
        variant, weights, tfl = spec.split(":")
        train = nanoflownet_model.build(variant, training=True, height=D.IN_H, width=D.IN_W, batch_size=1)
        train.load_weights(weights)
        report(f"ours {variant}, float", keras_predict(tf.keras.Model(train.inputs, train.outputs[0])))
        report(f"ours {variant}, INT8 ({Path(tfl).name})", tflite_predict(Path(tfl).read_bytes()))


if __name__ == "__main__":
    main()
