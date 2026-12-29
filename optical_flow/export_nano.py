# Export trained NanoFlowNet / NanoFlowNet-s weights (train_nano.py) to full-INT8 TFLite with plain
# post-training quantization, as the NanoFlowNet paper does: per-channel weights, int8 input and
# output, calibrated on training pairs (center crops from the training part of both caches).
# The flow output's range is then set to +/-RANGE px (the calibrated range follows whatever motion
# the calibration pairs happen to have), and float and INT8 are scored with flow_data.evaluate.
#
#   python -I export_nano.py --variant nanoflownet --weights runs/nanoflownet_v3/best.weights.h5 \
#       --cache datasets/cache/autoflow_s050_gray --cache2 datasets/cache/h2/tartanair_gray_train \
#       --val-cache2 datasets/cache/h2/tartanair_gray_val --out models/nanoflownet_112x160.tflite
#
# The model takes two inputs, frame0 (previous) and frame1 (current), each [1,112,160,1] int8
# (gray pixel - 128, as image.to_ndarray("b") gives), concatenated inside in front of the
# unchanged network, so the device fills them with plain copies. It returns [1,28,40,2] int8 flow
# in input pixels (dx, dy) per 4x4 cell.
import argparse
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_data as D  # noqa: E402
import nanoflownet_model  # noqa: E402

RANGE = 24.0  # flow output range, px (int8 step RANGE / 127.5)


def set_output_range(raw, index, lo, hi):
    """Sets output tensor index's int8 quantization to cover lo..hi. The interpreters (TFLite,
    TFLM, Vela) derive the producing op's requantization from the tensor scales, so this only
    changes the output's range and step."""
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    sg = m.subgraphs[0]
    t = sg.tensors[sg.outputs[index]]
    scale = (hi - lo) / 255.0
    t.quantization.scale = [scale]
    t.quantization.zeroPoint = [int(round(-128 - lo / scale))]
    import flatbuffers

    b = flatbuffers.Builder(len(raw) + 1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def frames_in_order(raw):
    """The model with its inputs ordered frame0, frame1. The converter can emit them the other way
    round; TFLM (and so ml.apps) takes the inputs in the file's order."""
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    sg = m.subgraphs[0]
    name = lambda i: sg.tensors[i].name.decode() if isinstance(sg.tensors[i].name, bytes) else sg.tensors[i].name
    order = sorted(sg.inputs, key=lambda i: "frame1" in name(i))
    if list(order) == list(sg.inputs):
        return raw
    sg.inputs = order
    import flatbuffers

    b = flatbuffers.Builder(len(raw) + 1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["nanoflownet", "nanoflownet-s"], required=True)
    p.add_argument("--arch", choices=nanoflownet_model.ARCHS, default="mul", help="as trained (train_nano.py --arch)")
    p.add_argument("--weights", type=Path, required=True, help="train_nano.py best.weights.h5")
    p.add_argument("--cache", type=Path, required=True, help="AutoFlow gray cache")
    p.add_argument("--cache2", type=Path, required=True, help="TartanAir gray train cache")
    p.add_argument("--val-cache2", type=Path, required=True, help="TartanAir gray validation cache")
    p.add_argument("--val", type=int, default=1000, help="last N AutoFlow samples held out")
    p.add_argument("--calib", type=int, default=500, help="calibration pairs")
    p.add_argument("--calib-share2", type=float, default=0.5, help="share of the calibration pairs from --cache2")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--range", type=float, default=RANGE, help="flow output range, +/- px (0: as calibrated)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--qat", action="store_true", help="the weights are best_qat.weights.h5 (train_nano.py QAT phase)")
    p.add_argument("--conf", type=Path, help="train_conf.py head.weights.h5: add its expected error (s, "
                   "b = 0.1 + softplus(s) px per cell) as a second output")
    p.add_argument("--expand-context", action="store_true",
                   help="nanoflownet_model expand_context: no broadcast ADD (the N6 NPU computes it wrongly)")
    p.add_argument("--npu-ops", action="store_true",
                   help="nanoflownet_model npu_ops: pools and upsampling the N6 NPU runs (else in software)")
    p.add_argument("--qat-direct", action="store_true",
                   help="with --qat: convert the QAT model itself, keeping its learned ranges (output range too), "
                        "instead of its float form with calibration; more accurate, adds requantize ops")
    p.add_argument("--n6-dark", help="npz of real dark static frames (flow_data.n6_dark_pairs)")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    # Calibration: random training samples of each cache (AutoFlow without its held-out end).
    rng = np.random.default_rng(0)
    n = np.load(a.cache / "flow.npy", mmap_mode="r").shape[0]
    n2 = np.load(a.cache2 / "flow.npy", mmap_mode="r").shape[0]
    calib = []
    k2 = int(round(a.calib * a.calib_share2))
    for path, size, k in ((a.cache, n - a.val, a.calib - k2), (a.cache2, n2, k2)):
        if k == 0:
            continue
        ids = np.sort(rng.choice(size, min(k, size), replace=False))
        data = tf.Variable(D.load(path, ids), trainable=False)
        calib.append(D.val_arrays(D.make_sampler(data, 0.56, 0.9), len(ids))[0])
    calib = np.concatenate(calib)

    data = tf.Variable(D.load(a.cache, np.arange(n - a.val, n)), trainable=False)
    val2 = tf.Variable(D.load(a.val_cache2), trainable=False)
    sets = {"val": D.val_arrays(D.make_sampler(data, 0.56, 0.9), a.val),
            "val2": D.val_arrays(D.make_sampler(val2, 0.56, 0.9), int(val2.shape[0]))}
    static = D.static_sets(sets["val"][0][:400], n6_dark=a.n6_dark)

    # The training graph at the device's input shape, with the trained weights; only its flow
    # output is converted (the converter drops the unused auxiliary heads).
    train = nanoflownet_model.build(a.variant, training=True, height=D.IN_H, width=D.IN_W, batch_size=1, arch=a.arch,
                                    expand_context=a.expand_context, npu_ops=a.npu_ops)
    if a.qat:
        # The QAT model's float form (qat.strip): the same network and trained weights without
        # the simulated quantization, converted below with plain post-training quantization.
        import qat

        if a.expand_context or a.npu_ops:
            # The saved weights follow the model without the extra layer: load them there, then
            # copy them by layer name into a fresh build with it (each build in a fresh session,
            # so the layers get the same names).
            def fresh(expand):
                tf.keras.backend.clear_session()
                return qat.quantize(nanoflownet_model.build(a.variant, training=True, height=D.IN_H, width=D.IN_W,
                                                            batch_size=1, arch=a.arch,
                                                            expand_context=expand and a.expand_context,
                                                            npu_ops=expand and a.npu_ops))

            ref = fresh(False)
            ref.load_weights(str(a.weights))
            saved = {l.name: l.get_weights() for l in ref.layers if l.weights}
            train = fresh(True)
            for l in train.layers:
                if l.weights:
                    l.set_weights(saved[l.name])
        else:
            train = qat.quantize(train)
            train.load_weights(str(a.weights))
        if not a.qat_direct:
            train = qat.strip(train)
    else:
        train.load_weights(str(a.weights))
    f0 = tf.keras.Input((D.IN_H, D.IN_W, 1), batch_size=1, name="frame0")
    f1 = tf.keras.Input((D.IN_H, D.IN_W, 1), batch_size=1, name="frame1")
    if a.conf:
        # The confidence head (train_conf.py) on the input features of the final flow convolution.
        import train_conf

        out = [l for l in train.layers if getattr(l, "layer", l).name == "output"][0]
        node = out._inbound_nodes[0]
        feat = node.inbound_layers if not isinstance(node.inbound_layers, list) else node.inbound_layers[0]
        both = tf.keras.Model(train.inputs, [train.outputs[0], feat.output])
        head = train_conf.head(int(feat.output.shape[-1]))
        head.load_weights(str(a.conf))
        flow, features = both(tf.keras.layers.Concatenate()([f0, f1]))
        model = tf.keras.Model([f0, f1], [flow, head(features)])
    else:
        model = tf.keras.Model([f0, f1], train(tf.keras.layers.Concatenate()([f0, f1]))[0])

    def float_predict(x):
        first = lambda r: r[0] if isinstance(r, (list, tuple)) else r
        return np.concatenate([first(model([x[i:i + 1, ..., 0:1], x[i:i + 1, ..., 1:2]], training=False)).numpy()
                               for i in range(len(x))])

    res, text = D.evaluate(float_predict, sets, static)
    print(f"float {text}", flush=True)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    # With --qat-direct the QAT model's learned ranges are used; the converter still requires
    # the calibration pairs (for the tensors the QAT model doesn't quantize, such as the input).
    conv.representative_dataset = lambda: ([calib[i:i + 1, ..., 0:1], calib[i:i + 1, ..., 1:2]]
                                           for i in range(len(calib)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    raw = frames_in_order(conv.convert())
    if a.range > 0 and not a.qat_direct:
        raw = set_output_range(raw, 0, -a.range, a.range)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(raw)

    try:  # the reference kernels, as TFLM's
        it = tf.lite.Interpreter(model_content=raw, experimental_op_resolver_type=
                                 tf.lite.experimental.OpResolverType.BUILTIN_REF)
    except ValueError:  # an op without a reference int8 kernel (DEPTH_TO_SPACE): the optimized ones
        it = tf.lite.Interpreter(model_content=raw, experimental_op_resolver_type=
                                 tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    ins = sorted(it.get_input_details(), key=lambda d: "frame1" in d["name"])  # frame0, frame1
    outs = it.get_output_details()
    oo = [o for o in outs if o["shape"][-1] == 2][0]  # the flow
    oe = [o for o in outs if o["shape"][-1] == 1]  # the confidence head's s, if any
    print(f"  outputs in order: {[(o['name'], o['shape'].tolist()) for o in outs]}", flush=True)
    ii = ins[0]
    (si, zi), (so, zo) = ii["quantization"], oo["quantization"]
    for d in ins:
        if abs(d["quantization"][0] * 128 - 1) > 1e-3 or d["quantization"][1] != 0:
            print(f"WARNING: {d['name']} scale/zero {d['quantization']}, the device expects 1/128 and 0", flush=True)

    def int8_predict(x):
        out = []
        for i in range(len(x)):
            for c, d in enumerate(ins):
                q = np.round(x[i:i + 1, ..., c:c + 1] / si + zi)
                it.set_tensor(d["index"], np.clip(q, -128, 127).astype(np.int8))
            it.invoke()
            out.append((it.get_tensor(oo["index"]).astype(np.float32) - zo) * so)
        return np.concatenate(out)

    res, text = D.evaluate(int8_predict, sets, static)
    print(f"int8 {text}; {a.out} {len(raw)} bytes", flush=True)
    print(f"  inputs {[d['name'] for d in ins]} {ii['shape'].tolist()} scale {si:.6f} zero {zi}; output {oo['shape'].tolist()} scale "
          f"{so:.6f} zero {zo} (range {(-128 - zo) * so:.1f}..{(127 - zo) * so:.1f} px)", flush=True)
    print(f"  ops {sorted({d['op_name'] for d in it._get_ops_details()})}", flush=True)
    if oe:
        # The INT8 confidence against the INT8 flow's actual per-cell error (train_conf.cell_error).
        import train_conf

        se, ze = oe[0]["quantization"]
        for name, (x, y, v) in sets.items():
            bs, es, ms = [], [], []
            for i in range(len(x)):
                for c, d in enumerate(ins):
                    it.set_tensor(d["index"], np.clip(np.round(x[i:i + 1, ..., c:c + 1] / si + zi), -128, 127).astype(np.int8))
                it.invoke()
                f = (it.get_tensor(oo["index"]).astype(np.float32) - zo) * so
                s_ = (it.get_tensor(oe[0]["index"]).astype(np.float32) - ze) * se
                e, m = train_conf.cell_error(tf.constant(f), tf.constant(y[i:i + 1]), tf.constant(v[i:i + 1]))
                bs.append((train_conf.MIN_ERROR + np.log1p(np.exp(s_))).ravel())
                es.append(e.numpy().ravel())
                ms.append(m.numpy().ravel() > 0)
            b, e, m = np.concatenate(bs), np.concatenate(es), np.concatenate(ms)
            b, e = b[m], e[m]
            half = len(e) // 2
            line = (f"  confidence {name}: error {e.mean():.3f}, predicted {b.mean():.3f}; most confident half "
                    f"{e[np.argsort(b)[:half]].mean():.3f} (best possible {np.sort(e)[:half].mean():.3f})")
            for t in (0.5, 1.0, 1.5, 2.0, 3.0):
                keep = b <= t
                line += f" | MAX_ERROR {t}: keeps {100 * keep.mean():.0f}%, error {e[keep].mean() if keep.any() else 0:.2f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
