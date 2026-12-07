# N6 mismatch bisect for NanoFlowNet: exports a train_nano.py QAT model truncated at successive
# points (converted like export_nano.py --qat --qat-direct, two frame inputs), each ending at one
# intermediate tensor, and saves the host's int8 output on a fixed frame pair. Running them on the
# board and comparing (nano_bisect_run.py) shows the first part of the network it computes
# differently.
#
#   python -I nano_bisect.py --variant nanoflownet-s --arch bn --weights runs/nanoflownet_s_v7/best_qat.weights.h5 \
#       --cache datasets/cache/autoflow_s050_gray --cache2 datasets/cache/h2/tartanair_gray_train \
#       --frames black_0.bin black_1.bin --out-dir bisect
import argparse
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_data as D  # noqa: E402
import nanoflownet_model  # noqa: E402
import qat  # noqa: E402

L = tf.keras.layers


def cut_points(model):
    """(name, layer) pairs in network order: the end of stage 3, 4 and 5 (the STDC modules'
    concatenations), the stage-5 and stage-4 context sums, the feature fusion output, and the flow."""
    inner = lambda l: getattr(l, "layer", l)
    concats = [l for l in model.layers if isinstance(inner(l), L.Concatenate)]
    adds = [l for l in model.layers if isinstance(inner(l), L.Add)]
    out = [l for l in model.layers if inner(l).name == "output"][0]
    pool = [l for l in model.layers if isinstance(inner(l), L.AveragePooling2D)][0]
    node = pool._inbound_nodes[0]
    first = node.inbound_layers if not isinstance(node.inbound_layers, list) else node.inbound_layers[0]
    pts = [("0a_conv1", first), ("0b_strided3", concats[0]),
           ("1_stage3", concats[1]), ("2_stage4", concats[3]), ("3_stage5", concats[5])]
    if len(adds) == 3:  # add / bn: the stage-5 context sum, the stage-4 sum, the fusion output
        pts += [("4_s5sum", adds[0]), ("5_s4sum", adds[1]), ("6_ffm", adds[2])]
    else:
        pts += [("5_s4sum", adds[0]), ("6_ffm", adds[1])]
    return pts + [("7_flow", out)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["nanoflownet", "nanoflownet-s"], required=True)
    p.add_argument("--arch", choices=nanoflownet_model.ARCHS, default="bn")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cache2", type=Path, required=True)
    p.add_argument("--frames", type=Path, nargs=2, required=True, help="two 160x112 uint8 frames")
    p.add_argument("--calib", type=int, default=200)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prefix", default="nfb", help="file name prefix")
    p.add_argument("--points", nargs="*", help="only these cut points (names as in cut_points)")
    a = p.parse_args()
    tf.config.set_visible_devices([], "GPU")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    calib = []
    for path in (a.cache, a.cache2):
        n = np.load(path / "flow.npy", mmap_mode="r").shape[0]
        ids = np.sort(rng.choice(n, min(a.calib // 2, n), replace=False))
        calib.append(D.val_arrays(D.make_sampler(tf.Variable(D.load(path, ids), trainable=False), 0.56, 0.9), len(ids))[0])
    calib = np.concatenate(calib)
    frames = [np.fromfile(f, np.uint8).reshape(D.IN_H, D.IN_W) for f in a.frames]

    train = qat.quantize(nanoflownet_model.build(a.variant, training=True, height=D.IN_H, width=D.IN_W,
                                                 batch_size=1, arch=a.arch))
    train.load_weights(str(a.weights))
    f0 = L.Input((D.IN_H, D.IN_W, 1), batch_size=1, name="frame0")
    f1 = L.Input((D.IN_H, D.IN_W, 1), batch_size=1, name="frame1")
    for name, layer in cut_points(train):
        if a.points and name not in a.points:
            continue
        sub = tf.keras.Model(train.inputs, layer.output)
        model = tf.keras.Model([f0, f1], sub(L.Concatenate()([f0, f1])))
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([calib[i:i + 1, ..., 0:1], calib[i:i + 1, ..., 1:2]]
                                               for i in range(len(calib)))
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        raw = conv.convert()
        path = a.out_dir / f"{a.prefix}_{name}.tflite"
        path.write_bytes(raw)
        it = tf.lite.Interpreter(model_content=raw, experimental_op_resolver_type=
                                 tf.lite.experimental.OpResolverType.BUILTIN_REF)
        it.allocate_tensors()
        ins = sorted(it.get_input_details(), key=lambda d: "frame1" in d["name"])
        for d, fr in zip(ins, frames):
            it.set_tensor(d["index"], (fr.astype(np.int16) - 128).astype(np.int8)[None, ..., None])
        it.invoke()
        o = it.get_output_details()[0]
        ref = it.get_tensor(o["index"])
        ref.tofile(a.out_dir / f"{a.prefix}_{name}_ref.bin")
        print(f"{path.name}: {len(raw)} bytes, output {o['shape'].tolist()} q {o['quantization']}, "
              f"ops {sorted({d['op_name'] for d in it._get_ops_details()})}", flush=True)


if __name__ == "__main__":
    main()
