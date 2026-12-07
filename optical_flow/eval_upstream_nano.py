# Evaluate upstream's released NanoFlowNet (nanoflownet/upstream/nanoflownet-cnns,
# pretrained_models/nanoflownet/nanoflownet.h5, trained on FlyingChairs2 + FlyingThings3D) on our
# validation sets with our metrics (flow_data.evaluate), in float and full INT8 (post-training,
# calibrated like export_nano.py), so it compares directly with our models.
#
# Upstream's data loader resizes the frames and the flow field by resize_factor =
# min(510 / H, 960 / W) (4.554 at 112x160) without dividing the flow values, so the released
# model predicts flow in the original dataset's pixels; its output is divided by that factor here
# to get input pixels like ours.
#
#   python -I eval_upstream_nano.py --cache datasets/cache/autoflow_s050_gray \
#       --cache2 datasets/cache/h2/tartanair_gray_train --val-cache2 datasets/cache/h2/tartanair_gray_val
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

UPSTREAM = HERE / "nanoflownet" / "upstream" / "nanoflownet-cnns"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True, help="AutoFlow gray cache")
    p.add_argument("--cache2", type=Path, required=True, help="TartanAir gray train cache (calibration)")
    p.add_argument("--val-cache2", type=Path, required=True, help="TartanAir gray validation cache")
    p.add_argument("--val", type=int, default=1000, help="last N AutoFlow samples held out")
    p.add_argument("--calib", type=int, default=500)
    p.add_argument("--weights", type=Path, default=UPSTREAM / "pretrained_models" / "nanoflownet" / "nanoflownet.h5")
    p.add_argument("--n6-dark", help="npz of real dark static frames (flow_data.n6_dark_pairs)")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")

    spec = importlib.util.spec_from_file_location("upstream_nanoflownet", UPSTREAM / "models" / "nanoflownet.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    U.FILTER_FACTOR = 2  # the released model is the full-width NanoFlowNet
    train = U.NanoFlowNet(D.IN_H, D.IN_W, training=True)
    train.load_weights(str(a.weights))
    factor = min(510 / D.IN_H, 960 / D.IN_W)
    x = tf.keras.Input((D.IN_H, D.IN_W, 2), batch_size=1)
    model = tf.keras.Model(x, tf.keras.layers.Rescaling(1.0 / factor)(train(x)[0]))
    print(f"upstream NanoFlowNet, output divided by {factor:.3f}", flush=True)

    # Same validation and calibration data as export_nano.py.
    rng = np.random.default_rng(0)
    n = np.load(a.cache / "flow.npy", mmap_mode="r").shape[0]
    n2 = np.load(a.cache2 / "flow.npy", mmap_mode="r").shape[0]
    calib = []
    for path, size in ((a.cache, n - a.val), (a.cache2, n2)):
        ids = np.sort(rng.choice(size, a.calib // 2, replace=False))
        data = tf.Variable(D.load(path, ids), trainable=False)
        calib.append(D.val_arrays(D.make_sampler(data, 0.56, 0.9), len(ids))[0])
    calib = np.concatenate(calib)
    data = tf.Variable(D.load(a.cache, np.arange(n - a.val, n)), trainable=False)
    val2 = tf.Variable(D.load(a.val_cache2), trainable=False)
    sets = {"val": D.val_arrays(D.make_sampler(data, 0.56, 0.9), a.val),
            "val2": D.val_arrays(D.make_sampler(val2, 0.56, 0.9), int(val2.shape[0]))}
    static = D.static_sets(sets["val"][0][:400], n6_dark=a.n6_dark)

    _, text = D.evaluate(lambda b: np.concatenate([model(b[i:i + 1], training=False).numpy() for i in range(len(b))]),
                         sets, static)
    print(f"float {text}", flush=True)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    it = tf.lite.Interpreter(model_content=conv.convert(), num_threads=8)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    (si, zi), (so, zo) = i["quantization"], o["quantization"]

    def int8_predict(b):
        out = []
        for k in range(len(b)):
            it.set_tensor(i["index"], np.clip(np.round(b[k:k + 1] / si + zi), -128, 127).astype(np.int8))
            it.invoke()
            out.append((it.get_tensor(o["index"]).astype(np.float32) - zo) * so)
        return np.concatenate(out)

    _, text = D.evaluate(int8_predict, sets, static)
    print(f"int8 {text}", flush=True)


if __name__ == "__main__":
    main()
