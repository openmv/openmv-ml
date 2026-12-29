# Train a confidence head for a finished NanoFlowNet (train_nano.py QAT weights), with the flow
# network frozen, so the flow is unchanged. The head reads the features the flow output is made
# from (the input of the final 1x1 "output" convolution): a 3x3 depthwise convolution (ReLU) and
# a 1x1 convolution give one value s per 4x4 cell, the expected error b = 0.1 + softplus(s) in
# input pixels (ml.apps' NanoFlowNet error parameterization, so MAX_ERROR stays in pixels).
#
# Target: the frozen QAT model's own error (its simulated INT8 matches the exported INT8): per cell,
# the mean end-point error of its flow, resized to the input as in the loss, over the cell's 4x4
# pixels (cells with unknown flow are left out). Loss: e / b + log(b), the negative log-likelihood
# of an exponential error distribution with mean b, so b learns the expected error.
#
#   python -I train_conf.py --variant nanoflownet --arch bn --weights runs/nanoflownet_v7/best_qat.weights.h5 \
#       --cache datasets/cache/autoflow_s050_gray --cache2 datasets/cache/h2/tartanair_gray_train \
#       --val-cache2 datasets/cache/h2/tartanair_gray_val --out runs/nanoflownet_v7/conf
#
# Output: <out>/train.log, head.weights.h5 (best validation loss), head.json.
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_data as D  # noqa: E402
import nanoflownet_model  # noqa: E402
import qat  # noqa: E402

MIN_ERROR = 0.1  # ml.apps _FLOW_MIN_ERROR
CELL = 4
L = tf.keras.layers


def frozen_flow(variant, arch, weights, batch_size=None, height=None, width=None):
    """The QAT flow model (frozen), returning (flow, features): features are the input of the
    final 'output' convolution."""
    m = qat.quantize(nanoflownet_model.build(variant, training=True, height=height, width=width,
                                             batch_size=batch_size, arch=arch))
    m.load_weights(str(weights))
    out = [l for l in m.layers if getattr(l, "layer", l).name == "output"][0]
    node = out._inbound_nodes[0]
    feat = node.inbound_layers if not isinstance(node.inbound_layers, list) else node.inbound_layers[0]
    m.trainable = False
    return tf.keras.Model(m.inputs, [m.outputs[0], feat.output], name="flow"), int(feat.output.shape[-1])


def head(channels):
    """The confidence head: features [B, h, w, C] -> s [B, h, w, 1]."""
    x = tf.keras.Input((None, None, channels))
    y = L.DepthwiseConv2D(3, padding="same", activation="relu", name="conf_dw")(x)
    y = L.Conv2D(1, 1, name="conf_s")(y)
    return tf.keras.Model(x, y, name="conf_head")


def cell_error(flow, y, v):
    """Per-cell mean end-point error of flow [B, h, w, 2] (resized to the input) against y, and
    the cell mask (all CELL x CELL pixels known)."""
    up = tf.image.resize(flow, (D.IN_H, D.IN_W), "bilinear")
    e = tf.sqrt(tf.reduce_sum(tf.square(up - y), -1, keepdims=True) + 1e-8)
    e = tf.nn.avg_pool2d(e * v, CELL, CELL, "VALID")
    cov = tf.nn.avg_pool2d(v, CELL, CELL, "VALID")
    mask = tf.cast(cov > 0.999, tf.float32)
    return e / tf.maximum(cov, 1e-6), mask


def nll(s, e, mask):
    b = MIN_ERROR + tf.math.softplus(s)
    return tf.reduce_sum((e / b + tf.math.log(b)) * mask) / tf.maximum(tf.reduce_sum(mask), 1.0), b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["nanoflownet", "nanoflownet-s"], required=True)
    p.add_argument("--arch", choices=nanoflownet_model.ARCHS, default="mul")
    p.add_argument("--weights", type=Path, required=True, help="train_nano.py best_qat.weights.h5")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cache2", type=Path, required=True)
    p.add_argument("--val-cache2", type=Path, required=True)
    p.add_argument("--val", type=int, default=1000, help="last N AutoFlow samples held out")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="cosine decay to a hundredth")
    p.add_argument("--zero-motion", type=float, default=0.05)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "train.log", "a", buffering=1)

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    log(f"args {json.dumps({k: str(v) for k, v in vars(a).items()})}")
    dev = "/CPU:0" if a.cpu else "/GPU:0"
    with tf.device(dev):
        data = tf.Variable(D.load(a.cache), trainable=False)
        data2 = tf.Variable(D.load(a.cache2), trainable=False)
        val2 = tf.Variable(D.load(a.val_cache2), trainable=False)
    n_train = int(data.shape[0]) - a.val
    sample, sample2 = D.make_sampler(data, 0.56, 0.9), D.make_sampler(data2, 0.56, 0.9)
    b2, bz = a.batch // 2, int(round(a.batch * a.zero_motion))
    ids = tf.range(n_train, int(data.shape[0]))
    xa, ya, va = (np.concatenate([t.numpy() for t in z]) for z in
                  zip(*[sample(ids[i:i + 100], False) for i in range(0, a.val, 100)]))
    sets = {"val": (xa, ya, va), "val2": D.val_arrays(D.make_sampler(val2, 0.56, 0.9), int(val2.shape[0]))}

    flow, channels = frozen_flow(a.variant, a.arch, a.weights)
    conf = head(channels)
    lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, a.steps, alpha=0.01)
    opt = tf.keras.optimizers.Adam(lr)
    log(f"{a.variant} {a.arch}: frozen flow model, head on {channels} features, {conf.count_params()} params")

    @tf.function
    def train_batch():
        x, y, v = sample(tf.random.uniform([a.batch - b2], 0, n_train, tf.int32), True)
        x2, y2, v2 = sample2(tf.random.uniform([b2], 0, int(data2.shape[0]), tf.int32), True)
        x, y, v = tf.concat([x, x2], 0), tf.concat([y, y2], 0), tf.concat([v, v2], 0)
        if bz:
            xz, yz, vz = D.zero_motion(x[:bz])
            x, y, v = tf.concat([xz, x[bz:]], 0), tf.concat([yz, y[bz:]], 0), tf.concat([vz, v[bz:]], 0)
        return x, y, v

    @tf.function(jit_compile=True)
    def step(x, y, v):
        f, feat = flow(x, training=False)
        e, mask = cell_error(f, y, v)
        with tf.GradientTape() as tape:
            loss, _ = nll(conf(feat, training=True), e, mask)
        opt.apply_gradients(zip(tape.gradient(loss, conf.trainable_variables), conf.trainable_variables))
        return loss

    @tf.function
    def evaluate_batch(x, y, v):
        f, feat = flow(x, training=False)
        e, mask = cell_error(f, y, v)
        loss, b = nll(conf(feat, training=False), e, mask)
        return loss, b, e, mask

    def validate():
        # Per set: the loss, mean predicted vs actual error, and the mean error of the half of
        # the cells the head is most confident about (vs all cells, and vs the best possible half).
        text, total = [], 0.0
        for name, (x, y, v) in sets.items():
            bs, es, ms, ls = [], [], [], []
            for i in range(0, len(x), 100):
                loss, b, e, m = evaluate_batch(x[i:i + 100], y[i:i + 100], v[i:i + 100])
                ls.append(float(loss)); bs.append(b.numpy().ravel()); es.append(e.numpy().ravel()); ms.append(m.numpy().ravel() > 0)
            b, e, m = np.concatenate(bs), np.concatenate(es), np.concatenate(ms)
            b, e = b[m], e[m]
            half = len(e) // 2
            conf50 = e[np.argsort(b)[:half]].mean()
            oracle = np.sort(e)[:half].mean()
            total += float(np.mean(ls))
            text.append(f"{name}: loss {np.mean(ls):.3f}, error {e.mean():.3f} predicted {b.mean():.3f}, "
                        f"most confident half {conf50:.3f} (best possible {oracle:.3f})")
        return total, " | ".join(text)

    score, text = validate()
    log(f"initial {text}")
    best = float("inf")
    t0, lsum = time.time(), 0.0
    for cur in range(1, a.steps + 1):
        lsum += float(step(*train_batch()))
        if cur % a.val_every == 0 or cur == a.steps:
            score, text = validate()
            tag = ""
            if score < best:
                best = score
                conf.save_weights(str(a.out / "head.weights.h5"))
                (a.out / "head.json").write_text(json.dumps({"step": cur, "score": score, "val": text}))
                tag = " (best)"
            log(f"step {cur}/{a.steps} train loss {lsum / a.val_every:.3f} lr {float(lr(cur)):.2e} "
                f"{cur / (time.time() - t0):.0f} steps/s | {text}{tag}")
            lsum = 0.0
    log(f"DONE: best validation loss {best:.3f}")


if __name__ == "__main__":
    main()
