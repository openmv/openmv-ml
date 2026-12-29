# Train NanoFlowNet or NanoFlowNet-s (nanoflownet_model.py, upstream architecture) from scratch on
# AutoFlow + TartanAir gray caches, with upstream's loss: the end-point error of each flow output
# resized bilinearly to the input, weights 1 / 0.5 / 0.25, here over the pixels with known flow.
# Each batch is half AutoFlow (its last --val samples held out) and half TartanAir, and a share
# of the pairs (--zero-motion) is replaced by zero-motion pairs (flow_data.zero_motion).
# The caches live in GPU memory; sampling and augmentation run on the GPU. The learning rate
# halves when the validation score (the mean of the AutoFlow and TartanAir EPEs) stops improving.
# Then --qat-steps of quantization-aware fine-tuning (qat.py) from the best float weights, as the
# TF QAT guide and NVIDIA's INT8 whitepaper do (QAT from scratch is unstable for this network):
# learning rate --qat-lr, cosine decay to a tenth. export_nano.py --qat converts the result.
# Output: <out>/train.log, best.weights.h5 / best.json (float phase), best_qat.weights.h5 /
# best_qat.json (QAT phase), ckpt/ (float phase, resumable).
# --arch with several nanoflownet_model.ARCHS trains them side by side in one process on the
# same batches (one copy of the data on the GPU), each with its own optimizer, schedule, early
# stop and outputs in <out>/<arch>/.
#
#   python -I train_nano.py --variant nanoflownet --cache datasets/cache/autoflow_s050_gray \
#       --cache2 datasets/cache/h2/tartanair_gray_train --val-cache2 datasets/cache/h2/tartanair_gray_val \
#       --out runs/nanoflownet_v3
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

LOSS_WEIGHTS = (1.0, 0.5, 0.25)  # upstream: output, stage4_out, stage5_out


class Log:
    def __init__(self, path, tag=""):
        self.f = open(path, "a", buffering=1)
        self.tag = tag

    def __call__(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(self.tag + line, flush=True)
        self.f.write(line + "\n")


def epe(pred, target, valid):
    """Upstream's end-point error of a prediction resized to the target, over the valid pixels.
    The epsilon keeps the gradient finite at exactly zero error (zero-motion pairs)."""
    pred = tf.image.resize(pred, (D.IN_H, D.IN_W), "bilinear")
    e = tf.sqrt(tf.reduce_sum(tf.square(pred - target), -1, keepdims=True) + 1e-8)
    return tf.reduce_sum(e * valid) / tf.maximum(tf.reduce_sum(valid), 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["nanoflownet", "nanoflownet-s"], required=True)
    p.add_argument("--arch", nargs="+", choices=nanoflownet_model.ARCHS, default=["mul"],
                   help="architecture(s) (nanoflownet_model.ARCHS); several train side by side")
    p.add_argument("--cache", type=Path, required=True, help="AutoFlow gray cache")
    p.add_argument("--cache2", type=Path, required=True, help="TartanAir gray train cache")
    p.add_argument("--val-cache2", type=Path, required=True, help="TartanAir gray validation cache")
    p.add_argument("--val", type=int, default=1000, help="last N AutoFlow samples held out")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=400000, help="upper limit")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--mix", type=float, default=0.5, help="share of each batch from TartanAir")
    p.add_argument("--zero-motion", type=float, default=0.05, help="share of pairs made zero-motion")
    p.add_argument("--lr", type=float, default=1e-3, help="upstream's Adam learning rate")
    p.add_argument("--patience", type=int, default=30000, help="steps without gain before the lr halves")
    p.add_argument("--min-delta", type=float, default=0.002, help="score gain that counts (px)")
    p.add_argument("--max-halvings", type=int, default=4, help="stop at the next plateau after these")
    p.add_argument("--scale", type=float, nargs=2, default=[0.56, 0.9], help="crop scale range")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    p.add_argument("--no-xla", action="store_true")
    p.add_argument("--qat-steps", type=int, default=40000, help="QAT fine-tuning steps after the float phase (0: none)")
    p.add_argument("--qat-lr", type=float, default=1e-4, help="QAT fine-tuning start lr (cosine decay to a tenth)")
    p.add_argument("--n6-dark", help="npz of real dark static frames (flow_data.n6_dark_pairs), checked in validation")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")
    for g in tf.config.list_physical_devices("GPU"):  # several runs can share one GPU
        tf.config.experimental.set_memory_growth(g, True)

    a.out.mkdir(parents=True, exist_ok=True)
    log = Log(a.out / "train.log")
    log(f"args {json.dumps({k: str(v) for k, v in vars(a).items()})}")
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    log(f"TF {tf.__version__}, GPUs {[d.name for d in tf.config.get_visible_devices('GPU')]}")

    def variable(path):
        t = time.time()
        packed = D.load(path)
        with tf.device("/CPU:0" if a.cpu else "/GPU:0"):
            var = tf.Variable(packed, trainable=False)
        log(f"{path}: {packed.shape[0]} samples {packed.shape[1:3]} in {time.time() - t:.0f}s")
        return var

    data, data2, val2 = variable(a.cache), variable(a.cache2), variable(a.val_cache2)
    n_train = int(data.shape[0]) - a.val
    sample, sample2 = D.make_sampler(data, *a.scale), D.make_sampler(data2, *a.scale)
    b2 = int(round(a.batch * a.mix))
    bz = int(round(a.batch * a.zero_motion))

    # Validation: the held-out AutoFlow samples and the TartanAir validation cache (center
    # crops), and zero-motion pairs made from the AutoFlow ones (fixed seed).
    ids = tf.range(n_train, int(data.shape[0]))
    xa, ya, va = (np.concatenate([t.numpy() for t in z]) for z in
                  zip(*[sample(ids[i:i + 100], False) for i in range(0, a.val, 100)]))
    sets = {"val": (xa, ya, va), "val2": D.val_arrays(D.make_sampler(val2, *a.scale), int(val2.shape[0]))}
    static = D.static_sets(xa[:400], n6_dark=a.n6_dark)

    multi = len(a.arch) > 1
    log(f"{a.variant} {a.arch}: batch {a.batch} ({b2} TartanAir, {bz} zero-motion)")

    @tf.function
    def train_batch():
        x, y, v = sample(tf.random.uniform([a.batch - b2], 0, n_train, tf.int32), True)
        x2, y2, v2 = sample2(tf.random.uniform([b2], 0, int(data2.shape[0]), tf.int32), True)
        x, y, v = tf.concat([x, x2], 0), tf.concat([y, y2], 0), tf.concat([v, v2], 0)
        if bz:
            # The first bz pairs (from AutoFlow) become zero-motion pairs.
            xz, yz, vz = D.zero_motion(x[:bz])
            x, y, v = tf.concat([xz, x[bz:]], 0), tf.concat([yz, y[bz:]], 0), tf.concat([vz, v[bz:]], 0)
        return x, y, v

    def make_step(model, opt):
        @tf.function(jit_compile=not a.no_xla)
        def train_step(x, y, v):
            with tf.GradientTape() as tape:
                outs = model(x, training=True)
                terms = [epe(o, y, v) for o in outs]
                loss = tf.add_n([w * t for w, t in zip(LOSS_WEIGHTS, terms)])
            opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
            return loss, terms[0]

        return train_step

    def make_validate(model):
        @tf.function
        def predict(x):
            return model(x, training=False)[0]

        def validate():
            res, text = D.evaluate(lambda x: predict(tf.constant(x)).numpy(), sets, static)
            score = (res["val"] + res["val2"]) / 2
            return score, f"{text} | score {score:.3f}"

        return validate

    # One run per architecture (its own model, optimizer, schedule state, checkpoints and log).
    runs = []
    for arch in a.arch:
        r = {"arch": arch, "out": a.out / arch if multi else a.out}
        r["out"].mkdir(parents=True, exist_ok=True)
        r["log"] = Log(r["out"] / "train.log", f"[{arch}] ") if multi else log
        r["model"] = model = nanoflownet_model.build(a.variant, training=True, arch=arch)
        r["opt"] = opt = tf.keras.optimizers.Adam(a.lr)
        r["step"] = step = tf.Variable(0, dtype=tf.int64)
        r["ckpt"] = tf.train.Checkpoint(model=model, opt=opt, step=step)
        r["mgr"] = tf.train.CheckpointManager(r["ckpt"], r["out"] / "ckpt", max_to_keep=3)
        r["state_file"] = r["out"] / "state.json"
        r["state"] = {"lr": a.lr, "halvings": 0, "best": float("inf"), "best_step": 0, "improved_step": 0}
        if a.resume and r["mgr"].latest_checkpoint:
            r["ckpt"].restore(r["mgr"].latest_checkpoint)
            r["state"] = json.loads(r["state_file"].read_text())
            opt.learning_rate = r["state"]["lr"]
            r["log"](f"resumed {r['mgr'].latest_checkpoint} at step {int(step.numpy())}, state {r['state']}")
        r["validate"] = make_validate(model)
        r["log"](f"{a.variant} arch {arch}: {model.count_params()} params")
        score, text = r["validate"]()
        r["log"](f"training up to {a.steps} steps, lr {r['state']['lr']}; initial {text}")
        r.update(loss_sum=0.0, epe_sum=0.0, k=0, t0=time.time(), s0=int(step.numpy()), stop=None)
        runs.append(r)

    def finish(r):
        r["model"].save_weights(str(r["out"] / "final.weights.h5"))
        st = r["state"]
        r["log"](f"TRAINING DONE at step {int(r['step'].numpy())} ({r['stop'] or 'step limit'}): best score "
                 f"{st['best']:.3f} at step {st['best_step']}, {(time.time() - r['t0']) / 60:.0f} min")

    def make_group_step(group):
        # One compiled step that updates every model of the group on the same batch, so the GPU
        # runs them as one program (rebuilt when a run stops).
        @tf.function(jit_compile=not a.no_xla)
        def group_step(x, y, v):
            out = []
            for r in group:
                model, opt = r["model"], r["opt"]
                with tf.GradientTape() as tape:
                    terms = [epe(o, y, v) for o in model(x, training=True)]
                    loss = tf.add_n([w * t for w, t in zip(LOSS_WEIGHTS, terms)])
                opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
                out.append((loss, terms[0]))
            return out

        return group_step

    active = [r for r in runs if int(r["step"].numpy()) < a.steps]
    for r in runs:
        if r not in active:
            finish(r)
    group_step = make_group_step(list(active)) if active else None
    while active:
        x, y, v = train_batch()
        results = group_step(x, y, v)
        changed = False
        for r, (loss, e) in zip(list(active), results):
            r["step"].assign_add(1)
            cur = int(r["step"].numpy())
            r["loss_sum"] += float(loss)
            r["epe_sum"] += float(e)
            r["k"] += 1
            if not np.isfinite(float(loss)):
                r["log"](f"step {cur}: loss is {float(loss)}, stopping")
                sys.exit(1)
            if cur % a.log_every == 0:
                rate = (cur - r["s0"]) / (time.time() - r["t0"])
                r["log"](f"step {cur}/{a.steps} loss {r['loss_sum'] / r['k']:.3f} epe {r['epe_sum'] / r['k']:.3f} "
                         f"lr {float(r['opt'].learning_rate):.2e} {rate:.0f} steps/s")
                r.update(loss_sum=0.0, epe_sum=0.0, k=0)
            if cur % a.val_every == 0 or cur == a.steps:
                score, text = r["validate"]()
                st, tag = r["state"], ""
                if score < st["best"]:
                    if score < st["best"] - a.min_delta:
                        st["improved_step"] = cur
                    st["best"], st["best_step"] = score, cur
                    r["model"].save_weights(str(r["out"] / "best.weights.h5"))
                    (r["out"] / "best.json").write_text(json.dumps({"step": cur, "score": score, "val": text}))
                    tag = " (best)"
                elif cur - st["improved_step"] >= a.patience:
                    if st["halvings"] >= a.max_halvings:
                        r["stop"] = f"no gain of {a.min_delta} px in {a.patience} steps after {a.max_halvings} halvings"
                    else:
                        st["halvings"] += 1
                        st["lr"] *= 0.5
                        st["improved_step"] = cur
                        r["opt"].learning_rate = st["lr"]
                        tag = f" (plateau: lr halved to {st['lr']:.2e})"
                r["log"](f"step {cur} {text}{tag}")
                r["mgr"].save(checkpoint_number=cur)
                r["state_file"].write_text(json.dumps(st))
            if r["stop"] or cur >= a.steps:
                finish(r)
                active.remove(r)
                changed = True
        if changed and active:
            group_step = make_group_step(list(active))
    if a.qat_steps:
        for r in runs:
            qat_phase(r["model"], make_step, make_validate, train_batch, r["log"], a, r["out"])


def qat_phase(model, make_step, make_validate, train_batch, log, a, out):
    """QAT fine-tuning from the best float weights for a.qat_steps steps; the best (by validation
    score) QAT weights go to <out>/best_qat.weights.h5."""
    import qat

    model.load_weights(str(out / "best.weights.h5"))
    validate_float = make_validate(model)
    score, text = validate_float()
    log(f"QAT: from the best float weights ({text})")
    qmodel = qat.quantize(model)
    lr = tf.keras.optimizers.schedules.CosineDecay(a.qat_lr, a.qat_steps, alpha=0.1)
    opt = tf.keras.optimizers.Adam(lr)
    train_step, validate = make_step(qmodel, opt), make_validate(qmodel)
    best, best_step = float("inf"), 0
    score, text = validate()
    log(f"QAT: {a.qat_steps} steps, lr {a.qat_lr} cosine to {a.qat_lr / 10}; initial {text}")
    loss_sum = epe_sum = 0.0
    k, t0 = 0, time.time()
    for cur in range(1, a.qat_steps + 1):
        loss, e = train_step(*train_batch())
        loss_sum, epe_sum, k = loss_sum + float(loss), epe_sum + float(e), k + 1
        if not np.isfinite(float(loss)):
            log(f"QAT step {cur}: loss is {float(loss)}, stopping")
            sys.exit(1)
        if cur % a.log_every == 0:
            log(f"QAT step {cur}/{a.qat_steps} loss {loss_sum / k:.3f} epe {epe_sum / k:.3f} "
                f"lr {float(lr(cur)):.2e} {cur / (time.time() - t0):.0f} steps/s")
            loss_sum = epe_sum = 0.0
            k = 0
        if cur % a.val_every == 0 or cur == a.qat_steps:
            score, text = validate()
            tag = ""
            if score < best:
                best, best_step = score, cur
                qmodel.save_weights(str(out / "best_qat.weights.h5"))
                (out / "best_qat.json").write_text(json.dumps({"step": cur, "score": score, "val": text}))
                tag = " (best)"
            log(f"QAT step {cur} {text}{tag}")
    log(f"QAT DONE: best score {best:.3f} at QAT step {best_step}, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
