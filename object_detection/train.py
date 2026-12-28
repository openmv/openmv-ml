# Trains YOLOX-Nano, with the settings of the YOLOX paper for its small models.
# Usage: python train.py <out_dir> [options], see --help.
import argparse
import copy
import json
import math
import os
import time
import numpy as np
import torch
from evaluate import coco_images, coco_score, results
from data import Data
from loss import loss_fn
from models import YoloxNano, decode
from prep import letterbox
from PIL import Image

MOMENTUM, WEIGHT_DECAY, EMA = 0.9, 5e-4, 0.9998


def load_val(coco, size, limit):
    gt, ids, paths = coco_images(coco, limit)
    val = [letterbox(Image.open(p).convert("RGB"), size) for p in paths]
    return gt, ids, torch.from_numpy(np.stack([v[0] for v in val])), [v[1] for v in val]


@torch.no_grad()
def validate(model, val, device, classes):
    gt, ids, images, scales = val
    cats = sorted(gt.getCatIds())
    cats = cats if classes is None else [cats[c] for c in classes]
    dets = []
    for i in range(0, len(ids), 100):
        out = model(images[i:i + 100].to(device).permute(0, 3, 1, 2).float() / 255)
        boxes, _, obj, cls, _ = decode(out)
        scores = cls.sigmoid() * obj.sigmoid()[..., None]
        for k in range(len(boxes)):
            dets += results(ids[i + k], boxes[k], scores[k], scales[i + k], cats)
    return coco_score(gt, ids, dets, cats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--data", required=True, help="Prefix of the training arrays from prep.py")
    p.add_argument("--coco", required=True, help="COCO directory, for validation")
    p.add_argument("--init", help="Checkpoint to start from, default the COCO weights")
    p.add_argument("--classes", type=int, nargs="*", help="COCO class indices to keep, default all")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01, help="For a batch of 64")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--no-mosaic", type=int, default=15, help="Last epochs without mosaic")
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--int8", action="store_true", help="Quantization-aware training")
    p.add_argument("--resume", action="store_true", help="Continue the --int8 training of --init")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)

    ckpt = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    model = ckpt["model"] if ckpt else YoloxNano()
    if a.classes is not None and model.head.cls_preds[0].out_channels != len(a.classes):
        model.keep_classes(a.classes)
    data = Data(a.data, device, a.classes)
    if a.int8 and not a.resume:
        few = data.images[:256].permute(0, 3, 1, 2).float() / 255
        model.eval().for_int8(torch.nn.functional.interpolate(few, (a.size, a.size), mode="area").cpu())
    base = copy.deepcopy(model)
    if a.int8:
        import torchao.quantization.pt2e as pt2e
        from quant import prepare
        model = prepare(model, a.size)
        if a.resume:
            model.load_state_dict(ckpt["int8"])
            model.apply(pt2e.enable_observer)
        train, evaluate = pt2e.move_exported_model_to_train, pt2e.move_exported_model_to_eval
    else:
        train, evaluate = lambda m: m.train(), lambda m: m.eval()
    model = model.to(device)
    ema = None if a.int8 else copy.deepcopy(model).eval()

    val = load_val(a.coco, a.size, a.val_limit)
    decay = [q for q in model.parameters() if q.dim() > 1]
    other = [q for q in model.parameters() if q.dim() <= 1]
    lr = a.lr * a.batch / 64
    opt = torch.optim.SGD([{"params": other}, {"params": decay, "weight_decay": WEIGHT_DECAY}], lr=lr,
                          momentum=MOMENTUM, nesterov=True)
    steps = len(data.images) // a.batch
    total, warm = steps * a.epochs, steps * min(5, max(1, a.epochs // 10))
    print(json.dumps({**vars(a), "images": len(data.images), "steps": total,
                      "parameters": sum(q.numel() for q in base.parameters())}), flush=True)

    step, best, size = 0, -1.0, a.size
    for epoch in range(a.epochs):
        start, sums = time.time(), torch.zeros(3, device=device)
        train(model)
        last = epoch >= a.epochs - a.no_mosaic
        if a.int8 and epoch >= a.epochs // 2:
            # Fixes the ranges, and the batch norms, for the rest of the training.
            model.apply(pt2e.disable_observer)
            evaluate(model)
        for idx in torch.randperm(len(data.images), device=device)[:steps * a.batch].split(a.batch):
            if not a.int8 and step % 10 == 0:
                size = a.size + 32 * int(torch.randint(-2, 4, ()))      # 192 to 352 for 256.
            rate = lr * (step / warm) ** 2 if step < warm else \
                lr * (0.05 + 0.95 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) / 2)
            for g in opt.param_groups:
                g["lr"] = rate
            x, target = data.batch(idx, size, mosaic=not last)
            with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda" and not a.int8):
                y = model(x)
            loss, parts = loss_fn(y, target, l1=last)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.int8:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            step += 1
            if ema is not None:
                d = EMA * (1 - math.exp(-step / 2000))
                with torch.no_grad():
                    for e, q in zip(ema.state_dict().values(), model.state_dict().values()):
                        e.lerp_(q, 1 - d) if e.is_floating_point() else e.copy_(q)
            sums += parts
        line = {"epoch": epoch + 1, "loss": [round(v, 3) for v in (sums / steps).tolist()],
                "seconds": round(time.time() - start, 1)}
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            evaluate(model)
            frozen = copy.deepcopy(model.state_dict()) if a.int8 else None
            line.update(validate(model if a.int8 else ema, val, device, a.classes))
            if a.int8:
                model.load_state_dict(frozen)       # Undoes the ranges seen in validation.
            keep = {"model": base, "size": a.size, "int8": model.state_dict()} if a.int8 else \
                {"model": ema, "size": a.size}
            torch.save({**keep, "log": line}, os.path.join(a.out, "last.pt"))
            if a.int8:
                torch.save({**keep, "log": line}, os.path.join(a.out, f"epoch{epoch + 1:02d}.pt"))
            ready = not a.int8 or epoch >= a.epochs // 2
            if ready and line["AP"] > best:
                best = line["AP"]
                torch.save({**keep, "log": line}, os.path.join(a.out, "best.pt"))
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
