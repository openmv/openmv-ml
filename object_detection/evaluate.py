# Scores a .tflite from export.py on COCO.
# Usage: python evaluate.py <coco_dir> <model.tflite> [limit] [COCO class indices, default all]
import contextlib
import io
import json
import os
import sys
from multiprocessing import get_context
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from prep import letterbox

SPLIT = "val2017"
MIN_SCORE, NMS_IOU, MAX_BOXES = 0.001, 0.65, 100


def results(image_id, boxes, scores, scale, cats):
    # Boxes (A, 4) as cx, cy, w, h in network pixels and scores (A, C) -> COCO results.
    a, c = (scores > MIN_SCORE).nonzero(as_tuple=True)
    s, b = scores[a, c], boxes[a]
    b = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    k = batched_nms(b, s, c, NMS_IOU)[:MAX_BOXES]
    sx, sy, px, py = scale
    b = ((b[k].cpu().numpy() - [px, py, px, py]) / [sx, sy, sx, sy]).tolist()
    return [{"image_id": image_id, "category_id": cats[j], "score": v, "bbox": [x1, y1, x2 - x1, y2 - y1]}
            for (x1, y1, x2, y2), v, j in zip(b, s[k].tolist(), c[k].tolist())]


def coco_images(coco, limit=None):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(os.path.join(coco, "annotations", f"instances_{SPLIT}.json"))
    ids = sorted(gt.getImgIds())[:limit]
    return gt, ids, [os.path.join(coco, SPLIT, gt.loadImgs(i)[0]["file_name"]) for i in ids]


def coco_score(gt, ids, dets, cats):
    from pycocotools.cocoeval import COCOeval
    names = ("AP", "AP50", "AP75", "APs", "APm", "APl")
    if not dets:
        return dict.fromkeys(names, 0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(dets), "bbox")
        e.params.catIds, e.params.imgIds = cats, ids
        e.evaluate()
        e.accumulate()
        e.summarize()
    return dict(zip(names, (round(float(v), 4) for v in e.stats[:6])))


def decode(outputs, classes):
    # Outputs (H, W, C) in any order: 4 channels are boxes. Of the single channels, with
    # one class, both are multiplied, so their order doesn't matter.
    boxes, scores = [], []
    size = 8 * max(o.shape[0] for o in outputs)
    for n in sorted({o.shape[0] for o in outputs}):
        o = [v for v in outputs if v.shape[0] == n]
        b = next(v for v in o if v.shape[2] == 4)
        g = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy"), -1)
        boxes.append(torch.cat([b[..., :2] + g, b[..., 2:].exp()], -1).view(-1, 4) * size / n)
        one = [v.sigmoid() for v in o if v.shape[2] == 1]
        if classes == 1:
            s = one[0] * one[1]
        else:
            c = next(v for v in o if v.shape[2] == classes).sigmoid()
            # The other single channel is the best class.
            best = c.amax(-1, keepdim=True)
            s = c * max(one, key=lambda v: float((v - best).abs().max()))
        scores.append(s.view(-1, classes))
    return torch.cat(boxes), torch.cat(scores)


def start(path, count):
    global net, classes
    from ai_edge_litert.interpreter import Interpreter
    torch.set_num_threads(1)
    net, classes = Interpreter(model_path=path, num_threads=1), count
    net.allocate_tensors()


def run(job):
    image_id, path, cats = job
    i = net.get_input_details()[0]
    img, scale = letterbox(Image.open(path).convert("RGB"), int(i["shape"][1]))
    s, z = i["quantization"]
    net.set_tensor(i["index"], np.round(img / 255 / s + z).clip(-128, 127).astype(np.int8)[None])
    net.invoke()
    out = []
    for o in net.get_output_details():
        s, z = o["quantization"]
        out.append(torch.from_numpy((net.get_tensor(o["index"])[0].astype(np.float32) - z) * s))
    return results(image_id, *decode(out, classes), scale, cats)


def score(coco, model, limit=None, classes=None):
    gt, ids, paths = coco_images(coco, limit)
    cats = sorted(gt.getCatIds())
    cats = cats if classes is None else [cats[c] for c in classes]
    with get_context("spawn").Pool(min(16, os.cpu_count()), start, (model, len(cats))) as pool:
        dets = sum(pool.imap(run, [(i, p, cats) for i, p in zip(ids, paths)], 16), [])
    return {"model": os.path.basename(model), "images": len(ids), **coco_score(gt, ids, dets, cats)}


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2], int(sys.argv[3]) or None if len(sys.argv) > 3 else None,
                           [int(c) for c in sys.argv[4:]] or None)))
