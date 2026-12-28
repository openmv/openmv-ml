# YOLOX's losses, with its SimOTA assignment done for the whole batch at once.
import torch
import torch.nn.functional as F
from models import decode

CENTER_RADIUS, CANDIDATES = 1.5, 10
IOU_WEIGHT, BOX_WEIGHT = 3.0, 5.0


def iou_xywh(a, b):
    lo = torch.maximum(a[..., :2] - a[..., 2:] / 2, b[..., :2] - b[..., 2:] / 2)
    hi = torch.minimum(a[..., :2] + a[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2)
    inter = (hi - lo).clamp(min=0).prod(-1)
    return inter / (a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter + 1e-16)


@torch.no_grad()
def assign(boxes, obj, cls, cells, gt, label, valid):
    # gt (N, G, 4) as cx, cy, w, h, label (N, G), valid (N, G). Returns the positive cells
    # (N, A), and the object and the IoU of each.
    center = (cells[:, :2] + 0.5) * cells[:, 2:]
    near = ((center - gt[:, :, None, :2]).abs() < CENTER_RADIUS * cells[:, 2:]).all(-1) & valid[..., None]
    allowed = near.any(1, keepdim=True)     # Cells near any object can go to any other.
    iou = iou_xywh(gt[:, :, None], boxes[:, None]) * allowed * valid[..., None]
    p = (cls.sigmoid() * obj.sigmoid()[..., None]).sqrt().clamp(1e-7, 1 - 1e-7)
    log_p, log_n = p.log(), (1 - p).log()
    at = label[:, None].expand(-1, p.shape[1], -1)
    cost = -(log_p - log_n).gather(2, at) - log_n.sum(-1, keepdim=True)
    cost = cost.transpose(1, 2) - IOU_WEIGHT * (iou + 1e-8).log() + 1e6 * ~near
    cost = cost.masked_fill(~(allowed & valid[..., None]), float("inf"))
    k = iou.topk(CANDIDATES, -1)[0].sum(-1).int().clamp(min=1)
    low, order = cost.topk(CANDIDATES, -1, largest=False)
    pick = (torch.arange(CANDIDATES, device=k.device) < k[..., None]) & low.isfinite()
    match = torch.zeros_like(cost, dtype=torch.bool).scatter_(-1, order, pick)
    best = cost.masked_fill(~match, float("inf")).argmin(1)
    many = match.sum(1) > 1
    best = torch.where(many, cost.argmin(1), best)      # Shared cells go to the lowest cost.
    return match.any(1), best, iou.gather(1, best[:, None])[:, 0]


def loss_fn(outputs, target, l1=False):
    # target (N, G, 5) as x1, y1, x2, y2, class in pixels, padded with zeros.
    boxes, raw, obj, cls, cells = decode(outputs)
    gt = torch.cat([(target[..., :2] + target[..., 2:4]) / 2, target[..., 2:4] - target[..., :2]], -1)
    valid = gt[..., 2] > 0
    label = target[..., 4].long()
    pos, which, iou = assign(boxes.detach(), obj.detach(), cls.detach(), cells, gt, label, valid)
    num = pos.sum().clamp(min=1)
    n, a = pos.nonzero(as_tuple=True)
    g = gt[n, which[n, a]]
    box = (1 - iou_xywh(boxes[n, a], g) ** 2).sum() / num
    t = F.one_hot(label[n, which[n, a]], cls.shape[-1]) * iou[n, a, None]
    c = F.binary_cross_entropy_with_logits(cls[n, a], t, reduction="sum") / num
    o = F.binary_cross_entropy_with_logits(obj, pos.float(), reduction="sum") / num
    total = BOX_WEIGHT * box + o + c
    if l1:
        s = cells[a]
        r = torch.cat([g[:, :2] / s[:, 2:] - s[:, :2], (g[:, 2:] / s[:, 2:] + 1e-8).log()], -1)
        total = total + (raw[n, a] - r).abs().sum() / num
    return total, torch.stack([box, o, c]).detach()
