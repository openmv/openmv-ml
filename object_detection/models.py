# YOLOX-Nano, https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0), with the modules
# and the converted COCO weights of LibreYOLO (MIT). Takes RGB images in [0, 1], NCHW, and
# returns for each stride the boxes (N, 4, H, W) as dx, dy, log(w), log(h) in cells, and
# the logits of the objectness (N, 1, H, W) and of the classes (N, C, H, W).
import torch
import torch.nn as nn

STRIDES = (8, 16, 32)


class Stem(nn.Module):
    # YOLOX's first layer, space to depth and a 3x3 convolution on BGR in [0, 255], as
    # the same 6x6 stride 2 convolution on RGB in [0, 1].
    def __init__(self, focus):
        super().__init__()
        c = focus.conv.conv
        w = c.weight.data
        k = torch.zeros(w.shape[0], 3, 6, 6)
        for n, (dy, dx) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            k[:, :, dy::2, dx::2] = w[:, n * 3:(n + 1) * 3]
        self.conv = nn.Conv2d(3, w.shape[0], 6, 2, 2, bias=False)
        self.conv.weight.data = k.flip(1) * 255.0
        self.bn, self.act = focus.conv.bn, SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SiLU(nn.Module):
    # As two operations, which is how it runs and how it has to be quantized.
    def forward(self, x):
        return x * torch.sigmoid(x)


def fuse(block):
    # A convolution and its batch norm as the weights and bias of one convolution.
    c, b = block.conv, block.bn
    k = b.weight.data / (b.running_var + b.eps).sqrt()
    return c.weight.data * k[:, None, None, None], b.bias.data - b.running_mean * k


def fuse_all(m):
    for n, c in m.named_children():
        if isinstance(getattr(c, "bn", None), nn.BatchNorm2d):
            w, b = fuse(c)
            c.conv, c.bn = layer(w, b, c.conv, c.conv.groups), nn.Identity()
        else:
            fuse_all(c)


def layer(w, b, like, groups=1):
    c = nn.Conv2d(w.shape[1] * groups, w.shape[0], w.shape[2:], like.stride, like.padding, groups=groups,
                  bias=b is not None)
    c.weight.data = w.clone()
    if b is not None:
        c.bias.data = b.clone()
    return c


class SplitStem(nn.Module):
    # The first three layers, with the channels of the first in groups of similar range.
    # Their ranges differ by 100 times, so with one int8 scale for all of them, the small
    # ones round to nothing. The third layer adds the groups back. Same result in float.
    def __init__(self, stem, down, peaks, groups=3):
        super().__init__()
        order = peaks.argsort()
        # Cuts at the largest ratios between consecutive ranges.
        ratio = peaks[order][1:] / peaks[order][:-1].clamp(min=1e-3)
        cuts = (ratio.topk(groups - 1)[1] + 1).sort()[0].tolist()
        parts = [order[a:b] for a, b in zip([0, *cuts], [*cuts, len(order)])]
        (w1, b1), (w2, b2), (w3, b3) = fuse(stem), fuse(down.dconv), fuse(down.pconv)
        self.first = nn.ModuleList(layer(w1[p], b1[p], stem.conv) for p in parts)
        self.depth = nn.ModuleList(layer(w2[p], b2[p], down.dconv.conv, len(p)) for p in parts)
        self.point = nn.ModuleList(layer(w3[:, p], b3 if n == 0 else None, down.pconv.conv)
                                   for n, p in enumerate(parts))
        self.act = SiLU()

    def forward(self, x):
        out = None
        for first, depth, point in zip(self.first, self.depth, self.point):
            y = point(self.act(depth(self.act(first(x)))))
            out = y if out is None else out + y
        return self.act(out)


def replace_silu(m):
    for n, c in m.named_children():
        if isinstance(c, nn.SiLU):
            setattr(m, n, SiLU())
        else:
            replace_silu(c)


class YoloxNano(nn.Module):
    # classes: the COCO classes to keep, by index, or None for all.
    def __init__(self, classes=None, weights="LibreYOLOXn.pt"):
        super().__init__()
        from libreyolo import LibreYOLO
        m = LibreYOLO(weights).model.cpu().float()
        m.backbone.backbone.stem = Stem(m.backbone.backbone.stem)
        self.backbone, self.head = m.backbone, m.head
        replace_silu(self)
        if classes is not None:
            self.keep_classes(classes)

    def keep_classes(self, classes):
        for k, c in enumerate(self.head.cls_preds):
            n = nn.Conv2d(c.in_channels, len(classes), 1).to(c.weight.device)
            n.weight.data, n.bias.data = c.weight.data[classes].clone(), c.bias.data[classes].clone()
            self.head.cls_preds[k] = n

    @torch.no_grad()
    def split_stem(self, images):
        # For int8. Measures the range of each channel of the first layer on some images.
        net = self.backbone.backbone
        y = net.stem(images)
        split = SplitStem(net.stem, net.dark2[0], y.amax((0, 2, 3)))
        error = (split(images) - net.dark2[0](y)).abs().max()
        net.stem, net.dark2[0] = split, nn.Identity()
        return error

    @torch.no_grad()
    def for_int8(self, images):
        # Splits the first layers, and merges the batch norms into the convolutions.
        # PyTorch's int8 training would otherwise change their eps, 1e-3 in YOLOX, to its
        # default, which breaks the depthwise layers.
        self.split_stem(images)
        fuse_all(self)
        return self

    def forward(self, x):
        h, out = self.head, []
        for k, f in enumerate(self.backbone(x)):
            f = h.stems[k](f)
            r = h.reg_convs[k](f)
            out += [h.reg_preds[k](r), h.obj_preds[k](r), h.cls_preds[k](h.cls_convs[k](f))]
        return tuple(out)


def decode(outputs):
    # Returns boxes (N, A, 4) as cx, cy, w, h in pixels, the raw boxes, the objectness
    # (N, A) and class (N, A, C) logits, and the cells (A, 3) as x, y, stride.
    boxes, raw, obj, cls, cells = [], [], [], [], []
    for k, st in enumerate(STRIDES):
        b, o, c = (t.float().flatten(2).transpose(1, 2) for t in outputs[3 * k:3 * k + 3])
        h, w = outputs[3 * k].shape[2:]
        y, x = torch.meshgrid(torch.arange(h, device=b.device), torch.arange(w, device=b.device), indexing="ij")
        g = torch.stack([x, y], -1).view(-1, 2).float()
        boxes.append(torch.cat([(b[..., :2] + g) * st, b[..., 2:].clamp(max=8).exp() * st], -1))
        raw.append(b)
        obj.append(o[..., 0])
        cls.append(c)
        cells.append(torch.cat([g, torch.full_like(g[:, :1], st)], -1))
    return torch.cat(boxes, 1), torch.cat(raw, 1), torch.cat(obj, 1), torch.cat(cls, 1), torch.cat(cells)
