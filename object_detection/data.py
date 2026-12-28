# YOLOX's augmentation for its small models (mosaic, affine, HSV and flip), on the GPU.
import math
import numpy as np
import torch
import torch.nn.functional as F
from prep import CACHE

GRAY = 114 / 255
MOSAIC = 0.5
SCALE, DEGREES, SHEAR, TRANSLATE = (0.5, 1.5), 10.0, 2.0, 0.1
HSV = (5 / 180, 30 / 255, 30 / 255)
MAX_GT = 100


class Data:
    # classes: the class indices to keep, or None for all. Images without any are kept.
    def __init__(self, prefix, device, classes=None, images=None):
        if images is None:
            src = np.load(prefix + "_images.npy", mmap_mode="r")
            images = torch.empty(src.shape, dtype=torch.uint8, device=device)
            for i in range(0, len(src), 2048):
                images[i:i + 2048] = torch.from_numpy(np.array(src[i:i + 2048])).to(device)
        d = dict(np.load(prefix + "_boxes.npz"))      # Read once, not on each access.
        boxes = torch.zeros(len(images), MAX_GT, 5)
        for i in range(len(images)):
            b = d["boxes"][d["start"][i]:d["start"][i + 1]]
            if classes is not None:
                b = b[np.isin(b[:, 4], classes)]
                b = np.concatenate([b[:, :4], np.searchsorted(classes, b[:, 4:]).astype(np.float32)], 1)
            b = b[np.argsort(-(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))][:MAX_GT]
            boxes[i, :len(b)] = torch.from_numpy(b)
        self.images, self.boxes = images, boxes.to(device)
        self.rects = torch.from_numpy(d["rects"]).to(device)
        self.device = device

    def warp(self, idx, m, t, lo, hi, size):
        # Output pixel = m * cached pixel + t. Only shows the part of the image in the
        # cached window lo to hi. Rendered at twice the size and averaged, against aliasing.
        n = len(idx)
        inv = torch.linalg.inv(m)
        c = (torch.arange(2 * size, device=self.device) + 0.5) / 2
        out = torch.stack(torch.meshgrid(c, c, indexing="xy"), -1).view(1, -1, 2)
        p = ((out - t[:, None]) @ inv.transpose(1, 2)).view(n, 2 * size, 2 * size, 2)
        show = ((p >= lo[:, None, None]) & (p < hi[:, None, None])).all(-1)[:, None]
        x = self.images[idx].permute(0, 3, 1, 2).float() / 255 - GRAY
        x = F.avg_pool2d(F.grid_sample(x, p / CACHE * 2 - 1, align_corners=False) * show, 2)
        b = self.boxes[idx]
        real = b[..., 2] > b[..., 0]
        a, z = b[..., :2].maximum(lo[:, None]), b[..., 2:4].minimum(hi[:, None])
        z = z.maximum(a)
        corners = torch.stack([a, z, torch.stack([a[..., 0], z[..., 1]], -1), torch.stack([z[..., 0], a[..., 1]], -1)], 2)
        corners = (corners.flatten(1, 2) @ m.transpose(1, 2) + t[:, None]).view(n, -1, 4, 2)
        a, z = corners.amin(2), corners.amax(2)
        area = (b[..., 2:4] - b[..., :2]).prod(-1) * torch.linalg.det(m).abs()[:, None]
        a, z = a.clamp(0, size), z.clamp(0, size)
        ok = real & ((z - a).amin(-1) > 2) & ((z - a).prod(-1) > 0.1 * area)
        return x, torch.cat([a, z, b[..., 4:]], -1) * ok[..., None]

    def rand(self, n, lo, hi):
        return torch.rand(n, device=self.device) * (hi - lo) + lo

    def batch(self, idx, size, mosaic=True):
        n, k = len(idx), size / CACHE
        eye = torch.eye(2, device=self.device).expand(n, 2, 2)
        zero = torch.zeros(n, 2, device=self.device)
        rect = self.rects[idx]
        x, b = self.warp(idx, eye * k, zero, rect[:, :2], rect[:, :2] + rect[:, 2:], size)
        if mosaic:
            use = torch.rand(n, device=self.device) < MOSAIC
            u = lambda lo, hi: self.rand(n, lo, hi)
            angle, scale = torch.deg2rad(u(-DEGREES, DEGREES)), u(*SCALE)
            sx, sy = torch.tan(torch.deg2rad(u(-SHEAR, SHEAR))), torch.tan(torch.deg2rad(u(-SHEAR, SHEAR)))
            one = torch.ones_like(sx)
            rot = torch.stack([angle.cos(), angle.sin(), -angle.sin(), angle.cos()], -1).view(n, 2, 2)
            m = scale[:, None, None] * rot @ torch.stack([one, sx, sy, one], -1).view(n, 2, 2)
            shift = torch.stack([u(0.5 - TRANSLATE, 0.5 + TRANSLATE), u(0.5 - TRANSLATE, 0.5 + TRANSLATE)], -1) * size
            # The four images meet at a random point of a canvas of twice the size.
            meet = torch.stack([u(0.5, 1.5), u(0.5, 1.5)], -1) * size
            canvas, parts = torch.zeros_like(x), []
            for q in range(4):
                j = idx if q == 0 else torch.randint(len(self.images), (n,), device=self.device)
                r = self.rects[j]
                side = torch.tensor([q % 2, q // 2], device=self.device)
                corner = meet - (1 - side) * r[:, 2:] * k       # Of the image on the canvas.
                lo = r[:, :2] + (-corner).clamp(min=0) / k
                hi = r[:, :2] + torch.minimum(r[:, 2:], (2 * size - corner) / k)
                t = ((corner - r[:, :2] * k - size)[:, None] @ m.transpose(1, 2))[:, 0] + shift
                xi, bi = self.warp(j, m * k, t, lo, hi, size)
                canvas += xi
                parts.append(bi)
            parts = torch.cat(parts, 1)
            order = (parts[..., 2:4] - parts[..., :2]).prod(-1).argsort(1, descending=True)[:, :MAX_GT]
            parts = parts.gather(1, order[..., None].expand(-1, -1, 5))
            x = torch.where(use[:, None, None, None], canvas, x)
            b = torch.where(use[:, None, None], parts, b)
        x = self.hsv((x + GRAY).clamp(0, 1))
        flip = torch.rand(n, device=self.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        f = torch.stack([size - b[..., 2], b[..., 1], size - b[..., 0], b[..., 3], b[..., 4]], -1) * (b[..., 2:3] > b[..., :1])
        b = torch.where(flip[:, None, None], f, b)
        real = b[..., 2] > b[..., 0]
        order = real.float().argsort(dim=1, descending=True, stable=True)
        b = b.gather(1, order[..., None].expand(-1, -1, 5))
        return x, b[:, :max(1, int(real.sum(1).max()))]

    def hsv(self, x):
        n = len(x)
        gain = (torch.rand(n, 3, device=self.device) * 2 - 1) * torch.tensor(HSV, device=self.device)
        gain = (gain * torch.randint(0, 2, (n, 3), device=self.device))[..., None, None]
        v, at = x.max(1)
        d = v - x.amin(1)
        r, g, b = x.unbind(1)
        safe = d.clamp(min=1e-6)
        h = torch.where(at == 0, (g - b) / safe, torch.where(at == 1, 2 + (b - r) / safe, 4 + (r - g) / safe)) / 6
        h = (h + gain[:, 0]) % 1
        s = (d / v.clamp(min=1e-6) + gain[:, 1]).clamp(0, 1)
        v = (v + gain[:, 2]).clamp(0, 1)
        k = (torch.tensor([5.0, 3.0, 1.0], device=self.device)[None, :, None, None] + h[:, None] * 6) % 6
        return v[:, None] * (1 - s[:, None] * torch.minimum(k, 4 - k).clamp(0, 1))
