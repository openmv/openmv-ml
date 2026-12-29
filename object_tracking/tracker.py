# NanoTrack V3's tracking logic in numpy (from nanotrack/tracker/nano_tracker.py, with the settings
# of configv3.yaml), with the models passed in, so the same code runs the float32 and int8 models.
#
# template(z) -> zf, track(zf, x) -> (cls, loc). z and x are RGB crops, float32 in 0..255,
# (127, 127, 3) and (255, 255, 3). cls is (15, 15, 2), loc is (15, 15, 4) after the exp.
import cv2
import numpy as np

EXEMPLAR = 127
INSTANCE = 255
STRIDE = 16
OUTPUT = 15
CONTEXT = 0.5
WINDOW_INFLUENCE = 0.455
PENALTY_K = 0.138
LR = 0.348


def subwindow(im, pos, model_sz, original_sz, avg):
    # The square of original_sz around pos, padded with avg outside the image, scaled to model_sz.
    sz = original_sz
    c = (original_sz + 1) / 2
    xmin = np.floor(pos[0] - c + 0.5)
    xmax = xmin + sz - 1
    ymin = np.floor(pos[1] - c + 0.5)
    ymax = ymin + sz - 1
    r, cc, k = im.shape
    left = int(max(0., -xmin))
    top = int(max(0., -ymin))
    right = int(max(0., xmax - cc + 1))
    bottom = int(max(0., ymax - r + 1))
    xmin, xmax, ymin, ymax = xmin + left, xmax + left, ymin + top, ymax + top

    if any([top, bottom, left, right]):
        te = np.zeros((r + top + bottom, cc + left + right, k), np.uint8)
        te[top:top + r, left:left + cc, :] = im
        if top:
            te[0:top, left:left + cc, :] = avg
        if bottom:
            te[r + top:, left:left + cc, :] = avg
        if left:
            te[:, 0:left, :] = avg
        if right:
            te[:, cc + left:, :] = avg
        patch = te[int(ymin):int(ymax + 1), int(xmin):int(xmax + 1), :]
    else:
        patch = im[int(ymin):int(ymax + 1), int(xmin):int(xmax + 1), :]

    if not np.array_equal(model_sz, original_sz):
        patch = cv2.resize(patch, (model_sz, model_sz))

    return patch.astype(np.float32)


def points():
    ori = -(OUTPUT // 2) * STRIDE
    x, y = np.meshgrid([ori + STRIDE * d for d in np.arange(OUTPUT)], [ori + STRIDE * d for d in np.arange(OUTPUT)])
    return np.stack([x.astype(np.float32).flatten(), y.astype(np.float32).flatten()], 1)


class Tracker:
    def __init__(self, template, track):
        self.template, self.track_model = template, track
        hanning = np.hanning(OUTPUT)
        self.window = np.outer(hanning, hanning).flatten()
        self.points = points()

    def init(self, img, bbox):
        # img is RGB, bbox is (x, y, w, h).
        self.center = np.array([bbox[0] + (bbox[2] - 1) / 2, bbox[1] + (bbox[3] - 1) / 2])
        self.size = np.array([bbox[2], bbox[3]], dtype=np.float64)
        w_z = self.size[0] + CONTEXT * np.sum(self.size)
        h_z = self.size[1] + CONTEXT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))
        self.avg = np.mean(img, axis=(0, 1))
        self.zf = self.template(subwindow(img, self.center, EXEMPLAR, s_z, self.avg))

    def track(self, img):
        w_z = self.size[0] + CONTEXT * np.sum(self.size)
        h_z = self.size[1] + CONTEXT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = EXEMPLAR / s_z
        s_x = s_z * (INSTANCE / EXEMPLAR)
        x = subwindow(img, self.center, INSTANCE, round(s_x), self.avg)
        cls, loc = self.track_model(self.zf, x)

        # Softmax over the 2 channels, the probability of the object.
        c = cls.reshape(-1, 2)
        e = np.exp(c - c.max(1, keepdims=True))
        score = e[:, 1] / e.sum(1)

        d = loc.reshape(-1, 4).T.astype(np.float64)
        x1 = self.points[:, 0] - d[0]
        y1 = self.points[:, 1] - d[1]
        x2 = self.points[:, 0] + d[2]
        y2 = self.points[:, 1] + d[3]
        box = np.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1])

        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        s_c = change(sz(box[2], box[3]) / sz(self.size[0] * scale_z, self.size[1] * scale_z))
        r_c = change((self.size[0] / self.size[1]) / (box[2] / box[3]))
        penalty = np.exp(-(r_c * s_c - 1) * PENALTY_K)
        pscore = penalty * score
        pscore = pscore * (1 - WINDOW_INFLUENCE) + self.window * WINDOW_INFLUENCE
        best = np.argmax(pscore)

        b = box[:, best] / scale_z
        lr = penalty[best] * score[best] * LR
        cx = b[0] + self.center[0]
        cy = b[1] + self.center[1]
        width = self.size[0] * (1 - lr) + b[2] * lr
        height = self.size[1] * (1 - lr) + b[3] * lr

        cx = max(0, min(cx, img.shape[1]))
        cy = max(0, min(cy, img.shape[0]))
        width = max(10, min(width, img.shape[1]))
        height = max(10, min(height, img.shape[0]))

        self.center = np.array([cx, cy])
        self.size = np.array([width, height])
        return [cx - width / 2, cy - height / 2, width, height], float(score[best])
