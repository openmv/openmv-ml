# OTB sequences, and crops from them as NanoTrack sees them, for calibration and evaluation.
import glob
import cv2
import numpy as np

from tracker import CONTEXT, EXEMPLAR, INSTANCE, subwindow


def read_gt(path):
    return np.array([[float(v) for v in l.strip().replace('\t', ',').replace(' ', ',').split(',') if v]
                     for l in open(path) if l.strip()])


def sequence(otb, name):
    # The frame paths and true boxes (x, y, w, h) of one sequence, as many of each.
    frames = sorted(glob.glob(f'{otb}/{name}/img/*.jpg'))
    gt = read_gt(f'{otb}/{name}/groundtruth_rect.txt')
    n = min(len(frames), len(gt))
    return frames[:n], gt[:n]


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def crops(otb, seqs, rng, pairs=False):
    # Template and search crops, RGB, NHWC float32 0..255, from about 120 frames of each sequence.
    # The search crops are around the true box with random shifts and scales, as tracking produces
    # them, and there's a template crop from every third of those frames. With pairs, each search
    # crop comes with a random template crop of the same sequence.
    zs, xs = [], []
    for s in seqs:
        frames, gt = sequence(otb, s)
        n = len(frames)
        seq_z, seq_x = [], []
        for i in range(0, n, max(1, n // 120)):
            x, y, w, h = gt[i]
            if w <= 0 or h <= 0:
                continue
            img = read_rgb(frames[i])
            avg = np.mean(img, axis=(0, 1))
            c = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
            s_z = np.sqrt((w + CONTEXT * (w + h)) * (h + CONTEXT * (w + h)))
            if i % 3 == 0:
                seq_z.append(subwindow(img, c, EXEMPLAR, round(s_z), avg))
            s_x = s_z * INSTANCE / EXEMPLAR * np.exp(rng.uniform(-0.2, 0.2))
            shift = rng.uniform(-0.25, 0.25, 2) * s_x
            seq_x.append(subwindow(img, c + shift, INSTANCE, round(s_x), avg))
        if pairs:
            for xc in seq_x:
                zs.append(seq_z[rng.integers(len(seq_z))])
                xs.append(xc)
        else:
            zs += seq_z
            xs += seq_x
    return np.array(zs, np.float32), np.array(xs, np.float32)
