# One-step accuracy of the float32 and int8 models on OTB sequences: every test frame is tracked
# from the true box GAP frames earlier, so errors don't accumulate and one lost target can't decide
# the result. Prints the mean IoU with the true box, also without the calibration sequences.
#
# Usage: evaluate.py <OTB dir> <model dir (build.py's out dir)> [calibration seq...]
import glob, os, sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, os.path.dirname(__file__))
from data import read_rgb, sequence
from tracker import Tracker

otb, model_dir = sys.argv[1:3]
cal = set(sys.argv[3:])
GAP, PER_SEQ = 5, 60


class Model:
    def __init__(self, path):
        self.it = Interpreter(path)
        self.it.allocate_tensors()
        self.inputs = self.it.get_input_details()
        self.outputs = self.it.get_output_details()

    def __call__(self, *args):
        # Inputs are matched to the model's by shape, outputs are returned in order of channels.
        for a in args:
            d = next(d for d in self.inputs if tuple(d['shape'][1:]) == a.shape)
            scale, zero = d['quantization']
            if d['dtype'] != np.float32:
                a = np.clip(np.round(a / scale + zero), -128, 127)
            self.it.set_tensor(d['index'], a[np.newaxis].astype(d['dtype']))
        self.it.invoke()
        outs = []
        for d in self.outputs:
            v = self.it.get_tensor(d['index'])[0].astype(np.float32)
            scale, zero = d['quantization']
            outs.append(v if d['dtype'] == np.float32 else (v - zero) * scale)
        return sorted(outs, key=lambda o: o.shape[-1])


def tracker(kind):
    t = Model(f'{model_dir}/nanotrack_template_{kind}.tflite')
    m = Model(f'{model_dir}/nanotrack_track_{kind}.tflite')

    def track(zf, x):
        cls, loc = m(zf, x)
        return cls, np.exp(loc)

    return Tracker(lambda z: t(z)[0], track)


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / (a[2] * a[3] + b[2] * b[3] - i)


kinds = ('float32', 'int8')
trackers = {k: tracker(k) for k in kinds}
rows = []
for path in sorted(glob.glob(otb + '/*/groundtruth_rect.txt')):
    name = os.path.basename(os.path.dirname(path))
    frames, gt = sequence(otb, name)
    first = read_rgb(frames[0])
    for t in trackers.values():
        t.init(first, list(gt[0]))
    for i in np.unique(np.linspace(GAP, len(frames) - 1, PER_SEQ).astype(int)):
        img, start = read_rgb(frames[i]), gt[i - GAP]
        row = {'seq': name}
        for k, t in trackers.items():
            t.center = start[:2] + (start[2:] - 1) / 2
            t.size = start[2:].copy()
            row[k] = iou(t.track(img)[0], gt[i])
        rows.append(row)

held = np.array([r['seq'] not in cal for r in rows])
print('%d frames of %d sequences, IoU with the true box' % (len(rows), len({r['seq'] for r in rows})))
for k in kinds:
    v = np.array([r[k] for r in rows])
    print('%-8s %.3f (without the calibration sequences: %.3f)' % (k, v.mean(), v[held].mean()))
