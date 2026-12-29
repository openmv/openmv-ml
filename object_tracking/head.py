# NanoTrack V3's head in TensorFlow, NHWC, with the weights of the PyTorch head (ban_v3.py) and its
# batch norms folded into the convolutions. Outputs are 15x15: the scores, and the boxes before the
# exp, which the tracker applies.
#
# It's written so that ST Edge AI compiles it for the N6's NPU, and Vela for the Ethos-U55 and U85.
# The head has two correlations of the template with the search area, both with weights that come
# from the template at run time:
# - pixel-wise: a BATCH_MATMUL of two 3D tensors. As 4D by 3D, ST Edge AI fails to compile it.
# - depthwise: a 4x4 depthwise convolution with the middle of the template as the kernel, written
#   as the sum of 16 shifted windows of the search area, each times one channel vector of the
#   kernel. The windows and vectors are taken with fixed one-hot depthwise convolutions, not
#   slices, which ST Edge AI runs on the CPU (about 100 ms more per frame on the N6).
# On the N6, only the two correlation multiplies run on the CPU: the NPU needs weights fixed at
# compile time.
import numpy as np
import tensorflow as tf


def fold(conv_w, conv_b, bn):
    # Conv weights (out, in, kh, kw) and bias, with a BatchNorm folded in. Returns HWIO weights, bias.
    w, rm, rv, eps = bn['weight'], bn['running_mean'], bn['running_var'], bn['eps']
    s = w / np.sqrt(rv + eps)
    b = conv_b if conv_b is not None else np.zeros_like(rm)
    return (conv_w * s[:, None, None, None]).transpose(2, 3, 1, 0), (b - rm) * s + bn['bias']


class Head:
    def __init__(self, torch_head):
        sd = {k: v.detach().numpy() for k, v in torch_head.state_dict().items()}
        eps = 1e-5

        def bn(p):
            return {'weight': sd[p + '.weight'], 'bias': sd[p + '.bias'], 'running_mean': sd[p + '.running_mean'],
                    'running_var': sd[p + '.running_var'], 'eps': eps}

        def conv_bn(p, bn_p):
            return fold(sd[p + '.weight'], sd.get(p + '.bias'), bn(bn_p))

        def conv(p):
            return sd[p + '.weight'].transpose(2, 3, 1, 0), sd[p + '.bias']

        self.pw, self.dw = {}, {}
        for name in ('cls', 'reg'):
            p = 'corr_pw_' + name
            self.pw[name] = {
                'k': conv_bn(p + '.conv_kernel.0', p + '.conv_kernel.1'),
                's': conv_bn(p + '.conv_search.0', p + '.conv_search.1'),
                'fc1': conv(p + '.CA_layer.fc1'),
                'fc2': conv(p + '.CA_layer.fc2'),
                # The 2x2 depthwise conv (no bias) with its batch norm, as (kh, kw, c, 1) and a bias.
                'dw': fold(sd[p + '.conv.0.weight'], None, bn(p + '.conv.1')),
                'pw': conv_bn(p + '.conv.3', p + '.conv.4'),
            }
            p = 'corr_dw_' + name
            self.dw[name] = {
                'k': conv_bn(p + '.conv_kernel.0', p + '.conv_kernel.1'),
                's': conv_bn(p + '.conv_search.0', p + '.conv_search.1'),
            }

        self.tower = {}
        for name in ('cls', 'bbox'):
            p = name + '_tower.'
            blocks = []
            for i in range(6):
                dw = fold(sd[p + '%d.weight' % (5 * i)], None, bn(p + '%d' % (5 * i + 1)))
                pw = fold(sd[p + '%d.weight' % (5 * i + 3)], None, bn(p + '%d' % (5 * i + 4)))
                blocks.append((dw, pw))
            self.tower[name] = blocks

        self.down = {'cls': conv('down_cls.0'), 'reg': conv('down_reg.0')}
        self.cls_logits = conv('cls_logits.0')
        self.bbox_pred = conv('bbox_pred.0')

        # Each tower's last 1x1 conv has no activation after it, so it folds exactly into the score
        # or box conv after it. ST Edge AI computes two such 1x1 convs in a row wrongly on the N6
        # (the scores come out nearly constant), and one conv is less work anyway.
        def fold_pred(tower, pred):
            dw, (w, b) = tower[-1]
            wp, bp = pred
            return tower[:-1] + [(dw, None)], (np.einsum('abio,abop->abip', w, wp).astype(np.float32),
                                                (b @ wp[0, 0] + bp).astype(np.float32))

        self.tower['cls'], self.cls_logits = fold_pred(self.tower['cls'], self.cls_logits)
        self.tower['bbox'], self.bbox_pred = fold_pred(self.tower['bbox'], self.bbox_pred)

    @staticmethod
    def conv(x, wb):
        return tf.nn.conv2d(x, wb[0], 1, 'VALID') + wb[1]

    @staticmethod
    def dwconv(x, wb, padding):
        # fold() gives (kh, kw, in, out) for a depthwise (out, 1, kh, kw) weight: (kh, kw, 1, c) here.
        w = tf.transpose(wb[0], (0, 1, 3, 2))
        return tf.nn.depthwise_conv2d(x, w, (1, 1, 1, 1), padding) + wb[1]

    def pixelwise(self, zf, xf, name):
        p = self.pw[name]
        z = tf.reshape(self.conv(zf, p['k']), (1, 64, 96))
        # The search cells as a 256x1 image before their convolution: a reshape after it would be
        # merged into the multiply, making it 4D x 3D.
        x = tf.squeeze(self.conv(tf.reshape(xf, (1, 256, 1, 96)), p['s']), 2)
        c = tf.reshape(tf.matmul(x, z, transpose_b=True), (1, 16, 16, 64))
        a = tf.reduce_mean(c, axis=(1, 2), keepdims=True)
        c = c * tf.sigmoid(self.conv(tf.nn.relu(self.conv(a, p['fc1'])), p['fc2']))
        c = tf.nn.relu6(self.dwconv(c, p['dw'], 'VALID'))   # 16x16 -> 15x15
        return self.conv(c, p['pw'])

    def depthwise(self, zf, xf, name):
        # The middle 4x4 of the template (5x5 one-hot kernel, the center), each of its 16 channel
        # vectors (4x4 kernel, VALID on the 4x4), and each of the 16 shifted 15x15 windows of the
        # search area (4x4 kernel, VALID).
        p = self.dw[name]
        c = 96

        def one_hot(n, i, j):
            w = np.zeros((n, n, c, 1), np.float32)
            w[i, j] = 1
            return w

        def pick(x, n, i, j):
            return tf.nn.depthwise_conv2d(x, one_hot(n, i, j), (1, 1, 1, 1), 'VALID')

        k = self.conv(pick(zf, 5, 2, 2), p['k'])                             # 1x4x4x96
        x = tf.pad(self.conv(xf, p['s']), ((0, 0), (1, 1), (1, 1), (0, 0)))  # 1x18x18x96
        out = None
        for i in range(4):
            for j in range(4):
                t = pick(x, 4, i, j) * pick(k, 4, i, j)                       # 15x15x96 times 1x1x96
                out = t if out is None else out + t
        return out

    def run_tower(self, x, name):
        for dw, pw in self.tower[name]:
            x = tf.nn.relu6(self.dwconv(x, dw, 'SAME'))
            if pw is not None:  # the last one is folded into the score or box conv
                x = self.conv(x, pw)
        return x

    def __call__(self, zf, xf):
        out = []
        for name, tower, pred in (('cls', 'cls', self.cls_logits), ('reg', 'bbox', self.bbox_pred)):
            x = tf.concat([self.pixelwise(zf, xf, name), self.depthwise(zf, xf, name)], axis=3)
            out.append(self.conv(self.run_tower(self.conv(x, self.down[name]), tower), pred))
        return tuple(out)
