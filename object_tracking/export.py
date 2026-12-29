# Exports the released NanoTrack V3 backbone to TensorFlow saved models for build.py, once for the
# 127x127 template crop (tf_template) and once for the 255x255 search crop (tf_search). The
# released weights take BGR in 0..255; the exported models take RGB in 0..255, with the input
# channels of the first convolution swapped.
#
# The ONNX export uses opset 14, which keeps hard-swish as one op. Opset 13 splits it, and the
# TFLite converter then gives the 0..1 gate the scale of the product, as few as 3 levels.
#
# Usage: export.py <NanoTrack dir> <out dir>
import os, sys
import numpy as np
import onnx
import onnx2tf
import torch
from onnx import numpy_helper
from onnx2tf import onnx2tf as core
from onnx2tf.utils import common_functions as cf

sys.path.insert(0, os.path.dirname(__file__))
from load import build


def to_rgb(src, dst):
    m = onnx.load(src)
    g = m.graph
    conv = next(n for n in g.node if n.op_type == 'Conv')
    assert conv.input[0] == g.input[0].name, 'the first conv does not take the input'
    w = next(i for i in g.initializer if i.name == conv.input[1])
    a = numpy_helper.to_array(w)
    assert a.shape[1] == 3
    w.CopyFrom(numpy_helper.from_array(a[:, ::-1].copy(), w.name))
    onnx.save(m, dst)


def local_test_data():
    # onnx2tf downloads a pickled .npy of sample images for 3 channel inputs; use local data.
    return np.random.default_rng(0).random((20, 480, 640, 3), dtype=np.float32)


core.download_test_image_data = local_test_data
cf.download_test_image_data = local_test_data

root, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
m, _, _ = build(root)

for name, size, inp in (('template', 127, 'z'), ('search', 255, 'x')):
    bgr = f'{out}/{name}_bgr.onnx'
    with torch.no_grad():
        torch.onnx.export(m.backbone, torch.zeros(1, 3, size, size), bgr, input_names=[inp],
                          output_names=[inp + 'f'], opset_version=14, dynamo=False)
    to_rgb(bgr, f'{out}/{name}.onnx')
    onnx2tf.convert(input_onnx_file_path=f'{out}/{name}.onnx', output_folder_path=f'{out}/tf_{name}',
                    output_signaturedefs=True, not_use_onnxsim=True)
    print(f'{out}/tf_{name}', flush=True)
