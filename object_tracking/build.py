# Builds the two NanoTrack V3 models the camera runs, from export.py's backbones and the released
# head, in float32 and int8:
# - nanotrack_template_<kind>.tflite: the 127x127 template crop -> its 8x8x96 features. Run once,
#   when the object is picked.
# - nanotrack_track_<kind>.tflite: the 255x255 search crop and the template's features -> the 15x15
#   scores (2 channels) and boxes before the exp (4 channels). Run every frame.
# Crops are RGB in 0..255. The int8 models are calibrated on crops from the given OTB sequences.
#
# Usage: build.py <NanoTrack dir> <OTB dir> <export dir> <out dir> seq [seq...]
import os, sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from data import crops
from head import Head
from load import build
from tracker import INSTANCE

root, otb, tf_dir, out = sys.argv[1:5]
seqs = sys.argv[5:]
os.makedirs(out, exist_ok=True)


def convert(make, rep, name):
    for kind in ('float32', 'int8'):
        cv = make()
        if kind == 'int8':
            cv.optimizations = [tf.lite.Optimize.DEFAULT]
            cv.representative_dataset = rep
            cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            cv.inference_input_type = tf.int8
            cv.inference_output_type = tf.int8
        path = f'{out}/nanotrack_{name}_{kind}.tflite'
        open(path, 'wb').write(cv.convert())
        print(path, os.path.getsize(path), flush=True)


# The template model: the backbone alone.
zs, _ = crops(otb, seqs, np.random.default_rng(0))
print('template calibration crops: %d' % len(zs), flush=True)


def rep_template():
    for z in zs:
        yield [z[np.newaxis]]


convert(lambda: tf.lite.TFLiteConverter.from_saved_model(f'{tf_dir}/tf_template'), rep_template, 'template')

# The track model: the backbone on the search crop, and the head.
template = tf.saved_model.load(f'{tf_dir}/tf_template').signatures['serving_default']
search = tf.saved_model.load(f'{tf_dir}/tf_search').signatures['serving_default']
m, _, _ = build(root)
head = Head(m.ban_head)


@tf.function(input_signature=[tf.TensorSpec((1, 8, 8, 96), tf.float32, name='zf'),
                              tf.TensorSpec((1, INSTANCE, INSTANCE, 3), tf.float32, name='x')])
def track(zf, x):
    return head(zf, search(x=x)['output_0'])


zs, xs = crops(otb, seqs, np.random.default_rng(0), pairs=True)
print('track calibration pairs: %d' % len(xs), flush=True)


def rep_track():
    # The template's features from the float backbone, with a search crop of the same sequence.
    for z, x in zip(zs, xs):
        yield [template(z=tf.constant(z[np.newaxis]))['output_0'].numpy(), x[np.newaxis]]


convert(lambda: tf.lite.TFLiteConverter.from_concrete_functions([track.get_concrete_function()], track),
        rep_track, 'track')
