# NanoFlowNet and NanoFlowNet-s (Bouwmeester et al. 2022), ported from upstream
# https://github.com/tudelft/nanoflownet (nanoflownet-cnns/models/nanoflownet.py, MIT license).
#
# The same layers and order as upstream. Two differences, neither changing the network:
# - The width factor (upstream's module-level FILTER_FACTOR: 2 = NanoFlowNet, 1 = NanoFlowNet-s)
#   is a parameter.
# - The training model returns upstream's three flow outputs (output 1/4, stage4_out 1/4,
#   stage5_out 1/8) and leaves out the detail-guidance head (stage3_out), which is only trained
#   with motion-boundary labels we don't have. Inference returns the 1/4 flow output only.
#
# Input: two gray frames [B, H, W, 2], (pixel - 128) / 128. Output flow in input pixels.
#
# Architecture options (build(arch=...)), for the dead-path experiments; "mul" is upstream:
# - "mul": upstream. The global context avg = ReLU(conv1x1(mean(stage5))) multiplies the stage-5
#   attention output. In upstream's released weights and ours this path is all zeros (dying ReLU:
#   no BatchNorm, and a zero factor stops the gradient), so stage 5 contributes nothing.
# - "add": the context is added instead, as in STDC-Seg / BiSeNet (feat32_arm + avg_up).
# - "sigmoid": the context goes through a sigmoid (a gate in 0..1) before the multiply.
# - "bn": "add" plus BatchNorm after every convolution before its activation, as STDC-Seg's
#   ConvBNReLU (it folds into the convolutions at export).
import numpy as np
import tensorflow as tf

L = tf.keras.layers
WIDTH = {"nanoflownet": 2, "nanoflownet-s": 1}
ARCHS = ("mul", "add", "sigmoid", "bn")


def _act(x, activation, bn):
    # Activation after an optional BatchNorm (the convolution then has no activation of its own).
    if bn:
        x = L.BatchNormalization()(x)
        if activation:
            x = L.Activation(activation)(x)
    return x


def _sep_apply(x, filters, strides=1, bn=False):
    if not bn:
        return L.SeparableConv2D(filters, (3, 3), strides=strides, padding="SAME", activation="relu", use_bias=True)(x)
    x = L.SeparableConv2D(filters, (3, 3), strides=strides, padding="SAME", use_bias=False)(x)
    return _act(x, "relu", bn)


def _conv1_apply(x, filters, activation="relu", bn=False):
    if not bn:
        return L.Conv2D(filters, (1, 1), strides=1, padding="SAME", activation=activation, use_bias=True)(x)
    x = L.Conv2D(filters, (1, 1), strides=1, padding="SAME", use_bias=False)(x)
    return _act(x, activation, bn)


@tf.keras.utils.register_keras_serializable(package="nanoflownet")
class PoolNPU(L.Layer):
    """AveragePooling2D(3, 2, "same") on even sizes, as ops the N6 NPU runs: zero padding, a VALID
    average pool, and a constant correction for the last row and column (SAME leaves the padding
    out of the average, VALID counts it)."""

    def call(self, t):
        h, w = int(t.shape[1]) // 2, int(t.shape[2]) // 2
        corr = np.ones((1, h, w, 1), np.float32)
        corr[:, -1, :] *= 9 / 6
        corr[:, :, -1] *= 9 / 6
        t = tf.pad(t, [[0, 0], [0, 1], [0, 1], [0, 0]])
        return tf.nn.avg_pool2d(t, 3, 2, "VALID") * tf.constant(corr)


@tf.keras.utils.register_keras_serializable(package="nanoflownet")
class UpsampleNPU(L.Layer):
    """UpSampling2D(2, interpolation="bilinear") (half-pixel centers), as ops the N6 NPU runs: one
    fixed 3x3 depthwise convolution per output phase, interleaved with depth_to_space, and a
    constant correction of the edges (zero padding instead of clamping; the missing tap weighs
    0.25 of the edge value)."""

    def call(self, t):
        h, w, c = int(t.shape[1]), int(t.shape[2]), int(t.shape[3])
        taps = (np.array([0.25, 0.75, 0.0]), np.array([0.0, 0.75, 0.25]))  # even / odd outputs
        corr = np.ones((1, 2 * h, 2 * w, 1), np.float32)
        corr[:, 0] *= 4 / 3
        corr[:, -1] *= 4 / 3
        corr[:, :, 0] *= 4 / 3
        corr[:, :, -1] *= 4 / 3
        phases = [tf.nn.depthwise_conv2d(t, tf.constant(np.repeat(np.outer(ky, kx).astype(np.float32)[:, :, None, None], c, 2)),
                                         [1, 1, 1, 1], "SAME") for ky in taps for kx in taps]
        return tf.nn.depth_to_space(tf.concat(phases, -1), 2) * tf.constant(corr)


NPU_OPS = False  # build(npu_ops=True) sets it while building


def _pool(x):
    return PoolNPU()(x) if NPU_OPS else L.AveragePooling2D((3, 3), padding="SAME", strides=2)(x)


def _upsample(x):
    if NPU_OPS:
        return UpsampleNPU()(x)
    return L.UpSampling2D((2, 2), data_format="channels_last", interpolation="bilinear")(x)


def stdc_module(inputs, filters, bn=False):
    convx_1 = _conv1_apply(inputs, int(filters / 2), bn=bn)
    convx_2 = _sep_apply(convx_1, int(filters / 4), bn=bn)
    convx_3 = _sep_apply(convx_2, int(filters / 8), bn=bn)
    convx_4 = _sep_apply(convx_3, int(filters / 8), bn=bn)
    return L.Concatenate()([convx_1, convx_2, convx_3, convx_4])


def modified_strided_stdc_module(inputs, filters, bn=False):
    convx_1 = _sep_apply(inputs, int(filters / 2), strides=2, bn=bn)
    pooled_convx1 = _pool(inputs)
    pooled_convx1 = _conv1_apply(pooled_convx1, int(filters / 2), bn=bn)
    convx_2 = _sep_apply(convx_1, int(filters / 4), bn=bn)
    convx_3 = _sep_apply(convx_2, int(filters / 4), bn=bn)
    return L.Concatenate()([pooled_convx1, convx_2, convx_3])


def stage(inputs, filters, bn=False):
    return stdc_module(modified_strided_stdc_module(inputs, filters, bn), filters, bn)


def attention_refinement_module(inputs, filters, bn=False):
    conv = _sep_apply(inputs, filters, bn=bn)
    pooled = L.GlobalAveragePooling2D()(conv)
    pooled = L.Reshape((1, 1, filters))(pooled)
    attention = _conv1_apply(pooled, filters, "sigmoid", bn=bn)
    return L.Multiply()([conv, attention])


def feature_fusion_module(context_inputs, spatial_inputs, filters, bn=False):
    features = _conv1_apply(L.Concatenate()([context_inputs, spatial_inputs]), filters, bn=bn)
    attention = L.GlobalAveragePooling2D()(features)
    attention = L.Reshape((1, 1, filters))(attention)
    attention = _conv1_apply(attention, filters // 4, bn=bn)
    attention = _conv1_apply(attention, filters, "sigmoid", bn=bn)
    return L.Add()([L.Multiply()([features, attention]), features])


def flow_head(inputs, filters, output_filters, output_name, bn=False):
    out = _sep_apply(inputs, filters, bn=bn)
    return L.Conv2D(output_filters, (1, 1), strides=1, padding="SAME", use_bias=True, name=output_name)(out)


def build(variant, training=False, height=None, width=None, batch_size=None, arch="mul", expand_context=False,
          npu_ops=False):
    """variant: 'nanoflownet' or 'nanoflownet-s'. training: outputs [output, stage4_out,
    stage5_out] (upstream loss weights 1, 0.5, 0.25), else [output]. height/width/batch_size fix
    the input shape (export), None leaves them open like upstream. arch: one of ARCHS (above);
    "mul" builds exactly upstream's network. expand_context (fixed height and width only): the
    global context vector [1, 1, C] is resized (nearest) to the stage-5 map before it is added,
    instead of broadcast: the same values, but the N6 NPU computes a broadcast ADD wrongly. It
    adds a layer without weights, so trained weights load unchanged. npu_ops (fixed height and
    width only): the average pools and bilinear upsampling as equivalent ops the N6 NPU runs
    (PoolNPU, UpsampleNPU; it runs the originals in software, with results that differ from
    TFLite's), also without trained weights."""
    global NPU_OPS
    NPU_OPS = npu_ops
    try:
        return _build(variant, training, height, width, batch_size, arch, expand_context)
    finally:
        NPU_OPS = False


def _build(variant, training, height, width, batch_size, arch, expand_context):
    if arch not in ARCHS:
        raise ValueError(f"arch {arch} not in {ARCHS}")
    bn = arch == "bn"
    f = WIDTH[variant]
    inputs = tf.keras.Input((height, width, 2), batch_size=batch_size, name="input_1")
    conv2 = _sep_apply(inputs, int(8 * f), strides=2, bn=bn)

    stage3 = stage(conv2, 32 * f, bn)
    stage4 = stage(stage3, 64 * f, bn)
    stage5 = stage(stage4, 128 * f, bn)

    avg = L.GlobalAveragePooling2D()(stage5)
    avg = L.Reshape((1, 1, 128 * f))(avg)
    avg = _conv1_apply(avg, int(16 * f), "sigmoid" if arch == "sigmoid" else "relu", bn=bn)

    stage5_arm = attention_refinement_module(stage5, 16 * f, bn)
    if arch in ("add", "bn"):
        if expand_context:
            avg = L.UpSampling2D((height // 16, width // 16), interpolation="nearest", name="context_broadcast")(avg)
        stage5_arm_sum = L.Add()([stage5_arm, avg])
    else:
        stage5_arm_sum = L.Multiply()([stage5_arm, avg])
    stage5_arm_up = _upsample(stage5_arm_sum)
    stage5_arm_up = _sep_apply(stage5_arm_up, int(16 * f), bn=bn)
    stage5_out = flow_head(stage5_arm_up, 8 * f, 2, "stage5_out", bn)

    stage4_arm = attention_refinement_module(stage4, 16 * f, bn)
    stage4_arm_sum = L.Add()([stage4_arm, stage5_arm_up])
    stage4_arm_up = _upsample(stage4_arm_sum)
    stage4_arm_up = _sep_apply(stage4_arm_up, int(16 * f), bn=bn)
    stage4_out = flow_head(stage4_arm_up, 8 * f, 2, "stage4_out", bn)

    ffm = feature_fusion_module(stage4_arm_up, stage3, 32 * f, bn)
    output = flow_head(ffm, 32 * f, 2, "output", bn)
    return tf.keras.Model(inputs, [output, stage4_out, stage5_out] if training else [output], name=variant)
