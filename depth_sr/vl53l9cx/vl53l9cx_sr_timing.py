# This work is licensed under the MIT license.
# Copyright (c) 2013-2026 OpenMV LLC. All rights reserved.
# https://github.com/openmv/openmv/blob/master/LICENSE
#
# This example shows off using the VL53L9CX time-of-flight sensor from ST
# with a depth super-resolution model, which upscales the 54x42 depth map
# 4x to 216x168.
#
# The model runs at 54x42 and predicts, for each of the 4x4 output pixels of
# a zone, blend weights over the 3x3 neighboring zones (convex upsampling).
# The output is a weighted average of the measured depths, computed in float.

import csi
import image
import math
import ml
import time
# https://micropython-ulab.readthedocs.io/en/latest/index.html
from ulab import numpy as np

MIN_MM = 200  # Distance mapped to the start of the palette.
MAX_MM = 4000  # Distance mapped to the end of the palette.

# The model's sizes, and its input and output scales.
ZW, ZH, SCALE = 54, 42, 4
OW, OH = ZW * SCALE, ZH * SCALE
LOG_MIN, LOG_MAX = 100, 10000
SLOPE = 8
LOGIT_SCALE, LOGIT_OFFSET = 2, 3

# Initialize the sensor.
csi0 = csi.CSI(cid=csi.VL53L9CX)
csi0.reset()
csi0.framesize((ZW, ZH))
# The sensor is rotated 180 degrees on the module.
csi0.hmirror(True)
csi0.vflip(True)
# Read only the distance, which also raises the frame rate.
csi0.ioctl(csi.IOCTL_TOF_SET_MODE, csi.TOF_MODE_PRECISION)
csi0.ioctl(csi.IOCTL_TOF_SET_PLANES, csi.TOF_PLANE_DEPTH)

model = ml.Model("/rom/vl53l9cx_sr.tflite")
print(model)

# The int8 weights are used as they are, so their scale and offset are the output's.
WEIGHT_SCALE = model.output_scale[0] * LOGIT_SCALE
WEIGHT_OFFSET = model.output_zero_point[0] + LOGIT_OFFSET / model.output_scale[0]


def update_features(features, depth):
    # Log depth, and its steps from the left and upper zones.
    logd = np.log(np.clip(depth, LOG_MIN, LOG_MAX) / LOG_MIN) / math.log(LOG_MAX / LOG_MIN)
    features[0, :, :, 0] = logd
    features[0, :, 1:, 1] = np.clip((logd[:, 1:] - logd[:, :-1]) * SLOPE, -0.99, 0.99)
    features[0, 1:, :, 2] = np.clip((logd[1:, :] - logd[:-1, :]) * SLOPE, -0.99, 0.99)


def raw_outputs(model, inputs, outputs):
    # Returns the int8 outputs, they're converted to float without a callback.
    return outputs


planes = np.zeros((ZH, ZW, 1), dtype=np.float)
features = np.zeros((1, ZH, ZW, 3), dtype=np.float)

steps = {}
order = []
last = [0]
frames = longest = 0


def mark(name):
    now = time.ticks_us()
    if name not in steps:
        steps[name] = 0
        order.append(name)
    steps[name] += time.ticks_diff(now, last[0])
    last[0] = now


clock = time.clock()

canvas = image.Image(OW * 2, OH * 2, image.RGB565)

while True:
    clock.tick()
    last[0] = begin = time.ticks_us()

    csi0.ioctl(csi.IOCTL_TOF_READ_PLANES, planes)
    mark("read planes")

    # Zones without a valid return are 0, and shown as far.
    depth = planes[:, :, 0]
    depth = np.where(depth > 0, depth, LOG_MAX)
    update_features(features, depth)
    mark("depth features")
    weights = model.predict([features], callback=raw_outputs)[0]
    mark("predict")

    # Map the range to 1-255 of the palette, near is low. The values are scaled before
    # upsampling, as there are fewer.
    scaled = np.clip((depth - MIN_MM) * (254 / (MAX_MM - MIN_MM)) + 1, 1, 255)

    # Each output pixel is a weighted average of the 3x3 neighboring zones.
    out = ml.convex_upsample(scaled, weights[0], SCALE, scale=WEIGHT_SCALE, offset=WEIGHT_OFFSET)
    mark("convex_upsample")
    depth_img = image.Image(out)
    mark("depth image")

    canvas.draw_image(depth_img, 0, 0, x_scale=2, y_scale=2,
                      color_palette=image.PALETTE_DEPTH, hint=image.BILINEAR | image.APPLY_COLOR_PALETTE_FIRST)
    mark("draw depth")

    # Push the canvas to the jpeg buffer for the IDE to pull and display.
    canvas.flush()
    mark("flush")
    longest = max(longest, time.ticks_diff(last[0], begin) // 1000)

    frames += 1
    if frames % 20 == 0:
        print("%.1f fps, %.1f ms per frame, longest %d ms" % (clock.fps(), sum(steps.values()) / 20000, longest))
        longest = 0
        for name in order:
            print("  %-18s %6.1f ms" % (name, steps[name] / 20000))
            steps[name] = 0
