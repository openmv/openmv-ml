# Runs on the camera (uploaded by capture.py): sends the color image and the
# VL53L9CX planes of a frame over a protocol channel, on request.
import csi
import protocol
import struct
import time
from ulab import numpy as np

JPEG_QUALITY = 85

# Setup the color camera sensor.
csi0 = csi.CSI()
csi0.reset(hard=True)
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.VGA)

csi1 = csi.CSI(cid=csi.VL53L9CX)
csi1.reset(hard=False)  # no hardware reset - just configure the VL53L9CX
csi1.framesize((54, 42))
# The sensor is rotated 180 degrees from the color sensor on the module.
csi1.hmirror(True)
csi1.vflip(True)
csi1.ioctl(csi.IOCTL_TOF_SET_MODE, csi.TOF_MODE_PRECISION)

# Depth (mm), signal, ambient and SPADs.
csi1.ioctl(csi.IOCTL_TOF_SET_PLANES, csi.TOF_PLANE_DEPTH | csi.TOF_PLANE_SIGNAL |
           csi.TOF_PLANE_AMBIENT | csi.TOF_PLANE_SPADS)
planes = np.zeros((csi1.height(), csi1.width(), 4), dtype=np.float)


class CaptureChannel:
    def __init__(self):
        self.data = memoryview(b"")
        self.request = True

    def poll(self):
        return not self.request

    def size(self):
        return 0 if self.request else len(self.data)

    def read(self, offset, size):
        return self.data[offset:offset + size]

    # Any write requests a new frame.
    def write(self, offset, data):
        self.request = True
        return len(data)


channel = CaptureChannel()
protocol.register(name="capture", backend=channel)

while True:
    start = time.ticks_ms()
    img = csi0.snapshot()
    color_ms = time.ticks_diff(time.ticks_ms(), start)
    csi1.ioctl(csi.IOCTL_TOF_READ_PLANES, planes)
    depth_ms = time.ticks_diff(time.ticks_ms(), start) - color_ms

    raw = planes.tobytes()
    jpg = bytes(img.to_jpeg(quality=JPEG_QUALITY, copy=True).bytearray())
    channel.data = memoryview(struct.pack("<4sHHHHHI", b"VL9C", planes.shape[1], planes.shape[0],
                                          planes.shape[2], color_ms, depth_ms, len(jpg)) + raw + jpg)
    channel.request = False

    # Only serve the host while it reads the frame.
    while not channel.request:
        time.sleep_ms(1)
