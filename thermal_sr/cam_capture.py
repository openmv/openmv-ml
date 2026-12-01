# Runs on the camera (uploaded by capture.py): sends the raw temperatures of a
# Lepton frame in Celsius, and the sensor's own temperature, over a protocol
# channel, on request.
import csi
import protocol
import struct
import time
from ulab import numpy as np

HIGH_TEMP = False  # Set by capture.py: the low gain mode, for hot objects.

csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.GRAYSCALE)
csi0.framesize(csi.QQVGA)

# Measurement mode: the frames are temperatures, without AGC.
csi0.ioctl(csi.IOCTL_LEPTON_SET_MODE, True, HIGH_TEMP)

w = csi0.ioctl(csi.IOCTL_LEPTON_GET_WIDTH)
h = csi0.ioctl(csi.IOCTL_LEPTON_GET_HEIGHT)
temps = np.zeros((h, w), dtype=np.float)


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
    csi0.ioctl(csi.IOCTL_LEPTON_READ_TEMPS, temps)
    fpa = csi0.ioctl(csi.IOCTL_LEPTON_GET_FPA_TEMP)
    header = struct.pack("<4sHHfI", b"LEPT", w, h, fpa, time.ticks_ms())
    channel.data = memoryview(header + temps.tobytes())
    channel.request = False

    # Only serve the host while it reads the frame.
    while not channel.request:
        time.sleep_ms(1)
