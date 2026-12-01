#!/usr/bin/env python3
"""Captures paired color images and VL53L9CX planes.

Keys (or click the buttons):
  SPACE  Capture after a countdown (again to cancel), then S to save or D to discard
  V      Cycle the right view: signal, ambient, depth
  C      Clear all saved captures (press twice)
  Q      Quit

Captures are saved as NNN.npz:
  color   (400, 640, 3) uint8 BGR
  planes  (frames, 42, 54, 4) float32: depth in mm, signal, ambient, SPADs
"""
import argparse
import collections
import glob
import multiprocessing
import os
import queue
import struct
import subprocess
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OPENMV_VID = 0x37C5
HEADER = "<4sHHHHHI"
STALL_S = 0.3       # Longer gaps between frames are reported.
WINDOW = "VL53L9CX capture"
VIEW_W, VIEW_H, BAR_H = 640, 500, 50
BEEP = "/System/Library/Sounds/Glass.aiff"
VIEWS = (("signal", 1), ("ambient", 2), ("depth", 0))


def saved(out):
    """Returns the captures saved in a directory, and no other files."""
    return [p for p in glob.glob(os.path.join(out, "*.npz")) if os.path.basename(p)[:-4].isdigit()]


def find_port():
    from serial.tools import list_ports
    return next((p.device for p in list_ports.comports() if p.vid == OPENMV_VID), None)


def connect(port):
    from openmv import Camera
    port = port or find_port()
    if port is None:
        raise OSError("no camera found")
    # Waiting for an ACK of each packet limits transfers to about 4 FPS.
    cam = Camera(port, timeout=1.0, ack=False)
    cam.connect()
    return cam


def parse(data):
    size = struct.calcsize(HEADER)
    magic, w, h, n, _, _, jpg_size = struct.unpack(HEADER, data[:size])
    raw_size = w * h * n * 4
    if magic != b"VL9C" or len(data) != size + raw_size + jpg_size:
        raise ValueError("bad frame")
    planes = np.frombuffer(data, np.float32, w * h * n, size).reshape(h, w, n).copy()
    color = cv2.imdecode(np.frombuffer(data, np.uint8, jpg_size, size + raw_size), cv2.IMREAD_COLOR)
    return color, planes


def stream(port, frames, quit_event):
    with open(os.path.join(HERE, "cam_capture.py")) as f:
        script = f.read()

    # Stopping a running script soft-reboots the camera, which resets its
    # packet sequence, so reconnect to resync with it.
    cam = connect(port)
    cam.stop()
    time.sleep(1.0)
    cam.disconnect()
    cam = connect(port)
    cam.read_stdout()
    cam.exec(script)

    last, started = time.time(), False
    while not quit_event.is_set():
        if cam.read_status().get("capture"):
            data = cam.channel_read("capture")
            cam.channel_write("capture", b"\x01")
            gap = time.time() - last
            if gap > STALL_S and started:
                color_ms, depth_ms = struct.unpack_from("<HH", data, 10)
                print("stall: %.2f s between frames (color %d ms, depth %d ms on the camera)" %
                      (gap, color_ms, depth_ms), flush=True)
            started = True
            last = time.time()
            frames.put(parse(data))
            # The time the window takes isn't a stall.
            last = max(last, time.time() - 0.05)
        else:
            text = cam.read_stdout()
            if text and "Error" in text:
                raise RuntimeError(text)
            if time.time() - last > 10:
                raise TimeoutError("no frames from the camera")
            time.sleep(0.005)

    cam.stop()
    cam.disconnect()


def camera_process(port, frames, quit_event):
    """Streams frames to the queue, and reconnects on errors."""
    while not quit_event.is_set():
        try:
            stream(port, frames, quit_event)
        except KeyboardInterrupt:
            return
        except BaseException as e:  # The library exits the process on USB errors.
            print("camera:", e or type(e).__name__, "- reconnecting", flush=True)
            time.sleep(2)


def to_8bit(plane):
    valid = plane[plane > 0]
    if valid.size < 16:
        return np.zeros(plane.shape, np.uint8)
    lo, hi = np.percentile(valid, (1, 99))
    return (np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def fit(image):
    """Scales an image to the view, keeping its aspect ratio."""
    scale = min(VIEW_W / image.shape[1], VIEW_H / image.shape[0])
    w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    x, y = (VIEW_W - w) // 2, (VIEW_H - h) // 2
    out = np.zeros((VIEW_H, VIEW_W, 3), np.uint8)
    out[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def text(image, string, x, y, color=(255, 255, 255)):
    cv2.putText(image, string, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def buttons(review):
    items = ((("SAVE (s)", "s"), ("DISCARD (d)", "d")) if review else
             (("CAPTURE (space)", " "), ("VIEW (v)", "v"), ("CLEAR ALL (c)", "c"), ("QUIT (q)", "q")))
    step = VIEW_W * 2 // len(items)
    return [(i * step, (i + 1) * step, label, key) for i, (label, key) in enumerate(items)]


def draw(color, planes, view, status, review, big=""):
    name, index = VIEWS[view]
    gray = to_8bit(planes[:, :, index])
    if name == "depth":
        right = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    else:
        right = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    canvas = np.zeros((VIEW_H + BAR_H, VIEW_W * 2, 3), np.uint8)
    canvas[:VIEW_H] = np.hstack((fit(color), fit(right)))
    text(canvas, status, 8, 22, (0, 255, 255))
    text(canvas, name, VIEW_W + 8, 22, (0, 255, 255))
    if big:
        (w, h), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 6, 14)
        for thickness, shade in ((28, (0, 0, 0)), (14, (0, 255, 255))):
            cv2.putText(canvas, big, (VIEW_W - w // 2, (VIEW_H + h) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 6, shade, thickness)
    for x0, x1, label, _ in buttons(review):
        cv2.rectangle(canvas, (x0 + 4, VIEW_H + 6), (x1 - 4, VIEW_H + BAR_H - 6), (120, 80, 30), -1)
        text(canvas, label, x0 + 24, VIEW_H + 32)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--out", default=os.path.join(HERE, "calib"))
    ap.add_argument("--frames", type=int, default=8, help="frames per capture")
    ap.add_argument("--delay", type=float, default=5, help="countdown before a capture, in seconds")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = max((int(os.path.basename(p)[:-4]) for p in saved(args.out)), default=-1) + 1

    frames = multiprocessing.Queue(maxsize=4)
    quit_event = multiprocessing.Event()
    worker = multiprocessing.Process(target=camera_process, args=(args.port, frames, quit_event), daemon=True)
    worker.start()

    recent = collections.deque(maxlen=1)
    captured = []
    times = collections.deque(maxlen=10)
    pending = None
    start = None  # When the capture starts, its frames are received after it.
    view = 0
    clicked = []
    clear_until = 0  # The second press to clear must be before this time.
    blank = np.zeros((VIEW_H, VIEW_W, 3), np.uint8)
    empty = np.zeros((42, 54, 4), np.float32)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= VIEW_H:
            clicked.extend(key for x0, x1, _, key in buttons(pending is not None) if x0 <= x < x1)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)

    try:
        while True:
            try:
                while True:
                    recent.append(frames.get_nowait())
                    times.append(time.time())
                    if start is not None and time.time() >= start:
                        captured.append(recent[-1])
            except queue.Empty:
                pass

            # Drop a couple of frames, which may have been captured before the start.
            if len(captured) == args.frames + 2:
                stack = captured[2:]
                pending = (stack[-1][0], np.stack([p for _, p in stack]))
                captured, start = [], None
                if os.path.exists(BEEP):
                    subprocess.Popen(["afplay", BEEP])

            big = ""
            if pending is not None:
                color, planes = pending[0], pending[1].mean(axis=0)
                status = "captured %d frames" % len(pending[1])
            elif recent:
                color, planes = recent[-1]
                fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
                status = "%.1f fps  saved: %d" % (fps, index)
                if start is not None:
                    left = start - time.time()
                    big = str(int(np.ceil(left))) if left > 0 else "HOLD"
                elif time.time() < clear_until:
                    status = "press C again to delete all %d captures" % len(saved(args.out))
            else:
                color, planes, status = blank, empty, "connecting..."

            cv2.imshow(WINDOW, draw(color, planes, view, status, pending is not None, big))
            code = cv2.waitKey(30) & 0xFF
            key = clicked.pop(0) if clicked else (chr(code).lower() if code != 0xFF else "")

            if key == "q" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == "v":
                view = (view + 1) % len(VIEWS)
            elif key == " " and pending is None and recent:
                start = time.time() + args.delay if start is None else None
                captured = []
            elif key == "s" and pending is not None:
                path = os.path.join(args.out, "%03d.npz" % index)
                np.savez(path, color=pending[0], planes=pending[1])
                print("saved", path)
                index += 1
                pending = None
            elif key == "c" and pending is None and start is None:
                if time.time() < clear_until:
                    for path in saved(args.out):
                        os.remove(path)
                    print("cleared", args.out)
                    index, clear_until = 0, 0
                elif saved(args.out):
                    clear_until = time.time() + 3
            elif key == "d" and pending is not None:
                pending = None
    finally:
        quit_event.set()
        # Unblock the worker if the queue is full.
        deadline = time.time() + 3
        while worker.is_alive() and time.time() < deadline:
            try:
                frames.get(timeout=0.1)
            except queue.Empty:
                pass
        worker.terminate()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
