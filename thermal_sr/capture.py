#!/usr/bin/env python3
"""Records raw Lepton temperature frames.

Keys (or click the buttons):
  R  Start recording, or stop and save it
  X  Cancel the recording, without saving it
  Q  Quit

After a recording stops, type a short description of it and press ENTER. It's
added to recordings/notes.txt, one line per file. ESC discards the recording
instead (deletes its files).

Long recordings are saved in parts of up to PART_FRAMES frames. Each part is
saved as NNN.npz:
  temps     (frames, 120, 160) float32, in Celsius
  fpa       (frames,) float32, the sensor's own temperature in Celsius
  ticks_ms  (frames,) uint32, the camera's time of each frame
  high_temp  True if recorded in the low gain (high temperature) mode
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
HEADER = "<4sHHfI"
PART_FRAMES = 1000  # About 2 minutes at 9 FPS.
WINDOW = "Lepton capture"
VIEW_W, VIEW_H, BAR_H = 640, 480, 50
BEEP = "/System/Library/Sounds/Glass.aiff"


def saved(out):
    """Returns the recordings saved in a directory, and no other files."""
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
    magic, w, h, fpa, ticks = struct.unpack(HEADER, data[:size])
    if magic != b"LEPT" or len(data) != size + w * h * 4:
        raise ValueError("bad frame")
    return np.frombuffer(data, np.float32, w * h, size).reshape(h, w).copy(), fpa, ticks


def stream(port, high_temp, frames, quit_event):
    with open(os.path.join(HERE, "cam_capture.py")) as f:
        script = f.read().replace("HIGH_TEMP = False", "HIGH_TEMP = %s" % high_temp, 1)

    # Stopping a running script soft-reboots the camera, which resets its
    # packet sequence, so reconnect to resync with it.
    cam = connect(port)
    cam.stop()
    time.sleep(1.0)
    cam.disconnect()
    cam = connect(port)
    cam.read_stdout()
    cam.exec(script)

    last = time.time()
    while not quit_event.is_set():
        if cam.read_status().get("capture"):
            data = cam.channel_read("capture")
            cam.channel_write("capture", b"\x01")
            last = time.time()
            frames.put(parse(data))
        else:
            text = cam.read_stdout()
            if text:
                print(text, end="", flush=True)
                if "Error" in text:
                    raise RuntimeError(text)
            # The Lepton boots and pauses for flat-field corrections.
            if time.time() - last > 15:
                raise TimeoutError("no frames from the camera")
            time.sleep(0.005)

    cam.stop()
    cam.disconnect()


def camera_process(port, high_temp, frames, quit_event):
    """Streams frames to the queue, and reconnects on errors."""
    while not quit_event.is_set():
        try:
            stream(port, high_temp, frames, quit_event)
        except KeyboardInterrupt:
            return
        except BaseException as e:  # The library exits the process on USB errors.
            print("camera:", e or type(e).__name__, "- reconnecting", flush=True)
            time.sleep(2)


def render(temps):
    """Colors a frame over its 1st to 99th percentile, hot is white."""
    lo, hi = np.percentile(temps, (1, 99))
    gray = (np.clip((temps - lo) / max(hi - lo, 0.1), 0, 1) * 255).astype(np.uint8)
    image = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return cv2.resize(image, (VIEW_W, VIEW_H), interpolation=cv2.INTER_NEAREST), lo, hi


def text(image, string, x, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(image, string, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(image, string, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def buttons(recording, naming=False):
    if naming:
        items = (("KEEP (enter)", "\r"), ("DISCARD (esc)", "\x1b"))
    elif recording:
        items = (("STOP + SAVE (r)", "r"), ("CANCEL (x)", "x"))
    else:
        items = (("RECORD (r)", "r"), ("QUIT (q)", "q"))
    step = VIEW_W // len(items)
    return [(i * step, (i + 1) * step, label, key) for i, (label, key) in enumerate(items)]


def draw(frame, status, recording, naming=None, note=""):
    canvas = np.zeros((VIEW_H + BAR_H, VIEW_W, 3), np.uint8)
    if frame is not None:
        temps, fpa, _ = frame
        view, lo, hi = render(temps)
        canvas[:VIEW_H] = view
        h, w = temps.shape
        cx, cy = VIEW_W // 2, VIEW_H // 2
        cv2.drawMarker(canvas, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        text(canvas, "center %.1f C  range %.1f..%.1f C  sensor %.1f C" %
             (temps[h // 2, w // 2], lo, hi, fpa), 8, VIEW_H - 12)
    text(canvas, status, 8, 24, (0, 0, 255) if recording else (0, 255, 255))
    if naming:
        cv2.rectangle(canvas, (0, VIEW_H // 2 - 40), (VIEW_W, VIEW_H // 2 + 30), (40, 40, 40), -1)
        text(canvas, "Describe %s, ENTER keeps, ESC discards:" % ", ".join("%03d" % i for i in naming), 12,
             VIEW_H // 2 - 14)
        text(canvas, note + "_", 12, VIEW_H // 2 + 16, (0, 255, 255))
    for x0, x1, label, _ in buttons(recording, bool(naming)):
        cv2.rectangle(canvas, (x0 + 4, VIEW_H + 6), (x1 - 4, VIEW_H + BAR_H - 6), (120, 80, 30), -1)
        text(canvas, label, x0 + 16, VIEW_H + 32)
    return canvas


def write_notes(out, indexes, note):
    with open(os.path.join(out, "notes.txt"), "a") as f:
        for i in indexes:
            f.write("%03d %s\n" % (i, note))
    print("noted %s: %s" % (", ".join("%03d" % i for i in indexes), note), flush=True)


def save(out, index, part, high_temp):
    path = os.path.join(out, "%03d.npz" % index)
    np.savez(path, temps=np.stack([t for t, _, _ in part]).astype(np.float32),
             fpa=np.array([f for _, f, _ in part], np.float32),
             ticks_ms=np.array([k for _, _, k in part], np.uint32), high_temp=high_temp)
    print("saved %s, %d frames" % (path, len(part)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--out", default=os.path.join(HERE, "recordings"))
    ap.add_argument("--high-temp", action="store_true", help="low gain mode, for objects up to ~450 C")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = max((int(os.path.basename(p)[:-4]) for p in saved(args.out)), default=-1) + 1

    frames = multiprocessing.Queue(maxsize=16)
    quit_event = multiprocessing.Event()
    worker = multiprocessing.Process(target=camera_process, args=(args.port, args.high_temp, frames, quit_event),
                                     daemon=True)
    worker.start()

    latest = None
    times = collections.deque(maxlen=10)
    part = None  # The frames of the part being recorded, None when not recording.
    files = []  # The files of the recording.
    naming = []  # The files of the last recording, while its note is typed.
    note = ""
    started = 0.0
    clicked = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= VIEW_H:
            clicked.extend(key for x0, x1, _, key in buttons(part is not None, bool(naming)) if x0 <= x < x1)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)

    try:
        while True:
            try:
                while True:
                    latest = frames.get_nowait()
                    times.append(time.time())
                    if part is not None:
                        part.append(latest)
                        if len(part) == PART_FRAMES:
                            save(args.out, index, part, args.high_temp)
                            files.append(index)
                            index, part = index + 1, []
            except queue.Empty:
                pass

            fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6) if len(times) > 1 else 0.0
            if latest is None:
                status = "connecting..."
            elif part is not None:
                status = "REC %d:%02d  %d frames  next file %03d  %.1f fps" % (
                    (time.time() - started) // 60, (time.time() - started) % 60, len(part), index, fps)
            else:
                status = "%.1f fps  saved: %d%s" % (fps, index, "  (high temp)" if args.high_temp else "")

            cv2.imshow(WINDOW, draw(latest, status, part is not None, naming, note))
            code = cv2.waitKey(30) & 0xFF
            key = clicked.pop(0) if clicked else (chr(code) if code != 0xFF else "")

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif naming:
                if key in ("\r", "\n"):
                    if note.strip():
                        write_notes(args.out, naming, note.strip())
                    naming = []
                elif key == "\x1b":
                    for i in naming:
                        os.remove(os.path.join(args.out, "%03d.npz" % i))
                    print("discarded", ", ".join("%03d" % i for i in naming), flush=True)
                    # Reuse the numbers if they were the last ones.
                    if naming[-1] == index - 1:
                        index = naming[0]
                    naming = []
                elif key in ("\x08", "\x7f"):
                    note = note[:-1]
                elif key and " " <= key <= "~":
                    note += key
                continue
            key = key.lower()
            if key == "q" and part is None:
                break
            elif key == "r" and latest is not None:
                if part is None:
                    part, files, started = [], [], time.time()
                else:
                    if part:
                        save(args.out, index, part, args.high_temp)
                        files.append(index)
                        index += 1
                    part, naming = None, files
                    if os.path.exists(BEEP):
                        subprocess.Popen(["afplay", BEEP])
            elif key == "x" and part is not None:
                print("canceled, %d frames discarded" % len(part), flush=True)
                part = None
                if files:
                    naming = files  # Its earlier parts are saved.
    finally:
        if part:
            save(args.out, index, part, args.high_temp)
            files.append(index)
            naming = files
        if naming and note.strip():
            write_notes(args.out, naming, note.strip() + " (unconfirmed)")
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
