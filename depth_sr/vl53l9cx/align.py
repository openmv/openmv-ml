#!/usr/bin/env python3
"""Checks and adjusts the calibration, live or on captures.

Usage: align.py            (live from the camera)
       align.py calib/*.npz

  V            Cycle the overlay: depth, IR, edges, none
  N / P        Next / previous capture
  Arrows       Shift everything (rotation), check on objects far away
  W A S D      Shift near objects (baseline), check on objects up close
  + / -        Zoom     [ / ]  Rotate     , / .  Distortion
  J / L        Horizontal keystone (one side bigger)
  I / K        Vertical keystone
  9 / 0        Vertical scale
  U            Undo all changes
  H            Show / hide the help
  ENTER        Save to calib.json
  Q            Quit
"""
import argparse
import json
import multiprocessing
import os
import queue
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame

import calibrate as cal
import capture

PATH = os.path.join(cal.HERE, "calib.json")
MODES = ("depth", "IR", "edges", "none")
ALPHA = 0.6
LEGEND = (
    ("Arrows", "shift far objects"),
    ("W A S D", "shift near objects"),
    ("+ -", "zoom"),
    ("[ ]", "rotate"),
    ("J L", "left / right side bigger"),
    ("I K", "top / bottom bigger"),
    ("9 0", "vertical size"),
    (", .", "distortion"),
    ("V", "overlay mode"),
    ("N P", "next / previous capture"),
    ("U", "undo all"),
    ("Enter", "save"),
    ("H", "hide this help"),
    ("Q", "quit"),
)
LEGEND_W = 330
SS = 8
EDGE_RATIO = 0.15   # Larger depth steps between zones are edges.
# Parameter and step of each key, see calibrate.NAMES.
KEYS = {
    "left": (3, -0.001), "right": (3, 0.001), "up": (2, 0.001), "down": (2, -0.001),
    "a": (5, -0.5), "d": (5, 0.5), "w": (6, -0.5), "s": (6, 0.5),
    "+": (0, 1.0), "=": (0, 1.0), "-": (0, -1.0), "[": (4, -0.002), "]": (4, 0.002),
    ",": (1, -0.01), ".": (1, 0.01), "9": (7, -0.002), "0": (7, 0.002),
}
# Rotation, its center offset and scale sign for each keystone key: the center
# of the image is kept in place, so only the perspective changes.
KEYSTONE = {"j": (3, 8, -0.01), "l": (3, 8, 0.01), "i": (2, 9, -0.01), "k": (2, 9, 0.01)}


def upsample_depth(depth):
    """Upsamples depth, with smooth surfaces and contours, and no mixing across edges."""
    kernel = np.ones((3, 3), np.uint8)
    near, far = cv2.erode(depth, kernel), cv2.dilate(depth, kernel)
    size = (cal.W * SS, cal.H * SS)
    t = cv2.resize((depth - near) / np.maximum(far - near, 1e-3), size, interpolation=cv2.INTER_CUBIC)
    smooth = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
    near = cv2.resize(near, size, interpolation=cv2.INTER_LINEAR)
    far = cv2.resize(far, size, interpolation=cv2.INTER_LINEAR)
    return np.where(far - near > EDGE_RATIO * near, np.where(t < 0.5, near, far), smooth)


def warp_index(depth, params, shape):
    """Returns the sample seen at each color pixel, and the mask of pixels with one."""
    ys, xs = np.mgrid[0:cal.H * SS, 0:cal.W * SS]
    rays = cal.zone_rays((xs + 0.5) / SS - 0.5, (ys + 0.5) / SS - 0.5)
    u, v = cal.project(params, rays, np.maximum(depth, 1.0))

    # Draw far to near, so near samples hide the far ones.
    order = np.argsort(-depth, axis=None)
    order = order[depth.reshape(-1)[order] > 0]
    u, v = np.round(u.reshape(-1)[order]).astype(int), np.round(v.reshape(-1)[order]).astype(int)
    h, w = shape
    index = np.zeros((h, w), int)
    mask = np.zeros((h, w), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = u + dx, v + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            index[y[ok], x[ok]] = order[ok]
            mask[y[ok], x[ok]] = True
    return index, mask


def smooth_masked(image, mask, sigma):
    """Smooths an image without mixing in the pixels out of the mask."""
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return cv2.GaussianBlur(image * mask, (0, 0), sigma) / np.maximum(weight, 1e-3)


def stretch(image, mask):
    """Scales an image to 8 bits, over the range of most of its pixels."""
    lo, hi = np.percentile(image[mask], (2, 98)) if mask.any() else (0, 1)
    return (np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def overlay(color, depth, signal, params, mode):
    if mode == "none":
        return color.copy()

    depth = depth.astype(np.float32)
    logr = np.log(np.maximum(signal * (depth / 1000) ** 2, 1e-3)).astype(np.float32)
    logr = cv2.GaussianBlur(logr, (0, 0), 0.6)
    up = upsample_depth(depth)
    index, mask = warp_index(up, params, color.shape[:2])
    logd = np.log(np.maximum(up, 50)).reshape(-1)[index].astype(np.float32)

    if mode in ("IR", "edges"):
        ir = cv2.resize(logr, (cal.W * SS, cal.H * SS), interpolation=cv2.INTER_CUBIC).reshape(-1)[index]
        ir = stretch(smooth_masked(ir, mask, 2.0), mask)
        ir = cv2.createCLAHE(3.0, (4, 4)).apply(ir)

    if mode == "depth":
        shade = cv2.applyColorMap(255 - stretch(logd, mask), cv2.COLORMAP_TURBO)
        shade = cv2.medianBlur(shade, 5)
    elif mode == "IR":
        shade = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    else:
        # Depth edges in green, and IR edges in magenta.
        inner = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        d8 = stretch(smooth_masked(logd, mask, 1.5), mask)
        out = (color * 0.6).astype(np.uint8)
        for image, low, high, shade in ((ir, 60, 150, (255, 80, 255)), (d8, 25, 60, (80, 255, 80))):
            edges = cv2.Canny(cv2.GaussianBlur(image, (0, 0), 2.0), low, high) > 0
            lines = cv2.GaussianBlur((edges & inner).astype(np.float32), (0, 0), 1.0) * 2.2
            lines = np.clip(lines, 0, 1)[..., None]
            out = (out * (1 - lines) + np.array(shade) * lines).astype(np.uint8)
        return out

    blend = cv2.addWeighted(color, 1 - ALPHA, shade, ALPHA, 0)
    return np.where(mask[..., None], blend, color)


def fit(image, width, height):
    """Scales an image to fit a size, keeping its aspect ratio."""
    scale = min(width / image.shape[1], height / image.shape[0])
    w, h = max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))
    x, y = (width - w) // 2, (height - h) // 2
    out = np.zeros((height, width, 3), np.uint8)
    out[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def draw_text(screen, font, text, x, y, color, shadow=True):
    if shadow:
        screen.blit(font.render(text, True, (0, 0, 0)), (x + 1, y + 1))
    surface = font.render(text, True, color)
    screen.blit(surface, (x, y))
    return surface.get_width()


def fit_font(lines, width, height, largest):
    """Returns the largest font that fits the lines in a size."""
    for size in range(largest, 8, -1):
        font = pygame.font.SysFont("Helvetica", size)
        if (max(font.size(line)[0] for line in lines) <= width and font.get_linesize() * len(lines) <= height):
            break
    return font


def draw(screen, image, status, legend):
    """Draws the image, scaled to fit the window, the status lines and the legend."""
    width, height = screen.get_size()
    legend_w = min(LEGEND_W, width // 3) if legend else 0
    view_w = width - legend_w
    screen.fill((20, 20, 20))

    if image is not None:
        view = cv2.cvtColor(fit(image, view_w, height), cv2.COLOR_BGR2RGB)
        screen.blit(pygame.image.frombuffer(view.tobytes(), (view_w, height), "RGB"), (0, 0))

    font = fit_font(status, view_w - 20, height // 6 + 20, 18)
    for i, line in enumerate(status):
        draw_text(screen, font, line, 10, 8 + i * font.get_linesize(), (255, 255, 0))

    if legend:
        screen.fill((35, 35, 35), (view_w, 0, legend_w, height))
        lines = ["%s    %s" % item for item in LEGEND]
        font = fit_font(["Arrows      " + text for _, text in LEGEND] + lines, legend_w - 24, height - 20, 18)
        column = font.size("Arrows   ")[0] + 4
        step = min(font.get_linesize() * 2, (height - 20) // len(LEGEND))
        for i, (key, text) in enumerate(LEGEND):
            draw_text(screen, font, key, view_w + 12, 10 + i * step, (255, 255, 0), False)
            draw_text(screen, font, text, view_w + 12 + column, 10 + i * step, (255, 255, 255), False)

    pygame.display.flip()


def read_key(event):
    names = {pygame.K_LEFT: "left", pygame.K_RIGHT: "right", pygame.K_UP: "up", pygame.K_DOWN: "down",
             pygame.K_RETURN: "enter", pygame.K_KP_ENTER: "enter"}
    return names.get(event.key) or event.unicode.lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", nargs="*")
    ap.add_argument("--port")
    args = ap.parse_args()

    with open(PATH) as f:
        data = json.load(f)
    params = np.array([data.get(n, s) for n, s in zip(cal.NAMES, cal.START)])
    original = params.copy()

    scenes = []
    for path in sorted(args.captures):
        c = np.load(path)
        scenes.append((os.path.basename(path)[:-4], c["color"], c["planes"].mean(axis=0)))

    frames = multiprocessing.Queue(maxsize=2)
    quit_event = multiprocessing.Event()
    worker = None
    if not scenes:
        worker = multiprocessing.Process(target=capture.camera_process, args=(args.port, frames, quit_event),
                                         daemon=True)
        worker.start()

    frame, index, mode, saved = None, 0, 0, ""
    legend = True
    received = time.time()
    pygame.init()
    pygame.display.set_caption("VL53L9CX align")
    screen = pygame.display.set_mode((1280 + LEGEND_W, 800), pygame.RESIZABLE)
    pygame.key.set_repeat(300, 50)
    clock = pygame.time.Clock()
    running = True
    try:
        while running:
            for event in pygame.event.get():
                key = read_key(event) if event.type == pygame.KEYDOWN else ""
                if event.type == pygame.QUIT or key == "q":
                    running = False
                elif key in KEYS:
                    i, step = KEYS[key]
                    params[i] += step
                    saved = "(modified)"
                elif key in KEYSTONE:
                    angle, center, step = KEYSTONE[key]
                    middle = cal.zone_rays(cal.W / 2 - 0.5, cal.H / 2 - 0.5)
                    before = np.array(cal.project(params, middle, np.array(1500.0)))
                    params[angle] += step
                    after = np.array(cal.project(params, middle, np.array(1500.0)))
                    params[center] += (before - after)[center - 8]
                    saved = "(modified)"
                elif key == "v":
                    mode = (mode + 1) % len(MODES)
                elif key in ("n", "p") and scenes:
                    index = (index + (1 if key == "n" else -1)) % len(scenes)
                elif key == "h":
                    legend = not legend
                elif key == "u":
                    params, saved = original.copy(), ""
                elif key == "enter":
                    data.update(zip(cal.NAMES, [float(p) for p in params]))
                    with open(PATH, "w") as f:
                        json.dump(data, f, indent=2)
                    saved = "(saved)"

            name = "live"
            if scenes:
                name, color, planes = scenes[index]
                frame = color, planes
            else:
                try:
                    while True:
                        frame = frames.get_nowait()
                        received = time.time()
                except queue.Empty:
                    pass
                if time.time() - received > capture.STALL_S:
                    name = "NO FRAMES for %.1f s" % (time.time() - received)

            if frame is None:
                draw(screen, None, ["connecting..."], legend)
            else:
                color, planes = frame
                image = overlay(color, planes[..., 0], planes[..., 1], params, MODES[mode])
                draw(screen, image, ["%s   %s   %s" % (name, MODES[mode], saved),
                                     "  ".join("%s %.4g" % p for p in zip(cal.NAMES, params))], legend)
            clock.tick(30)
    finally:
        quit_event.set()
        if worker is not None:
            worker.join(2)
            worker.terminate()
        pygame.quit()


if __name__ == "__main__":
    main()
