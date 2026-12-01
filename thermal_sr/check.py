#!/usr/bin/env python3
"""Summarizes Lepton recordings, to check them before training.

Usage: check.py [recordings/*.npz]

Per recording: frames, duration, frame rate, temperature range, saturated
pixels, repeated frames, motion (mean change between frames) and flat-field
corrections (FFC). An FFC is assumed to freeze the frames for at least
FFC_FROZEN frames (unverified, check against a recording with a shutter click).
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SATURATED = (139.0, 599.0)  # Upper limits of the normal and high temperature modes, in Celsius.
FFC_FROZEN = 4              # Frames in a row that an FFC freezes, at least.


def repeated(temps):
    """Returns, for each frame after the first, whether it repeats the previous one."""
    return np.abs(np.diff(temps, axis=0)).max(axis=(1, 2)) == 0


def motion(temps):
    """The median mean absolute change between frames, without the repeated ones, in Celsius."""
    change = np.abs(np.diff(temps, axis=0)).mean(axis=(1, 2)) if len(temps) > 1 else np.zeros(1)
    return float(np.median(change[change > 0])) if (change > 0).any() else 0.0


def ffc_events(temps):
    """Returns the indexes of the frames after each long run of repeated frames."""
    events, run = [], 0
    for i, same in enumerate(repeated(temps)):
        if same:
            run += 1
        else:
            if run >= FFC_FROZEN:
                events.append(i + 1)
            run = 0
    return events


def main():
    paths = sorted(sys.argv[1:] or glob.glob(os.path.join(HERE, "recordings", "*.npz")))
    notes = {}
    notes_path = os.path.join(HERE, "recordings", "notes.txt")
    if os.path.exists(notes_path):
        for line in open(notes_path):
            name, _, text = line.strip().partition(" ")
            notes[name] = text

    print("%-5s %6s %7s %5s %15s %6s %6s %7s %4s  %s" % (
        "file", "frames", "seconds", "fps", "range C", "sat %", "rep %", "motion", "ffc", "notes"))
    for path in paths:
        data = np.load(path)
        temps = data["temps"]
        ticks = data["ticks_ms"].astype(np.int64)
        seconds = (ticks[-1] - ticks[0]) / 1000 if len(ticks) > 1 else 0.0
        fps = (len(ticks) - 1) / seconds if seconds > 0 else 0.0
        lo, hi = np.percentile(temps, (0.5, 99.5))
        limit = SATURATED[1] if data["high_temp"] else SATURATED[0]
        saturated = (temps >= limit).mean() * 100
        name = os.path.basename(path)[:-4]
        rep = repeated(temps).mean() * 100 if len(temps) > 1 else 0.0
        print("%-5s %6d %7.1f %5.1f %7.1f..%-6.1f %6.2f %6.1f %7.3f %4d  %s" % (
            name, len(temps), seconds, fps, lo, hi, saturated, rep, motion(temps), len(ffc_events(temps)),
            notes.get(name, "")))


if __name__ == "__main__":
    main()
