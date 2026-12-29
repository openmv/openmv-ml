# Thermal super-resolution

Trains an int8 model that upscales FLIR Lepton 3.5 frames (160x120) on the N6's
NPU, from raw temperatures, with the same convex upsampling design as
`../depth_sr`.

Run the scripts with `python -I <script>`, in the shared environment (see ../README.md).

- `capture.py`, `cam_capture.py`: record raw Lepton temperature frames.
- `check.py`: summarizes the recordings, to check them.
- `analyze_noise.py`, `analyze_blur.py`: measure the noise and the blur, for the simulator.
- `recordings/`: the recordings, `NNN.npz`.

## Datasets

Not included. Download them from their sources, and follow their terms and citation requests.

| Dataset | Source | License |
|---|---|---|
| PBVS thermal SR (FLIR FC-6320, 640x480) | [CIDIS, ESPOL](https://www.cidis.espol.edu.ec/es/content/dataset-lr-mr-hr-far-infrared-image) | None published, cite the paper |
| Tau2-101 (FLIR Tau2, 640x512) | [CIDIS, ESPOL](https://www.cidis.espol.edu.ec/es/content/dataset-far-infrared-images) | None published, cite the paper |

The Lepton recordings used for the noise model and for testing are not included either.

## Collecting data

### Setup

1. Flash the firmware built from the `thermal_sr` branch (it adds
   `IOCTL_LEPTON_READ_TEMPS`), with the Lepton 3.5 module on the N6.
2. Power the camera and let it warm up before recording, until the "sensor"
   temperature in the tool's status line stops climbing (less than about
   0.1 C per minute), usually 10 to 15 minutes. While it warms up, the
   readings drift (a wall "cools" by about 1 C in 10 seconds), the noise is
   higher, and the Lepton recalibrates (FFC, the shutter click) often.
3. Close the IDE's connection to the camera, then start the tool:
   ```
   cd tools/thermal_sr
   python -I capture.py
   ```
   Use `--high-temp` only for the high temperature session (E below).
4. Check the view: a hand or face should read about 30 to 35 C at the cross.
Keys: `R` starts recording, `R` again stops and saves. `X` cancels, `Q`
quits. Long recordings are saved in parts of about 2 minutes, each its own
file.

After each recording, the window asks for a short description: type it (e.g.
`A1 noise, plain wall 1 m`, using the step names below) and press ENTER. It's
saved in `recordings/notes.txt` for all the files of the recording. ESC
discards the recording instead (deletes its files). The box starts with the
last description, to edit.

Each frame is about 77 KB, so 20 minutes is about 850 MB.

### A. Noise (camera still)

Prop the camera or use a tripod. Nothing in the view may move, including
you, so stand behind the camera.

1. A plain surface that fills the whole view: 10 seconds. Get as close as
   you need: a wall, a closed door, the ceiling or a table top at 30 to 50 cm
   all work. The distance doesn't matter, only that nothing else is in view.
2. A desk scene with warm and cold objects (a laptop, a hot mug, a cold
   drink, a hand resting still): 10 seconds.
3. The same desk scene for 5 minutes, without touching anything. It must
   include at least one shutter click (FFC), which happens every few
   minutes. Add to its description when you heard it, if you can.

### C. Training footage (camera moving)

This is most of the data. Hold the camera and record while slowly moving
through the scenes below. Record in sessions of 2 to 3 minutes.

How to move:
- Slowly: a few pixels per frame. The Lepton makes about 9 frames per
  second, and fast motion smears the frames.
- Keep changing what's in view and the distance. Don't stay on one view for
  more than a few seconds.
- Avoid views that are almost uniform (a bare wall, the sky, the floor) for
  more than a second or two.
- Never point it at the sun.
- Ask people before recording them.

Scenes, with the time to aim for:

| Scene | Time | What to film |
|---|---|---|
| People, close | 3 min | Faces at 30 to 50 cm, hands at 20 to 30 cm (fingers spread, moving, holding things), arms, hair, glasses |
| People, far | 2 min | Upper body at 1 to 2 m, whole body as far as the room allows, several people together, people walking |
| Desk and electronics | 3 min | Powered boards and chips, chargers, power bricks, laptop keyboard and vents, monitors, cables, a soldering station |
| Kitchen | 2 min | Kettle, hot and cold mugs, a pan of warm water, fridge open, tap with hot and cold water, food |
| Building | 3 min | Windows (cold glass), radiators, pipes, doors, lights, ceiling, floor, furniture, stairs |
| Traces | 1 min | Handprints and footprints: touch a table or wall, then film it; a chair just after someone sat on it |
| Outdoors | 3 min | Walls, windows from outside, cars (wheels and engines warm), trees, people at a distance, the sky in part of the view only |

### D. Optional: still scenes

10 to 20 still recordings of 3 seconds each, of different scenes, with the
camera propped up. They give clean, noise-free averages to test the model on.

### E. High temperature mode

Restart the tool with `--high-temp` and record 2 minutes of hot things,
moving as in C: a stove or hot plate, an oven, a soldering iron, hot pans,
light bulbs. Stay at a safe distance.

- In the normal mode, readings stop at about 140 C and anything hotter is
  flat, so use this mode for hot things only.
- Glass blocks thermal infrared: through a closed oven door the camera sees
  the glass's own temperature, not the inside. Open the door for a few
  seconds to film the interior.
- Keep the camera about 1 m from an open oven. The burst of hot air when the
  door opens is the risk, the Lepton isn't made to sit in it.

### When you're done

Run `python -I check.py` to see a summary of all recordings,
and tell me when they're done. I'll check them before training.
