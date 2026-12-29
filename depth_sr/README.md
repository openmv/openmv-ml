# Depth super-resolution

Trains int8 models that upscale time-of-flight depth maps 4x on the N6's NPU.
The models predict convex upsampling weights over the 3x3 neighboring zones, and
the output depth is a weighted average of measured depths, computed on the CPU
with `ml.convex_upsample()`.

Run the scripts with `python -I <script>`, in the shared environment (see ../README.md).

- `datasets/`: source datasets, shared by the sensors.
  - `nyu_depth_v2_labeled.mat`: NYU Depth v2 (labeled set).
  - `hypersim/`: Hypersim depth and color images (`download_hypersim.py`).
- `vl53l9cx/`: VL53L9CX (54x42 -> 216x168), trained on Hypersim.
  - `capture.py`, `calibrate.py`, `align.py`: capture and calibration to the color sensor.
  - `noise/`, `analyze_noise.py`: real recordings and the noise analysis for the simulator.
  - `prep_hypersim.py`, `train.py`: training data and training (`color` for the color-guided model).
  - `models/hypersim/vl53l9cx_sr.tflite`: the shipped model.
- `tmf8829/`: TMF8829 (48x32 -> 192x128), trained on NYU.
  - `prep.py`, `train.py`: training data and training.
  - `models/tmf8829_sr.tflite`: the shipped model, `models/experiments/`: earlier designs.
  - `experiments/`: the scripts and logs of earlier designs.

## Datasets

Not included. Download them from their sources, and follow their terms and citation requests.

| Dataset | Source | License |
|---|---|---|
| Hypersim | [apple/ml-hypersim](https://github.com/apple/ml-hypersim) | CC BY-SA 3.0 |
| NYU Depth v2 (labeled set) | [NYU](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | None stated, cite the paper |

The sensor recordings used for the noise models and for testing are not included either.
