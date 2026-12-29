# Optical flow

Dense optical flow for OpenMV: NanoFlowNet (TU Delft, MIT license, ICRA 2023) retrained from
scratch on permissively licensed data, AutoFlow and TartanAir (both CC BY 4.0). Two sizes:

| Model | Boards | Params | Input | Outputs per 4x4 cell |
|---|---|---|---|---|
| NanoFlowNet | AE3, N6 (NPU) | 174K | two 160x112 gray frames | flow (dx, dy) px, expected error px |
| NanoFlowNet-s | RT1060 (CPU) | 49K | two 160x112 gray frames | flow (dx, dy) px, expected error px |

The firmware's `lib/models/nanoflownet_112x160.tflite` and `nanoflownet_s_112x160.tflite` and
`ml.apps.OpticalFlow` use them.

## Changes from upstream

- **Architecture (`--arch bn`).** Upstream's stage-5 context path is dead in its released weights
  and in every model we trained with it: the global context, ReLU(conv1x1(mean(stage5))), is
  multiplied into the attention output and the network has no BatchNorm, so the ReLU dies and the
  path outputs zeros. STDC-Seg, which NanoFlowNet is based on, adds the context and uses BatchNorm.
  `nanoflownet_model.py` builds upstream exactly (`mul`) or with the fix (`add`, `sigmoid`, `bn`);
  `bn` (add, plus BatchNorm after every convolution, folded away at export) is 38% better than
  `mul` at the same step and has no dead channels.
- **Zero-motion pairs.** 5% of every batch is the same frame twice with independent simulated
  sensor noise (static, dark, near-black, flat), labelled zero flow, so the models don't invent
  motion in the dark.
- **Quantization.** Float training to a plateau, then a 40k-step QAT fine-tune, then direct
  conversion of the QAT model (keeps its learned ranges). QAT from scratch was unstable.
- **Confidence.** A small head (3x3 depthwise + 1x1 convolution) on the frozen network's last
  features predicts each cell's expected error, b = 0.1 + softplus(s) px, trained on the QAT
  model's own errors (`train_conf.py`). Exported as a second output.
- **Output units.** Upstream's released model predicts flow 4.55x too large for its input (its
  loader resizes images and flow fields without rescaling the flow values); `eval_*` divide its
  output by that factor for comparisons.

## Results

MPI Sintel training split (neither model trained on it), EPE in 1024x436 pixels, INT8:

| Model | Clean | Final |
|---|---|---|
| Zero flow | 13.221 | 13.221 |
| Upstream NanoFlowNet (model-best.h5), INT8 calibrated on FlyingChairs2 | 8.179 | 8.858 |
| NanoFlowNet (ours) | 6.900 | 7.423 |
| NanoFlowNet-s (ours) | 7.639 | 7.952 |

Held-out validation (AutoFlow / TartanAir office + office2), INT8: NanoFlowNet 1.204 / 1.249,
NanoFlowNet-s 1.464 / 1.438 px.

## N6 notes

- ST Edge AI runs `AVERAGE_POOL_2D` with SAME padding and `RESIZE_BILINEAR` in software on the
  N6, with results that differ from TFLite's; the `bn` models amplify the difference into false
  motion on dark frames. `export_nano.py --npu-ops` writes them as equivalent ops the NPU runs
  (pad + VALID pool + edge correction; four fixed depthwise phases + depth_to_space + edge
  correction), exact in float, unchanged in accuracy. The AE3 runs these models too.
- `nano_bisect.py` exports a model truncated at successive points, with the host's int8 outputs,
  to find where a board's results start to differ.
- The converter can emit the two frame inputs in either order; `export_nano.py` puts frame0 first.

## Pipeline

Training runs on a GPU pod with the network volume at `/workspace` (`remote/setup.sh` sets up
the environment and clones upstream into `nanoflownet/upstream/`, not committed).

1. Data: `remote/prep_all.sh` downloads and converts AutoFlow and TartanAir
   (`prep_autoflow.py`, `prep_tartanair.py`), `build_cache.py` and `build_tartanair_cache.py`
   build the gray training caches (TartanAir office and office2 held out).
2. Training: `remote/train_nano.sh v7 --arch bn --steps 500000 --n6-dark n6_dark.npz` trains both
   sizes (`train_nano.py`: float until the plateau schedule stops, then QAT).
   `train_nano.py --arch mul add sigmoid bn` trains several architectures side by side on the same
   batches.
3. Confidence: `train_conf.py --variant nanoflownet --arch bn --weights runs/nanoflownet_v7/best_qat.weights.h5 ...`
4. Export:
   ```
   python -I export_nano.py --variant nanoflownet --arch bn --qat --qat-direct --npu-ops \
       --weights runs/nanoflownet_v7/best_qat.weights.h5 --conf runs/nanoflownet_v7/conf/head.weights.h5 \
       --cache datasets/cache/autoflow_s050_gray --cache2 datasets/cache/h2/tartanair_gray_train \
       --val-cache2 datasets/cache/h2/tartanair_gray_val --out nanoflownet_112x160.tflite
   ```
5. Evaluation: `build_sintel_cache.py`, `eval_sintel_all.py` (all models, original Sintel pixels),
   `eval_sintel.py`, `eval_upstream_nano.py`; `fetch_fc2_calib.py` fetches FlyingChairs2 pairs to
   calibrate upstream's INT8 model.

`n6_dark.npz` (real dark frames from an N6, used as a validation check) and all datasets, runs and
models stay local (see `.gitignore`).

## Datasets

Not included. Download them from their sources, and follow their terms and citation requests.

| Dataset | Source | License |
|---|---|---|
| AutoFlow | [Google](https://autoflow-google.github.io/) | CC BY 4.0 |
| TartanAir | [CMU AirLab](https://theairlab.org/tartanair-dataset/) | CC BY 4.0 |

MPI Sintel is used for testing only.
