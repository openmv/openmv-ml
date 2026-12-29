# Object tracking

Single object tracking for OpenMV: NanoTrack V3 (SiamTrackers, Apache 2.0), converted from the
released weights to two int8 models. Pick an object once, and it's found again in every frame,
whatever it is.

| Model | Input | Output | Runs |
|---|---|---|---|
| `nanotrack_template` | 127x127 RGB crop of the object | 8x8x96 features | once, when the object is picked |
| `nanotrack_track` | 255x255 RGB crop around the last position, and the template's features | 15x15 scores (2) and boxes before the exp (4) | every frame |

The firmware's `lib/models/nanotrack_template.tflite` and `nanotrack_track.tflite` are the int8
models from `build.py`, and its NanoTrack example has the tracking logic of `tracker.py`.

## Changes from upstream

The network is the authors', with their weights. It's rewritten so that the N6's compiler (ST Edge
AI) and Vela compile it:

- **RGB input.** The released weights take BGR; the first convolution's input channels are swapped.
- **Hard-swish as one op** (ONNX opset 14). Opset 13 splits it, and the TFLite converter then gives
  the 0..1 gate the scale of the product, as few as 3 levels.
- **The head in TensorFlow, NHWC** (`head.py`), with the batch norms folded. Converted from
  PyTorch, it has 4D transposes, which ST Edge AI can't compile.
- **The pixel-wise correlation** is a multiply of two 3D tensors. As 4D by 3D, ST Edge AI fails.
- **The depthwise correlation**, with the template as the kernel, is the sum of 16 shifted windows of
  the search area times one channel vector of the kernel, both taken with one-hot depthwise
  convolutions instead of slices, which ST Edge AI runs on the CPU.
- **Each tower's last 1x1 convolution is folded** into the score or box convolution after it. Two
  1x1 convolutions in a row compute wrong results on the N6.
- **The exp of the box output** is left out of the model, and applied in the tracker.

On the N6, everything runs on the NPU except the head's two correlation multiplies, whose weights
come from the template at run time. Vela puts both models fully on the Ethos-U55 and U85.

## Results

One-step accuracy on 540 frames of 9 OTB-100 sequences, each tracked from the true box 5 frames
earlier (`evaluate.py`):

| Model | IoU with the true box | Without the calibration sequences |
|---|---|---|
| float32 | 0.791 | 0.797 |
| int8 | 0.786 | 0.795 |

## Steps

```
git clone https://github.com/HonglinChu/SiamTrackers   # NanoTrack/ has the code and weights
NT=SiamTrackers/NanoTrack
python -I load.py $NT                                 # check the weights load
python -I export.py $NT export
python -I build.py $NT OTB2015 export out Bolt2 Girl2 BlurCar4
python -I evaluate.py OTB2015 out Bolt2 Girl2 BlurCar4
```

`build.py` writes `nanotrack_template_int8.tflite` and `nanotrack_track_int8.tflite`, the
firmware's models, and their float32 versions. The 9 sequences are Basketball, Bolt, Bolt2,
BlurCar4, Car4, David3, Girl, Girl2 and Walking2, from OTB-100, used for calibration and testing
only.

The scripts were run with their own requirements (`requirements.txt`): onnx2tf needs NumPy 1.x.
