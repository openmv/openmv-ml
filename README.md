# OpenMV ML

Training code for the machine learning models that ship with the
[OpenMV firmware](https://github.com/openmv/openmv). Each model has its own
folder with the scripts to capture sensor data, build the training set, train,
and export the int8 `.tflite` that runs on the camera. The trained models
themselves live in the firmware's `lib/models/`.

## Models

| Folder | Model | Input -> output | Trained on |
|---|---|---|---|
| `thermal_sr/` | FLIR Lepton 3.5 thermal super-resolution | 160x120 -> 640x480 | PBVS thermal SR set, Tau2-101 |
| `depth_sr/vl53l9cx/` | ST VL53L9CX depth super-resolution | 54x42 -> 216x168 | Hypersim |
| `depth_sr/tmf8829/` | ams-OSRAM TMF8829 depth super-resolution | 48x32 -> 192x128 | NYU Depth v2 |
| `object_detection/` | YOLOX-Nano person and 80-class detectors | 256x256 RGB -> boxes | COCO |
| `object_tracking/` | NanoTrack V3 single object tracker | 127x127 template and 255x255 search crops -> 15x15 scores and boxes | Released weights, converted and calibrated on OTB-100 |
| `optical_flow/` | NanoFlowNet and NanoFlowNet-s dense optical flow | two 160x112 gray frames -> flow and expected error per 4x4 cell | AutoFlow, TartanAir |

The three super-resolution models have the same design. The network runs at the
sensor's resolution on the NPU and predicts, for each output pixel, blend
weights over the 3x3 neighboring input pixels (convex upsampling, as in RAFT).
The output is a weighted average of the measured values, computed on the CPU
with `ml.convex_upsample()`, so it never invents temperatures or distances that
weren't measured. The training data is degraded to match each sensor's measured
noise and blur.

`object_detection/` and `object_tracking/` have their own requirements, see
their READMEs.

## Setup

The scripts were run with Python 3.12, TensorFlow 2.18 and Keras 3, in one
virtual environment shared by all models. Run them with `python -I <script>`.

## Datasets

The datasets, sensor recordings and trained models are not included in this
repository. Each folder's README lists its datasets, with their sources and
licenses. Download them from there, and follow their terms and citation requests.

## References

- R. E. Rivadeneira, P. L. Suarez, A. D. Sappa and B. X. Vintimilla. Thermal
  Image SuperResolution Through Deep Convolutional Neural Network. ICIAR 2019.
- R. E. Rivadeneira, A. D. Sappa and B. X. Vintimilla. Thermal Image
  Super-Resolution: A Novel Architecture and Dataset. VISAPP 2020.
- M. Roberts et al. Hypersim: A Photorealistic Synthetic Dataset for Holistic
  Indoor Scene Understanding. ICCV 2021.
- N. Silberman et al. Indoor Segmentation and Support Inference from RGBD
  Images. ECCV 2012.
- Y. Wu, J. Lim and M.-H. Yang. Object Tracking Benchmark. TPAMI 2015.
- Z. Teed and J. Deng. RAFT: Recurrent All-Pairs Field Transforms for Optical
  Flow. ECCV 2020.
