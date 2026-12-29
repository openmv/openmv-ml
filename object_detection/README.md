# Object detection

Trains YOLOX-Nano for the N6 and AE3, and exports it to an int8 `.tflite`. The person models
are pruned, and the 80-class model has its full size. All of them take 256x256 images.

The weights we start from are YOLOX's (Apache-2.0), as converted by
[LibreYOLO](https://pypi.org/project/libreyolo/) (MIT).

| Model | AP | AP50 | N6 | AE3 |
|---|---|---|---|---|
| Person, 25% pruned | 0.313 | 0.569 | 8.1 ms | 22.3 ms |
| Person, 50% pruned | 0.264 | 0.507 | 6.6 ms | 15.5 ms |
| 80 classes | 0.192 | 0.321 | 12.1 ms | 29.1 ms |

Int8 models on COCO val2017. Times include scaling the image, but not post-processing.

## Setup

These scripts need their own virtual environment, with Python 3.12:

    pip install -r object_detection/requirements.txt
    pip install --no-deps torch-pruning==1.6.0

If OpenCV fails to load on a machine without a display, replace `opencv-python` with
`opencv-python-headless`.

Training needs a GPU with about 60 GB of memory, because the images are kept on it. The
prepared images take about 50 GB on disk. The float training takes about an hour on an H100,
and so does the int8 training.

## Person model

Tune the full model on people, prune it, tune it again, then train it for int8. Tuning before
pruning is worth 0.01 to 0.015 AP.

    cd object_detection
    python prep.py <coco> train2017 <data>/train
    ARGS="--data <data>/train --coco <coco> --classes 0"
    python train.py runs/full $ARGS --epochs 40 --no-mosaic 8 --val-every 5
    python prune.py runs/full/best.pt 0.25 runs/p25.pt
    python train.py runs/p25 $ARGS --init runs/p25.pt --epochs 40 --no-mosaic 8 --val-every 5
    python train.py runs/p25_int8 $ARGS --init runs/p25/best.pt --int8 --epochs 30 \
        --no-mosaic 30 --lr 0.0005 --val-every 1
    python export.py runs/p25_int8/best.pt person.tflite

`<coco>` has `train2017.zip`, the extracted `val2017/` and `annotations/`.

## 80-class model

The weights are already trained on these classes, so it only needs the int8 training: run the
last `train.py` without `--classes` and `--init`, then export it.

## Export for the N6

`export.py` works around two problems of the N6 compiler (ST Edge AI 4.0.1). The first one,
which gives wrong results, is always fixed. The second one, which runs some activations on the
CPU, needs the compiler. With `stedgeai` in the `PATH`, run this on the exported model, then
score it again:

    python export.py person.tflite person_n6.tflite <openmv>/lib/stai/scripts/neuralart.json
    python evaluate.py <coco> person_n6.tflite 0 0

The last argument of `evaluate.py` is the class, leave it out to score all 80.

## Datasets

Not included. Download them from their sources, and follow their terms and citation requests.

| Dataset | Source | License |
|---|---|---|
| COCO 2017 | [COCO](https://cocodataset.org) | Annotations CC BY 4.0, images under their Flickr terms |
