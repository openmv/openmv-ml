# Packs COCO for training: every image is letterboxed into a CACHE x CACHE uint8 array,
# with its boxes in the same pixels. Crowd boxes are dropped, as YOLOX does. The images
# are read from <coco_dir>/<split>.zip, no need to extract it.
# Usage: python prep.py <coco_dir> <split, e.g. train2017> <out prefix> [limit]
import json
import os
import sys
import zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

CACHE = 384


def letterbox(img, size):
    # Returns the image centered in a gray square, and its scale and offsets.
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))
    return out, (nw / w, nh / h, px, py)


def open_zip(path):
    global archive
    archive = zipfile.ZipFile(path)


def load(name):
    img = Image.open(archive.open(name)).convert("RGB")
    return (*letterbox(img, CACHE), img.size)


def main():
    coco, split, out = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    ann = json.load(open(os.path.join(coco, "annotations", f"instances_{split}.json")))
    images = sorted(ann["images"], key=lambda i: i["id"])[:limit]
    classes = {c: n for n, c in enumerate(sorted(c["id"] for c in ann["categories"]))}
    boxes = {i["id"]: [] for i in images}
    for a in ann["annotations"]:
        if a["image_id"] in boxes and not a["iscrowd"] and min(a["bbox"][2:]) > 0:
            boxes[a["image_id"]].append(a["bbox"] + [classes[a["category_id"]]])

    data = np.lib.format.open_memmap(out + "_images.npy", "w+", np.uint8, (len(images), CACHE, CACHE, 3))
    rows, start, rects = [], [0], []
    names = [split + "/" + i["file_name"] for i in images]
    with Pool(min(24, os.cpu_count()), initializer=open_zip, initargs=(os.path.join(coco, split + ".zip"),)) as pool:
        for n, (img, (sx, sy, px, py), (w, h)) in enumerate(pool.imap(load, names, 64)):
            data[n] = img
            rects.append((px, py, w * sx, h * sy))
            for x, y, bw, bh, c in boxes[images[n]["id"]]:
                rows.append((x * sx + px, y * sy + py, (x + bw) * sx + px, (y + bh) * sy + py, c))
            start.append(len(rows))
            if n % 10000 == 0:
                print(n, len(images), flush=True)
    data.flush()
    np.savez(out + "_boxes.npz", boxes=np.array(rows, np.float32).reshape(-1, 5), start=np.array(start),
             rects=np.array(rects, np.float32))
    print(f"{len(images)} images, {len(rows)} boxes")


if __name__ == "__main__":
    main()
