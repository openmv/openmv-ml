# Downloads a subset of Hypersim (CC BY-SA 3.0): the tonemapped color image and the
# depth (radial, mm) of a few frames of each scene, using range requests.
# Usage: download_hypersim.py <out_dir> [frames_per_scene]
import concurrent.futures
import io
import os
import re
import sys
import urllib.request
import zipfile

import cv2
import h5py
import numpy as np

LIST = "https://raw.githubusercontent.com/apple/ml-hypersim/main/code/python/tools/dataset_download_images.py"


class HttpFile(io.RawIOBase):
    """A remote file read with range requests, in cached blocks."""
    BLOCK = 1 << 18

    def __init__(self, url):
        self.url, self.pos, self.blocks = url, 0, {}
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=30).headers["Content-Length"])

    def fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
        for attempt in range(4):
            try:
                return urllib.request.urlopen(req, timeout=60).read()
            except Exception:
                if attempt == 3:
                    raise

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        first, last = self.pos // self.BLOCK, (self.pos + n - 1) // self.BLOCK
        missing = [b for b in range(first, last + 1) if b not in self.blocks]
        if missing:
            start, end = missing[0], missing[-1] + 1
            data = self.fetch(start * self.BLOCK, min(end * self.BLOCK, self.size))
            for b in range(start, end):
                self.blocks[b] = data[(b - start) * self.BLOCK:(b - start + 1) * self.BLOCK]
        data = b"".join(self.blocks[b] for b in range(first, last + 1))
        offset = self.pos - first * self.BLOCK
        self.pos += n
        for b in [b for b in self.blocks if b < first - 8]:
            del self.blocks[b]
        return data[offset:offset + n]


def scene(url, out, count):
    name = os.path.basename(url)[:-4]
    if len([f for f in os.listdir(out) if f.startswith(name + "_") and f.endswith(".png")]) >= count:
        return name, 0
    done = 0
    with zipfile.ZipFile(HttpFile(url)) as z:
        names = set(z.namelist())
        frames = []
        for n in names:
            m = re.match(r"(.*)/images/scene_(cam_\d+)_geometry_hdf5/frame\.(\d+)\.depth_meters\.hdf5$", n)
            if m:
                color = "%s/images/scene_%s_final_preview/frame.%s.tonemap.jpg" % m.groups()
                if color in names:
                    frames.append((n, color, "%s_%s_%s" % (name, m.group(2), m.group(3))))
        frames.sort()
        for i in np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int):
            depth_name, color_name, key = frames[i]
            with h5py.File(io.BytesIO(z.read(depth_name))) as f:
                depth = np.array(f["dataset"], np.float32)
            # Skip frames that are mostly invalid or not a room.
            ok = np.isfinite(depth) & (depth > 0.05) & (depth < 60)
            if ok.mean() < 0.97:
                continue
            mm = np.where(ok, np.clip(depth * 1000, 0, 65535), 0).astype(np.uint16)
            with open(os.path.join(out, key + ".jpg"), "wb") as f:
                f.write(z.read(color_name))
            cv2.imwrite(os.path.join(out, key + ".png"), mm)
            done += 1
    return name, done


def main():
    out, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    os.makedirs(out, exist_ok=True)
    text = urllib.request.urlopen(LIST, timeout=30).read().decode()
    urls = sorted(set(re.findall(r"https://[^\"' ]+?/scenes/ai_\d+_\d+\.zip", text)))
    print("scenes", len(urls), flush=True)
    total = failed = 0
    with concurrent.futures.ThreadPoolExecutor(24) as pool:
        jobs = [pool.submit(scene, u, out, count) for u in urls]
        for k, job in enumerate(concurrent.futures.as_completed(jobs)):
            try:
                total += job.result()[1]
            except Exception as e:
                failed += 1
                if failed < 5:
                    print("failed", repr(e)[:100], flush=True)
            if k % 20 == 0:
                print("%d/%d scenes, %d frames, %d failed" % (k + 1, len(urls), total, failed), flush=True)
    print("DONE %d frames, %d failed" % (total, failed), flush=True)


if __name__ == "__main__":
    main()
