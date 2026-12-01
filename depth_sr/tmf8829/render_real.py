# Renders real TMF8829 frames: raw zones, hole fill + bilinear, and the int8 model.
# Usage: python -I render_real.py <frames.bin> <model.tflite> <out.png> [frame indexes]
import sys
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAX_MM = 6000.0


def fill_holes(depth, valid):
    depth, valid = depth.copy(), valid.copy()
    for _ in range(48):
        if valid.all():
            break
        p = np.pad(np.where(valid, depth, 0), 1)
        c = np.pad(valid.astype(np.float32), 1)
        s = sum(p[i:i + 32, j:j + 48] for i in range(3) for j in range(3))
        n = sum(c[i:i + 32, j:j + 48] for i in range(3) for j in range(3))
        fill = ~valid & (n > 0)
        depth[fill] = s[fill] / n[fill]
        valid |= fill
    return depth


def run_model(interp, depth_mm, valid):
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    x = np.stack([np.where(valid, depth_mm / MAX_MM, 0.0), valid.astype(np.float32)], -1)[None]
    s, z = i["quantization"]
    interp.set_tensor(i["index"], np.round(x / s + z).clip(-128, 127).astype(np.int8))
    interp.invoke()
    s, z = o["quantization"]
    return (interp.get_tensor(o["index"]).astype(np.float32) - z)[0, :, :, 0] * s * MAX_MM


def main():
    frames = np.fromfile(sys.argv[1], dtype=np.uint16).reshape(-1, 32, 48, 2)
    interp = tf.lite.Interpreter(model_path=sys.argv[2])
    interp.allocate_tensors()
    picks = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 10, 20, 29]

    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 2.8 * len(picks)))
    for row, k in enumerate(picks):
        depth = frames[k, :, :, 0].astype(np.float32)
        valid = depth > 0
        vmin, vmax = np.percentile(depth[valid], [2, 98]) if valid.any() else (0, MAX_MM)

        raw = np.where(valid, depth, np.nan)
        bilinear = tf.image.resize(fill_holes(depth, valid)[..., None], (128, 192), method="bilinear").numpy()[..., 0]
        model = run_model(interp, depth, valid)
        model = np.where(model < 30.0, np.nan, model)  # No target.

        for col, (img, title) in enumerate([(raw, "raw 48x32 (holes white)"),
                                            (bilinear, "hole fill + bilinear 192x128"),
                                            (model, "int8 model 192x128")]):
            ax = axes[row][col]
            ax.imshow(img, cmap="turbo_r", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title("frame %d: %s" % (k, title), fontsize=8)
            ax.axis("off")
        print("frame %d: %d/%d valid, %.0f..%.0f mm" % (k, valid.sum(), valid.size, vmin, vmax))

    plt.tight_layout()
    plt.savefig(sys.argv[3], dpi=90)


if __name__ == "__main__":
    main()
