# Trains a larger model that works at half the output resolution, to find how much color
# can improve the result with the same output (convex weights over the 3x3 zones).
# Usage: python -I teacher.py <data_dir> <out_dir> [epochs]
import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import train as t
from train import OH, OW, SCALE, SUB, ZH, ZW


def build():
    L = tf.keras.layers
    conv = lambda f, s=1: L.Conv2D(f, 3, strides=s, padding="same", activation="relu")
    zones = tf.keras.Input((ZH, ZW, 3), name="zones")
    color = tf.keras.Input((OH, OW, 3), name="color")
    s1 = conv(32)(conv(32, 2)(color))                   # 84x108
    x = L.Concatenate()([conv(64, 2)(s1), conv(32)(zones)])
    for _ in range(4):
        x = conv(96)(x)                                 # 42x54
    x = L.Lambda(lambda v: tf.nn.depth_to_space(v, 2))(conv(192)(x))
    x = L.Concatenate()([x, s1])
    x = conv(48)(conv(48)(x))                           # 84x108
    # 9 weights for each of the 2x2 output pixels.
    w = L.Conv2D(36, 3, padding="same", bias_initializer=tf.keras.initializers.Constant(3.0))(x)
    return tf.keras.Model([zones, color], L.ReLU(6.0)(w))


def per_zone(w):
    # (N, 84, 108, 4 * 9) -> (N, 42, 54, 16 * 9), in the order of depth_to_space.
    # The GPU has no transpose of this rank, so the channels are reordered instead.
    return tf.gather(tf.nn.space_to_depth(w, 2), ORDER, axis=-1)


# Channels of space_to_depth: block y, x, pixel y, x, weight.
ORDER = np.arange(2 * 2 * 2 * 2 * 9).reshape(2, 2, 2, 2, 9).transpose(0, 2, 1, 3, 4).ravel()


def main():
    data, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    os.makedirs(out_dir, exist_ok=True)
    train, n = t.dataset(data, "train", True)
    steps = n // t.BATCH
    model = build()
    print("params", model.count_params(), "steps", steps, flush=True)
    limit = int(os.environ.get("LIMIT", "0"))
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps * epochs, alpha=0.02))

    @tf.function(reduce_retracing=True)
    def step(z, c, y):
        f = t.depth_features(z)
        col = t.augment_color(tf.cast(c, tf.float32) / 255.0)
        with tf.GradientTape() as tape:
            loss = t.loss_fn(y, t.upsample(z, per_zone(model([f, col], training=True))))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    for e in range(epochs):
        total, count = 0.0, 0
        for z, c, y in train:
            total += float(step(z, c, y))
            if count == 0:
                import time
                start = time.time()
            elif count == 40 and e == 0:
                print("%.0f ms/step" % ((time.time() - start) / 40 * 1000), flush=True)
            count += 1
            if limit and count == limit:
                break
        print("epoch %d/%d loss %.5f" % (e + 1, epochs, total / count), flush=True)
        model.save_weights(os.path.join(out_dir, "teacher.weights.h5"))

    def predict(zones, color):
        out = []
        for i in range(0, len(zones), 8):
            f = t.depth_features(zones[i:i + 8])
            w = model([f, tf.constant(color[i:i + 8])], training=False)
            out.append(t.upsample(zones[i:i + 8], per_zone(w)).numpy())
        return np.concatenate(out)

    t.evaluate(predict, data)


if __name__ == "__main__":
    main()
