"""
train_colorizer_v2.py
----------------------
Improved colorizer training: fixes the washed-out/sepia look you get
from a plain encoder-decoder + plain MSE loss.

Two key changes vs the first version:
  1. U-Net architecture (skip connections) -> preserves fine detail
     instead of blurring it away through the bottleneck.
  2. Saturation-weighted loss -> the plain MSE loss rewards the model
     for "hedging" toward gray/brown because that minimizes average
     error across many plausible colors. This loss gives extra weight
     to already-colorful pixels, pushing the model to commit to more
     vivid predictions instead of playing it safe.

Usage:
    python train_colorizer_v2.py
"""

import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from skimage.color import rgb2lab

# ---------------- CONFIG ---------------- #
OWN_IMAGES_DIR = "images"
IMG_SIZE = 96                          # smaller than 128 = faster per epoch, still decent detail
EPOCHS = 40                            # fewer epochs; early stopping + higher LR compensate
BATCH_SIZE = 16                        # smaller batch = more weight updates per epoch on CPU
MODEL_OUT = "colorizer_model.keras"   # native Keras format, avoids the .h5 load issue
USE_MIXED_PRECISION = True            # ~1.5-2x speedup on most NVIDIA GPUs (RTX/GTX 16xx+)
# ----------------------------------------- #


def setup_gpu():
    """
    Detects available GPU(s), enables memory growth (so TF doesn't grab all
    VRAM upfront), and optionally turns on mixed precision for faster training.
    Prints clearly whether a GPU was found so there's no guessing.
    """
    gpus = tf.config.list_physical_devices("GPU")

    if not gpus:
        print("=" * 60)
        print("NO GPU DETECTED — training will run on CPU (slower).")
        print("If you have an NVIDIA GPU, this usually means CUDA/cuDNN")
        print("aren't installed correctly, or you have the CPU-only")
        print("tensorflow package instead of tensorflow[and-cuda].")
        print("See the setup notes below this script for how to fix it.")
        print("=" * 60)
        return False

    print("=" * 60)
    print(f"GPU DETECTED: {len(gpus)} device(s) found")
    for gpu in gpus:
        print(f"  -> {gpu}")
    print("=" * 60)

    # Prevent TF from allocating all VRAM immediately - avoids OOM crashes
    # on laptops with limited VRAM (e.g. 4-6GB).
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"Note: could not set memory growth ({e}) - continuing anyway.")

    if USE_MIXED_PRECISION:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision (float16) ENABLED for faster training.")

    return True


def load_own_images(folder, size=IMG_SIZE):
    paths = glob.glob(os.path.join(folder, "*.jpg")) + \
            glob.glob(os.path.join(folder, "*.png")) + \
            glob.glob(os.path.join(folder, "*.jpeg"))
    if not paths:
        raise FileNotFoundError(f"No images found in '{folder}'.")
    imgs = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size))
        imgs.append(img.astype("float32") / 255.0)
    print(f"Loaded {len(imgs)} images from '{folder}'")
    return np.array(imgs)


def augment(rgb_batch):
    """Simple augmentation: horizontal flips, doubles the effective dataset size."""
    flipped = rgb_batch[:, :, ::-1, :]
    return np.concatenate([rgb_batch, flipped], axis=0)


def rgb_batch_to_lab_channels(rgb_batch):
    L_list, ab_list = [], []
    for img in rgb_batch:
        lab = rgb2lab(img)
        L = lab[:, :, 0] / 50.0 - 1.0
        ab = lab[:, :, 1:] / 128.0
        L_list.append(L)
        ab_list.append(ab)
    L_arr = np.expand_dims(np.array(L_list), -1).astype("float32")
    ab_arr = np.array(ab_list).astype("float32")
    return L_arr, ab_arr


def saturation_weighted_mse(y_true, y_pred):
    """
    Standard MSE, but pixels with more saturation (larger |ab|) get extra
    weight. This discourages the model from just predicting near-zero
    (gray/brown) ab values everywhere to minimize average error.
    Weight bumped higher than v1 so vivid colors get learned faster,
    within fewer epochs.
    """
    error = tf.square(y_true - y_pred)
    saturation = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1, keepdims=True) + 1e-6)
    weight = 1.0 + 6.0 * saturation  # stronger push toward vivid colors, faster
    weighted_error = error * weight
    return tf.reduce_mean(weighted_error)


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def build_unet(input_shape):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 64)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 128)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 256)
    p3 = layers.MaxPooling2D()(c3)

    # Bottleneck
    b = conv_block(p3, 512)

    # Decoder (with skip connections)
    u3 = layers.UpSampling2D()(b)
    u3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 256)

    u2 = layers.UpSampling2D()(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 128)

    u1 = layers.UpSampling2D()(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 64)

    # dtype="float32" on the final layer keeps output precision stable even
    # when mixed_float16 policy is active globally (recommended by Keras).
    outputs = layers.Conv2D(2, 3, padding="same", activation="tanh", dtype="float32")(d1)

    model = models.Model(inputs, outputs)
    return model


def main():
    has_gpu = setup_gpu()

    print("Loading dataset...")
    rgb_data = load_own_images(OWN_IMAGES_DIR)

    if len(rgb_data) < 50:
        print(f"WARNING: only {len(rgb_data)} images found. More data (300+) "
              f"will noticeably improve results. Consider running download_images.py "
              f"with a higher --count.")

    print("Augmenting (horizontal flips)...")
    rgb_data = augment(rgb_data)
    print(f"Dataset size after augmentation: {len(rgb_data)}")

    print("Converting to Lab channels...")
    L, ab = rgb_batch_to_lab_channels(rgb_data)

    print("Building U-Net model...")
    model = build_unet(L.shape[1:])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
                  loss=saturation_weighted_mse)
    model.summary()

    lr_schedule = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
    )

    print(f"Training on {'GPU' if has_gpu else 'CPU'}, batch size {BATCH_SIZE}...")
    model.fit(
        L, ab,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[lr_schedule, early_stop],
    )

    model.save(MODEL_OUT)
    print(f"\nSaved trained model to '{MODEL_OUT}'")


if __name__ == "__main__":
    main()
