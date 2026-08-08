"""
colorize.py
-----------
Use the model trained by train_colorizer.py to colorize a black-and-white
(or grayscale-converted) image.

Usage:
    python colorize.py path/to/image.jpg
"""

import sys
from xml.parsers.expat import model
import numpy as np
import cv2
import tensorflow as tf
from skimage.color import lab2rgb

MODEL_PATH = "colorizer_model.keras"  # must match the output of train_colorizer.py


def colorize(image_path, model):
    # Read image and convert to grayscale (in case it's already color)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at '{image_path}'")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Model was trained on a fixed input size - match it
    input_shape = model.input_shape  # (None, H, W, 1)
    H, W = input_shape[1], input_shape[2]

    gray_resized = cv2.resize(gray, (W, H))

    # Normalize L channel to [-1, 1] the same way training did
    L = gray_resized.astype("float32") / 255.0 * 100.0  # approx L in [0,100]
    L_norm = L / 50.0 - 1.0
    L_input = L_norm.reshape(1, H, W, 1)

    # Predict ab channels
    ab_pred = model.predict(L_input)[0]  # shape (H, W, 2), in [-1, 1]
    ab_pred = ab_pred * 128.0            # back to Lab's ab range

    # Reconstruct Lab image and convert to RGB
    lab_out = np.zeros((H, W, 3), dtype="float32")
    lab_out[:, :, 0] = L
    lab_out[:, :, 1:] = ab_pred

    rgb_out = lab2rgb(lab_out)
    rgb_out = np.clip(rgb_out * 255, 0, 255).astype("uint8")
    bgr_out = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)

    # Resize both to a common size for a nice side-by-side comparison
    display_size = (400, 400)
    gray_disp = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), display_size)
    color_disp = cv2.resize(bgr_out, display_size)

    result = cv2.hconcat([gray_disp, color_disp])
    return result, bgr_out


def main():
    if len(sys.argv) < 2:
        print("Usage: python colorize.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    print("Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer="adam", loss="mse")

    print("Colorizing...")
    result, colorized_only = colorize(image_path, model)

    cv2.imwrite("output_comparison.jpg", result)
    cv2.imwrite("output_colorized.jpg", colorized_only)
    print("Saved 'output_comparison.jpg' (grayscale | colorized) and 'output_colorized.jpg'")

    # Try to also show a window (works locally, not on headless servers/Colab)
    try:
        cv2.imshow("Grayscale -> Colorized", result)
        cv2.waitKey(0)
    except cv2.error:
        print("(No display available — check the saved output files instead.)")


if __name__ == "__main__":
    main()
