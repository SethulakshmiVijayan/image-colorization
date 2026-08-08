"""
app.py
------
A simple web UI for the image colorizer, built with Streamlit.

Usage:
    streamlit run app.py

This will open a browser tab where you can upload an image and see
the colorized result. Requires 'colorizer_model.h5' (produced by
train_colorizer.py) to be in the same folder.
"""

import io
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from skimage.color import lab2rgb

MODEL_PATH = "colorizer_model.keras"  # must match the output of train_colorizer.py

st.set_page_config(page_title="Image Colorizer", page_icon="🎨", layout="centered")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer="adam", loss="mse")
    return model


def colorize(pil_img, model):
    # Get model's expected input size
    _, H, W, _ = model.input_shape

    # Convert to grayscale regardless of input
    gray_img = pil_img.convert("L").resize((W, H))
    gray_np = np.array(gray_img).astype("float32")

    # Normalize L channel same way as training
    L = gray_np / 255.0 * 100.0          # approx L in [0, 100]
    L_norm = L / 50.0 - 1.0
    L_input = L_norm.reshape(1, H, W, 1)

    # Predict ab channels
    ab_pred = model.predict(L_input, verbose=0)[0]
    ab_pred = ab_pred * 128.0

    # Reconstruct Lab -> RGB
    lab_out = np.zeros((H, W, 3), dtype="float32")
    lab_out[:, :, 0] = L
    lab_out[:, :, 1:] = ab_pred

    rgb_out = lab2rgb(lab_out)
    rgb_out = np.clip(rgb_out * 255, 0, 255).astype("uint8")

    colorized_img = Image.fromarray(rgb_out)
    gray_display = gray_img.convert("RGB")

    return gray_display, colorized_img


def main():
    st.title("🎨 AI Image Colorizer")
    st.write("Upload a black-and-white (or any) image and see it colorized by your trained model.")

    try:
        model = load_model()
    except Exception as e:
        st.error(
            f"Couldn't load '{MODEL_PATH}'. Make sure you've run "
            f"`python train_colorizer.py` first and that the .h5 file "
            f"is in this folder.\n\nError: {e}"
        )
        return

    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        pil_img = Image.open(io.BytesIO(uploaded_file.read()))

        with st.spinner("Colorizing..."):
            gray_display, colorized_img = colorize(pil_img, model)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Grayscale")
            st.image(gray_display, use_container_width=True)
        with col2:
            st.subheader("Colorized")
            st.image(colorized_img, use_container_width=True)

        # Download button for the result
        buf = io.BytesIO()
        colorized_img.save(buf, format="PNG")
        st.download_button(
            "Download colorized image",
            data=buf.getvalue(),
            file_name="colorized.png",
            mime="image/png",
        )
    else:
        st.info("Upload an image above to get started.")


if __name__ == "__main__":
    main()
