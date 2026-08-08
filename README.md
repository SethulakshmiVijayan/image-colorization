# 🎨 AI Image Colorizer

A deep learning project that colorizes black-and-white images using a custom-trained
U-Net convolutional neural network, built with TensorFlow/Keras. No external pretrained
weights required — the model is trained entirely from scratch on your own image dataset.

Includes a web UI (built with Streamlit) so you can upload an image and see it
colorized in the browser.

## Demo

Upload a grayscale image → the app predicts color and shows a side-by-side comparison,
with a download button for the result.

## How It Works

The model operates in **Lab color space** instead of RGB:

- **L (Lightness)** channel = essentially the grayscale image → this is the model's input
- **a, b** channels = the color information → this is what the model learns to predict

A U-Net architecture (encoder-decoder with skip connections) takes the L channel and
predicts the a,b channels. The predicted a,b is merged back with the original L and
converted to RGB to produce the final colorized image.

To counter the common "washed-out/sepia" problem that plain MSE-trained colorizers
suffer from (the model hedges toward gray/brown to minimize average error across many
plausible colors), this project uses a **saturation-weighted loss** that gives extra
weight to more colorful pixels, pushing the model toward committing to vivid,
plausible colors instead of playing it safe.

## Project Structure

```
image-colorization/
├── app.py                    # Streamlit web UI
├── colorize.py                # CLI script: colorize a single image
├── train_colorizer_v2.py      # Training script (U-Net + saturation-weighted loss)
├── download_images.py         # Downloads free training images from Lorem Picsum
├── requirements.txt
├── .gitignore
├── images/                    # Training images (not tracked in git)
└── colorizer_model.keras      # Trained model (not tracked in git — see below)
```

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/image-colorization.git
cd image-colorization
```

**2. Create a virtual environment**
```bash
python -m venv venv
```
Activate it:
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### 1. Get training images

Either use your own folder of color photos, or download a free set automatically:
```bash
python download_images.py --count 400 --size 96
```
This saves images into an `images/` folder.

### 2. Train the model

```bash
python train_colorizer_v2.py
```
This trains a U-Net colorizer and saves `colorizer_model.keras` when done.
Training uses early stopping, so it will stop automatically once it stops improving.

**GPU note:** If you have an NVIDIA GPU, the script will detect and use it automatically
along with mixed-precision training for faster runs. Native Windows lost GPU support in
TensorFlow 2.11+ — use WSL2 for GPU acceleration on Windows, or train on CPU (slower).

### 3. Colorize an image (command line)

```bash
python colorize.py path/to/your/image.jpg
```
Outputs `output_comparison.jpg` (side-by-side) and `output_colorized.jpg`.

### 4. Or use the web UI

```bash
streamlit run app.py
```
Opens a browser tab where you can upload an image and see the colorized result live.

## Configuration

Key settings in `train_colorizer_v2.py`:

| Setting | Description | Default |
|---|---|---|
| `IMG_SIZE` | Resize resolution for training | 96 |
| `EPOCHS` | Max training epochs (early stopping may end sooner) | 40 |
| `BATCH_SIZE` | Training batch size | 16 |
| `OWN_IMAGES_DIR` | Folder of training images | `images` |

## Known Limitations

- **Result quality depends heavily on training data.** A small or generic dataset
  (e.g. random stock photos) will produce plausible-but-not-always-accurate colors,
  since the model can only learn color associations it has actually seen (e.g. it
  needs plant/nature photos to reliably learn "leaves are green").
- Low-resolution training data will limit output detail/sharpness.
- This is a regression-based approach (predicting exact colors), which is simpler
  than the classification-based approach used in some published colorization papers,
  but can still produce muted results with too little or too uniform training data.

## Deployment

This app is set up for deployment on
[Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repo to GitHub (make sure `colorizer_model.keras` is included —
   via Git LFS if it's large, since it's excluded by default in `.gitignore`)
2. Go to share.streamlit.io → New app → select this repo → set main file to `app.py`
3. Deploy

## License

This project is for educational/personal use. Training images downloaded via
`download_images.py` come from Lorem Picsum (Unsplash-sourced) — check licensing
before any commercial use.