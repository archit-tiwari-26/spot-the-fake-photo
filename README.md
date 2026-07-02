# Spot the Fake Photo

A lightweight, classical computer vision pipeline that classifies whether an image is a **real photo** of a physical scene or a **recapture** (a photo taken of a screen or printout). No deep learning — just engineered features + a small scikit-learn classifier.

## Why Classical CV?

- **Small dataset** (~100 images): Deep learning would massively overfit.
- **Speed**: Feature extraction + inference in <50ms on a laptop CPU.
- **Size**: Model is a few KB (vs hundreds of MB for a CNN).
- **Cost**: Runs on-device for free — no GPU needed.

## Setup

```bash
pip install -r requirements.txt
```

## Training Data

Drop your images into the `data/` folder:

```
data/
├── real/      # ~50 genuine photos of real scenes/objects
└── screen/    # ~50 photos taken OF a screen or printout showing a picture
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

## Train

```bash
python src/train.py
```

This will:
1. Extract features from all images in `data/`
2. Train and compare GradientBoosting vs LogisticRegression
3. Pick the better model and save it to `model.pkl`
4. Print validation metrics (accuracy, precision, recall, confusion matrix)

## Predict

```bash
python src/predict.py path/to/image.jpg
```

Prints a single float to stdout:
- `0.0` = confidently a real photo
- `1.0` = confidently a screen recapture

Latency is printed to stderr so it doesn't interfere with piping.

## Features Explained

| # | Feature Group | What It Captures | Why It Signals Recapture |
|---|---|---|---|
| 1 | **Moiré / FFT** | Periodic frequency patterns in the image | Photographing a pixel grid creates interference fringes at characteristic frequencies |
| 2 | **Blur / Sharpness** | Laplacian variance and mean | Screens behind glass show different focus characteristics than real 3D scenes |
| 3 | **Specular Highlights** | Ratio of near-white blown-out pixels | Screen glare and reflections create bright specular spots |
| 4 | **Edge / Bezel** | Long straight lines and edge density | Screen frames and printout edges create strong rectangular boundaries |
| 5 | **Color / Saturation** | HSV statistics and hue distribution | Screens have a narrower, more uniform color gamut than ambient-lit scenes |
| 6 | **Texture / LBP** | Local Binary Pattern histogram entropy | Screen sub-pixels create fine, repetitive micro-texture patterns |

## Live Demo

Open `demo/index.html` in a browser for a webcam-based moiré detection demo (FFT visualization in JavaScript — for demonstration only, not the official scoring path).

## License

MIT
