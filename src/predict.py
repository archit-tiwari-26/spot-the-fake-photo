#!/usr/bin/env python3
"""Predict whether an image is a real photo or a screen recapture.

Usage:
    python predict.py path/to/image.jpg

Prints the screen-recapture probability (float, 4 d.p.) to stdout.
Prints latency and diagnostics to stderr.
"""

import os
import sys
import time

import joblib
import numpy as np

# ---------------------------------------------------------------------------
# Resolve paths relative to THIS script.
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model.pkl")

# Allow importing features.py from the same directory
sys.path.insert(0, SCRIPT_DIR)
from features import extract_features  # noqa: E402


def main() -> None:
    # --- Argument parsing ----------------------------------------------------
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    # --- Validate image file -------------------------------------------------
    if not os.path.isfile(image_path):
        print(f"ERROR: file not found or not readable: {image_path}", file=sys.stderr)
        sys.exit(1)

    # --- Load model ----------------------------------------------------------
    if not os.path.isfile(MODEL_PATH):
        print(
            f"ERROR: model not found at {MODEL_PATH}. Run train.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        bundle    = joblib.load(MODEL_PATH)
        model     = bundle["model"]
        threshold = bundle.get("threshold", 0.5)   # tuned threshold from train.py
    except Exception as exc:
        print(f"ERROR: failed to load model: {exc}", file=sys.stderr)
        sys.exit(1)

    # --- Extract features & predict ------------------------------------------
    try:
        t0 = time.perf_counter()
        features = extract_features(image_path)

        # model is a sklearn Pipeline (scaler baked in) — pass raw features
        proba      = model.predict_proba(features.reshape(1, -1))[0]
        score      = float(proba[1])          # probability of screen recapture
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        print(f"ERROR: prediction failed: {exc}", file=sys.stderr)
        sys.exit(1)

    # --- Output --------------------------------------------------------------
    # stdout: raw probability score (0 = real, 1 = screen)
    print(f"{score:.4f}")
    # stderr: latency + tuned threshold (doesn't interfere with piping)
    print(f"Latency: {elapsed_ms:.1f} ms  |  threshold: {threshold:.2f}  |  "
          f"verdict: {'SCREEN' if score >= threshold else 'REAL'}", file=sys.stderr)


if __name__ == "__main__":
    main()
