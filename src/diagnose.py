#!/usr/bin/env python3
"""
Overfitting diagnostics for spot-the-fake-photo.

Checks:
  1. Train accuracy vs 5-fold CV accuracy (gap = overfit signal)
  2. Per-fold CV scores (high std = unstable model)
  3. Learning curve (accuracy vs training set size)

Usage:
  python src/diagnose.py
"""

import glob
import os
import sys
import warnings

import joblib
import numpy as np
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, learning_curve
)
from sklearn.pipeline import clone

warnings.filterwarnings("ignore")

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir))
DATA_REAL    = os.path.join(PROJECT_ROOT, "data", "real")
DATA_SCREEN  = os.path.join(PROJECT_ROOT, "data", "screen")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "model.pkl")
IMAGE_EXTS   = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

sys.path.insert(0, SCRIPT_DIR)
from features import extract_features  # noqa: E402


def _collect_images(directory: str) -> list[str]:
    paths: list[str] = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(directory, ext)))
        paths.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(paths))


def main() -> None:
    # ── Load saved model ──────────────────────────────────────────────────────
    if not os.path.isfile(MODEL_PATH):
        sys.exit("ERROR: model.pkl not found. Run train.py first.")

    bundle   = joblib.load(MODEL_PATH)
    pipeline = bundle["model"]

    # ── Extract features ──────────────────────────────────────────────────────
    real_paths   = _collect_images(DATA_REAL)
    screen_paths = _collect_images(DATA_SCREEN)

    if not real_paths or not screen_paths:
        sys.exit("ERROR: no images found in data/real or data/screen.")

    print(f"Loading features from {len(real_paths)+len(screen_paths)} images…")
    all_paths = real_paths + screen_paths
    labels    = [0] * len(real_paths) + [1] * len(screen_paths)
    X_list    = []

    for i, path in enumerate(all_paths, 1):
        print(f"  [{i:>3}/{len(all_paths)}] {os.path.basename(path)}", end="\r")
        X_list.append(extract_features(path))

    X = np.vstack(X_list)
    y = np.array(labels)
    print(f"\nFeature matrix: {X.shape[0]} samples × {X.shape[1]} features")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── CHECK 1: Train accuracy vs CV accuracy ────────────────────────────────
    print("\n" + "="*55)
    print("CHECK 1 — Train accuracy vs 5-fold CV accuracy")
    print("="*55)

    fitted_pipeline = clone(pipeline).fit(X, y)   # fit on ALL data → train acc
    train_acc = fitted_pipeline.score(X, y)

    cv_scores = cross_val_score(clone(pipeline), X, y, cv=cv, scoring="accuracy")
    cv_mean   = cv_scores.mean()
    gap       = train_acc - cv_mean

    print(f"  Train accuracy (fit on all data) : {train_acc:.4f}")
    print(f"  Mean 5-fold CV accuracy          : {cv_mean:.4f}")
    print(f"  Gap (train − CV)                 : {gap:.4f}")

    if gap < 0.05:
        verdict = "✅  HEALTHY  — model generalises well, no significant overfitting."
    elif gap < 0.15:
        verdict = "⚠️  MILD OVERFIT — some gap; consider more training data."
    else:
        verdict = "❌  STRONG OVERFIT — model memorised training set."
    print(f"\n  Verdict: {verdict}")

    # ── CHECK 2: Per-fold scores ──────────────────────────────────────────────
    print("\n" + "="*55)
    print("CHECK 2 — Per-fold CV scores (consistency check)")
    print("="*55)

    for i, score in enumerate(cv_scores, 1):
        bar = "█" * int(score * 20)
        print(f"  Fold {i}: {score:.4f}  {bar}")

    std = cv_scores.std()
    print(f"\n  Std across folds: {std:.4f}")
    if std < 0.05:
        print("  ✅  Low variance — model is stable across folds.")
    elif std < 0.10:
        print("  ⚠️  Moderate variance — try more data or simpler model.")
    else:
        print("  ❌  High variance — model is very sensitive to which samples "
              "it trains on.\n      This usually means the dataset is too small "
              "or class distribution is uneven.")

    # ── CHECK 3: Learning curve ───────────────────────────────────────────────
    print("\n" + "="*55)
    print("CHECK 3 — Learning curve (accuracy vs training size)")
    print("="*55)
    print(f"  {'Samples':>8}  {'Train acc':>10}  {'Val acc':>9}  {'Gap':>6}  Status")
    print(f"  {'-'*8}  {'-'*10}  {'-'*9}  {'-'*6}  ------")

    n_points = min(8, len(y) - 2)
    train_sizes_frac = np.linspace(0.3, 1.0, n_points)

    tr_sizes, tr_scores, val_scores = learning_curve(
        clone(pipeline), X, y,
        cv=cv,
        scoring="accuracy",
        train_sizes=train_sizes_frac,
        n_jobs=-1,
    )

    for sz, tr, vl in zip(tr_sizes,
                           tr_scores.mean(axis=1),
                           val_scores.mean(axis=1)):
        g = tr - vl
        if g < 0.05:
            status = "✅ good"
        elif g < 0.15:
            status = "⚠️  mild overfit"
        else:
            status = "❌ overfit"
        print(f"  {sz:>8d}  {tr:>10.4f}  {vl:>9.4f}  {g:>6.4f}  {status}")

    # Trend interpretation
    last_val   = val_scores[-1].mean()
    first_val  = val_scores[0].mean()
    trend      = last_val - first_val
    last_gap   = tr_scores[-1].mean() - val_scores[-1].mean()

    print(f"\n  Val acc improved by {trend:+.4f} as training size grew.")
    if trend > 0.03 and last_gap > 0.08:
        print("  📈  More training data would likely still help.")
    elif last_gap < 0.05:
        print("  ✅  Curves have converged — adding data alone won't help much.")
        print("      Next step: engineer stronger features.")
    else:
        print("  ℹ️  Mixed signal — try both more data AND stronger features.")

    print("\n" + "="*55)
    print("SUMMARY")
    print("="*55)
    print(f"  Train acc : {train_acc:.4f}")
    print(f"  CV acc    : {cv_mean:.4f}  ±{std:.4f}")
    print(f"  Gap       : {gap:.4f}")
    print(f"\n  {verdict}")


if __name__ == "__main__":
    main()
