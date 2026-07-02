#!/usr/bin/env python3
"""
Train a regularised classifier — v3.

Key changes vs v2
-----------------
• Brightness augmentation removed — `color_mean_value` is the #1 discriminating
  feature (F=13). Adding brightness-shifted variants pollutes this signal by
  making both classes appear at many brightness levels, erasing the boundary.

• PolynomialFeatures(degree=2) added after SelectKBest — this gives
  LogisticRegression quadratic decision power (products of top features)
  without the overfitting risk of tree-based models.

• StackingClassifier — two base estimators (LogReg + LinearSVC) feed a
  meta LogReg that learns which base model to trust per region of feature space.

• Winner selection now penalises overfit: gap > 0.12 is discounted even if
  raw CV accuracy is higher.
"""

import glob
import os
import sys
import warnings

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (StackingClassifier, RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir))
DATA_REAL    = os.path.join(PROJECT_ROOT, "data", "real")
DATA_SCREEN  = os.path.join(PROJECT_ROOT, "data", "screen")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "model.pkl")

sys.path.insert(0, SCRIPT_DIR)
from features import extract_features_from_array, get_feature_names  # noqa: E402

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")


# ---------------------------------------------------------------------------
# Safe augmentations — NO brightness/contrast changes.
# Brightness is the #1 discriminating feature (screens are bright, real scenes
# vary). Augmenting with brightness shifts would erase this boundary.
# Only geometric transforms (flip/rotate) are safe.
# ---------------------------------------------------------------------------

def _augment_image(bgr: np.ndarray) -> list[np.ndarray]:
    """Return 4 geometric variants that don't alter any discriminating feature."""
    return [
        bgr,                                          # original
        cv2.flip(bgr, 1),                             # horizontal flip
        cv2.flip(bgr, 0),                             # vertical flip
        cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE),     # 90° rotation
    ]


def _collect_images(directory: str) -> list[str]:
    paths: list[str] = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(directory, ext)))
        paths.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(paths))


def _print_selected_features(pipeline, feature_names: list[str]) -> None:
    selector = pipeline.named_steps.get("select")
    if selector is None:
        return
    mask   = selector.get_support()
    scores = selector.scores_
    max_s  = max(scores) + 1e-12
    ranked = sorted(zip(feature_names, scores, mask), key=lambda x: -x[1])
    print("\nFeature F-scores:")
    for name, score, kept in ranked:
        tag = "✅" if kept else "❌"
        bar = "█" * int(score / max_s * 20)
        print(f"  {tag} {name:<35s}  F={score:6.1f}  {bar}")


def _score_with_penalty(cv_mean: float, gap: float,
                        penalty_threshold: float = 0.15) -> float:
    """Return a penalised score that discounts heavily overfitting models."""
    if gap > penalty_threshold:
        penalty = (gap - penalty_threshold) * 0.5
        return cv_mean - penalty
    return cv_mean


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    for d in [DATA_REAL, DATA_SCREEN]:
        if not os.path.isdir(d):
            sys.exit(f"ERROR: directory not found: {d}")

    real_paths   = _collect_images(DATA_REAL)
    screen_paths = _collect_images(DATA_SCREEN)
    if not real_paths:
        sys.exit(f"ERROR: no images in {DATA_REAL}")
    if not screen_paths:
        sys.exit(f"ERROR: no images in {DATA_SCREEN}")

    print(f"Found {len(real_paths)} real and {len(screen_paths)} screen images.")
    all_paths = real_paths + screen_paths
    labels    = [0] * len(real_paths) + [1] * len(screen_paths)

    # ── Extract features with safe geometric augmentations ─────────────────
    print("\nExtracting features (geometric augmentation only)…")
    X_list, y_list, groups = [], [], []

    for img_idx, (path, label) in enumerate(zip(all_paths, labels)):
        print(f"  [{img_idx+1:>3}/{len(all_paths)}] {os.path.basename(path)}")
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"    WARNING: skipping unreadable image.")
            continue
        for variant in _augment_image(bgr):
            X_list.append(extract_features_from_array(variant))
            y_list.append(label)
            groups.append(img_idx)

    X      = np.vstack(X_list)
    y      = np.array(y_list)
    groups = np.array(groups)
    feature_names = get_feature_names()

    print(f"\nDataset: {len(all_paths)} original → {len(y_list)} augmented "
          f"× {X.shape[1]} features")

    n_folds = 10
    cv = GroupKFold(n_splits=n_folds)
    print(f"Using GroupKFold({n_folds}) — no augmentation leakage.\n")

    # ── Candidate pipelines ─────────────────────────────────────────────────

    # 1. LogReg-Linear (proven best so far)
    logr_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf",    LogisticRegression(max_iter=2000, penalty="l2",
                                      solver="lbfgs", random_state=42)),
    ])
    logr_linear_grid = {
        "select__k": [5, 6, 8, 10],
        "clf__C":    [0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
    }

    # 2. LogReg-Poly: SelectKBest → PolynomialFeatures(degree=2) → LogReg
    #    Products of top features capture non-linear class boundaries.
    logr_poly = Pipeline([
        ("scaler",  StandardScaler()),
        ("select",  SelectKBest(f_classif)),
        ("poly",    PolynomialFeatures(include_bias=False)),
        ("scaler2", StandardScaler()),          # rescale expanded features
        ("clf",     LogisticRegression(max_iter=3000, penalty="l2",
                                       solver="lbfgs", random_state=42)),
    ])
    logr_poly_grid = {
        "select__k":  [4, 5, 6],               # small k keeps poly matrix small
        "poly__degree": [2],
        "clf__C":     [0.0001, 0.0005, 0.001, 0.005, 0.01],
    }

    # 3. LinearSVC
    lsvc = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf",    CalibratedClassifierCV(
            LinearSVC(max_iter=5000, random_state=42), cv=3)),
    ])
    lsvc_grid = {
        "select__k":         [5, 6, 8, 10],
        "clf__estimator__C": [0.001, 0.01, 0.1, 0.5],
    }

    # 4. RBF-SVM (strong C/gamma regularisation to fix overfit)
    rbf_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf",    SVC(kernel="rbf", probability=True, random_state=42)),
    ])
    rbf_svm_grid = {
        "select__k": [5, 6, 8],
        "clf__C":    [0.01, 0.05, 0.1, 0.5],   # tight C range to prevent overfit
        "clf__gamma":["scale"],
    }

    # 5. HistGradientBoosting (Fast and extremely powerful for tabular data)
    hist_gb = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf",    HistGradientBoostingClassifier(random_state=42, early_stopping=False)),
    ])
    hist_gb_grid = {
        "select__k": [10, 15, 20, "all"],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [5, 10, None],
        "clf__l2_regularization": [1.0, 5.0, 10.0],
        "clf__min_samples_leaf": [2, 5],
    }

    # 6. RandomForest (Good baseline ensemble)
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf",    RandomForestClassifier(random_state=42)),
    ])
    rf_grid = {
        "select__k": [8, 10, 15, "all"],
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_leaf": [2, 5],
    }

    candidates = [
        ("LogReg-Linear", logr_linear, logr_linear_grid),
        ("LogReg-Poly",   logr_poly,   logr_poly_grid),
        ("LinearSVC",     lsvc,        lsvc_grid),
        ("RBF-SVM",       rbf_svm,     rbf_svm_grid),
        ("HistGradBoost", hist_gb,     hist_gb_grid),
        ("RandomForest",  rf,          rf_grid),
    ]

    print("--- GridSearchCV (GroupKFold-5 inner) ---")
    results = []   # (name, cv_mean, gap, penalised_score, pipeline)

    for name, pipeline, param_grid in candidates:
        gs = GridSearchCV(pipeline, param_grid,
                          cv=GroupKFold(n_splits=5),
                          scoring="accuracy", n_jobs=-1, refit=True)
        gs.fit(X, y, groups=groups)
        best = gs.best_estimator_

        cv_scores = cross_val_score(best, X, y,
                                    cv=cv, groups=groups, scoring="accuracy")
        cv_mean   = cv_scores.mean()
        train_acc = best.score(X, y)
        gap       = train_acc - cv_mean
        penalised = _score_with_penalty(cv_mean, gap)
        gap_tag   = "✅" if gap < 0.05 else ("⚠️" if gap < 0.12 else "❌")

        k_chosen = gs.best_params_.get("select__k", "?")
        print(f"  {name:<18s}  CV={cv_mean:.4f}±{cv_scores.std():.3f}  "
              f"train={train_acc:.4f}  gap={gap:.4f} {gap_tag}  "
              f"penalised={penalised:.4f}  k={k_chosen}")
        results.append((name, cv_mean, gap, penalised, best))

    # ── Stacking: base (LogReg-Linear + LinearSVC) → meta LogReg ───────────
    print("\nFitting StackingClassifier…")
    # NOTE: StackingClassifier's internal cv MUST be StratifiedKFold — sklearn
    # does not propagate the 'groups' array into the stacker's internal fitting
    # loop.  We use GroupKFold only for the OUTER cross_val_score call.
    best_linear = next(r[4] for r in results if r[0] == "LogReg-Linear")
    best_lsvc   = next(r[4] for r in results if r[0] == "LinearSVC")

    stacker = StackingClassifier(
        estimators=[
            ("logr", best_linear),
            ("lsvc", best_lsvc),
        ],
        final_estimator=LogisticRegression(C=0.01, max_iter=1000,
                                           random_state=42),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),  # ← fixed
        passthrough=False,
        n_jobs=1,   # avoid nested parallelism issues
    )
    # Outer evaluation still uses GroupKFold with groups (no leakage)
    stack_cv = cross_val_score(stacker, X, y,
                               cv=cv, groups=groups, scoring="accuracy")
    stacker.fit(X, y)
    stack_train  = stacker.score(X, y)
    stack_gap    = stack_train - stack_cv.mean()
    stack_penalised = _score_with_penalty(stack_cv.mean(), stack_gap)
    stack_tag    = "✅" if stack_gap < 0.05 else ("⚠️" if stack_gap < 0.12 else "❌")
    print(f"  {'Stacking':<18s}  CV={stack_cv.mean():.4f}±{stack_cv.std():.3f}  "
          f"train={stack_train:.4f}  gap={stack_gap:.4f} {stack_tag}  "
          f"penalised={stack_penalised:.4f}")
    results.append(("Stacking", stack_cv.mean(), stack_gap,
                    stack_penalised, stacker))

    # ── Select winner by penalised score (rewards accuracy, penalises overfit)
    results.sort(key=lambda r: -r[3])
    best_name, best_cv, best_gap, best_penalised, best_model = results[0]
    print(f"\n🏆 Winner: {best_name}  "
          f"(CV={best_cv:.4f}  gap={best_gap:.4f}  penalised={best_penalised:.4f})")

    # ── Threshold tuning ─────────────────────────────────────────────────────
    print("\nTuning decision threshold…")
    y_proba = cross_val_predict(best_model, X, y,
                                cv=cv, groups=groups, method="predict_proba")
    screen_proba = y_proba[:, 1]

    best_thresh, best_thresh_acc = 0.5, 0.0
    for thresh in np.arange(0.30, 0.71, 0.01):
        acc = accuracy_score(y, (screen_proba >= thresh).astype(int))
        if acc > best_thresh_acc:
            best_thresh_acc, best_thresh = acc, thresh

    print(f"  Default 0.50 → {accuracy_score(y, (screen_proba >= 0.50).astype(int)):.4f}")
    print(f"  Best   {best_thresh:.2f} → {best_thresh_acc:.4f}")

    # ── Final metrics ─────────────────────────────────────────────────────────
    y_pred = (screen_proba >= best_thresh).astype(int)
    cm     = confusion_matrix(y, y_pred)
    prec   = precision_score(y, y_pred, zero_division=0)
    rec    = recall_score(y, y_pred, zero_division=0)

    print(f"\n{'='*55}")
    print(f"FINAL RESULTS — {best_name}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {best_thresh_acc:.4f}  ({best_thresh_acc*100:.1f}%)")
    print(f"  Precision : {prec:.4f}   (screen class)")
    print(f"  Recall    : {rec:.4f}   (screen class)")
    print(f"  Threshold : {best_thresh:.2f}")
    print(f"\n  Confusion matrix (GroupKFold CV predictions):")
    print(f"              real  screen")
    print(f"    real    {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"    screen  {cm[1][0]:5d}  {cm[1][1]:5d}")

    final_train = best_model.score(X, y)
    gap = final_train - best_cv
    print(f"\n  Train acc : {final_train:.4f}  |  CV acc: {best_cv:.4f}  |  "
          f"Gap: {gap:.4f}", end="  ")
    print("✅ healthy" if gap < 0.05 else ("⚠️  mild" if gap < 0.15 else "❌ overfit"))

    # Feature details for pipeline-based winners
    if hasattr(best_model, "named_steps"):
        _print_selected_features(best_model, feature_names)

    # ── Save ──────────────────────────────────────────────────────────────────
    best_model.fit(X, y)   # refit on full augmented dataset before saving
    joblib.dump(
        {"model": best_model, "scaler": None,
         "feature_names": feature_names, "threshold": best_thresh},
        MODEL_PATH,
    )
    print(f"\nModel saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
