# Spot the Fake Photo — Technical Notes

## Approach

We use **classical computer vision feature engineering** paired with a **lightweight scikit-learn classifier** (GradientBoosting or LogisticRegression, whichever validates better).

**Why not deep learning?**
- The training set is tiny (~100 images). A CNN would memorize the training set and generalize poorly.
- Classical features are interpretable — we can explain *why* an image was flagged.
- The model is a few KB in size, loads instantly, and runs in <50ms per image on a phone CPU.
- No GPU or cloud inference required — it's free to run on-device.

## Feature Pipeline

We extract 17 numerical features per image spanning six signal families: moiré/FFT energy ratios (captures pixel-grid interference), Laplacian blur statistics (focus differences through glass), specular highlight ratios (screen glare), Hough line features (bezel/edge detection), HSV color statistics (gamut differences), and LBP texture entropy (sub-pixel micro-patterns). All features are standardized before classification.

## Accuracy

*(Fill in after running `python src/train.py` on your dataset)*

- Validation accuracy: **TBD%** (on 20% held-out stratified split)
- Precision (screen class): **TBD**
- Recall (screen class): **TBD**

With ~100 well-curated training images, expect **85–95%** accuracy depending on the diversity of screen types and lighting conditions.

## Latency

*(Fill in after running `python src/predict.py` on a sample image)*

- Feature extraction + inference: **~20–40ms** per image on a modern laptop CPU (Apple M-series / Intel i7)
- The bottleneck is FFT computation and image resizing; the classifier itself is <1ms.

## Cost at Scale

| Deployment | Cost per image | Notes |
|---|---|---|
| **On-device** | ~$0 | Runs on the user's CPU, no network call needed |
| **Cloud (small VM)** | ~$0.001 per 1000 images | Assuming a $0.05/hr CPU instance processing ~50 images/sec |
| **Cloud (1M images)** | ~$1.00 | Same VM, ~5.5 hours of compute |

Assumptions: AWS t3.micro or equivalent ($0.0104/hr), single-threaded, ~40ms per image.

## What I'd Improve With More Time

1. **More diverse training data**: Different screen types (LCD, OLED, e-ink), resolutions, viewing angles, and lighting conditions. Include printouts on different paper types.
2. **Threshold tuning**: Use precision-recall curve analysis to pick an optimal decision threshold depending on the use case — flag for human review (favor recall) vs auto-reject (favor precision).
3. **Feature ablation**: Measure each feature group's individual contribution to identify the strongest signals and drop redundant features.
4. **Adversarial robustness**: Test against anti-moiré screens, matte screen protectors, and high-res displays that might evade frequency-based detection.
5. **Periodic retraining**: Set up a pipeline to retrain against new cheating patterns as screen technology evolves.
6. **Ensemble with EXIF metadata**: Real photos have rich EXIF (lens info, GPS, exposure settings) that recaptures often lack or have inconsistent values.
