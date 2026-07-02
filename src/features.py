#!/usr/bin/env python3
"""
Feature extraction module for screen-recapture detection.

Computes a fixed-length (35-dimensional) numeric feature vector from an image
using only classical computer vision techniques (OpenCV, numpy, scipy).
No deep learning is used.

Feature groups
--------------
1.  Moiré / FFT      (4)  – periodic pixel-grid interference in freq domain
2.  Blur / sharpness (2)  – focus characteristics differ for screen vs scene
3.  Specular glare   (2)  – blown-out pixels from screen reflections
4.  Edge / bezel     (3)  – strong rectangular borders from screen frames
5.  Color / gamut    (4)  – HSV statistics; screens have a distinct gamut
6.  Texture / LBP    (3)  – Local Binary Pattern entropy of pixel micro-texture
7.  Sensor noise     (1)  – real cameras add grain; screens are noiseless
8.  JPEG DCT blocks  (1)  – double-JPEG compression creates 8×8 block grid
9.  Chromatic aber.  (1)  – real lenses show colour fringing; screens do not
10. GLCM texture     (5)  – Gray-Level Co-occurrence Matrix: richer than LBP
11. Gabor Filters    (8)  – Multi-orientation texture frequencies
12. ORB Density      (1)  – Distribution of keypoints/corners in image
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. Moiré / frequency-domain features (4)
# ---------------------------------------------------------------------------

def _moire_features(gray: np.ndarray) -> np.ndarray:
    """Capture periodic interference patterns (moiré) from a pixel grid.

    When a camera photographs a screen, the camera sensor grid and the screen
    pixel grid interact to produce periodic artefacts at characteristic radii
    in the FFT magnitude spectrum. Measures:
      • mid+high energy ratio  – screens shift energy away from DC.
      • peak magnitude (mid)   – moiré creates sharp spectral spikes.
      • annular ring score     – moiré concentrates energy in thin rings.
      • spectral flatness      – moiré spectra are spiky; natural scenes flat.
    """
    img = cv2.resize(gray, (512, 512))
    f_shift = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    magnitude = np.abs(f_shift)

    rows, cols = magnitude.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)
    max_radius = np.sqrt(crow ** 2 + ccol ** 2)

    low_mask  = dist <= 0.10 * max_radius
    mid_mask  = (dist > 0.10 * max_radius) & (dist <= 0.40 * max_radius)
    high_mask = dist > 0.40 * max_radius

    energy_low   = np.sum(magnitude[low_mask]  ** 2)
    energy_mid   = np.sum(magnitude[mid_mask]  ** 2)
    energy_high  = np.sum(magnitude[high_mask] ** 2)
    energy_total = energy_low + energy_mid + energy_high + 1e-12

    mid_high_ratio = (energy_mid + energy_high) / energy_total

    mid_values = magnitude[mid_mask]
    peak_mid = float(np.max(mid_values)) if mid_values.size > 0 else 0.0

    n_rings = 10
    ring_energies = np.zeros(n_rings)
    for i in range(n_rings):
        r_inner = (0.10 + 0.03 * i) * max_radius
        r_outer = (0.10 + 0.03 * (i + 1)) * max_radius
        ring_mask = (dist > r_inner) & (dist <= r_outer)
        ring_energies[i] = np.sum(magnitude[ring_mask] ** 2)
    moire_score = float(np.max(ring_energies)) / (ring_energies.sum() + 1e-12)

    mid_vals = mid_values[mid_values > 0]
    if mid_vals.size > 1:
        spectral_flatness = float(
            np.exp(np.mean(np.log(mid_vals + 1e-12))) / (np.mean(mid_vals) + 1e-12)
        )
    else:
        spectral_flatness = 1.0

    return np.array([mid_high_ratio, peak_mid, moire_score, spectral_flatness],
                    dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Blur / sharpness features (2)
# ---------------------------------------------------------------------------

def _blur_features(gray: np.ndarray) -> np.ndarray:
    """Measure image sharpness via the Laplacian.

    Screens photographed through glass/at angle show different blur than
    real 3-D scenes:
      • Variance of Laplacian  – classic focus measure (high = sharp).
      • Mean absolute Laplacian – outlier-robust complement.
    """
    img = cv2.resize(gray, (512, 512))
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    return np.array([float(np.var(laplacian)),
                     float(np.mean(np.abs(laplacian)))], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Specular highlight ratio (2)
# ---------------------------------------------------------------------------

def _specular_features(gray: np.ndarray) -> np.ndarray:
    """Detect blown-out pixels caused by screen glare.

    Glossy screens produce specular reflections that saturate pixel values:
      • Fraction of pixels ≥ 250 (hard glare core).
      • Fraction of pixels ≥ 240 (soft glare / halo).
    """
    total = gray.size + 1e-12
    return np.array([float(np.sum(gray >= 250)) / total,
                     float(np.sum(gray >= 240)) / total], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Edge / bezel detection features (3)
# ---------------------------------------------------------------------------

def _edge_features(gray: np.ndarray) -> np.ndarray:
    """Detect linear edges typical of screen frames and printout borders.

    Recaptures almost always include the rectangular bezel of a display.
    Canny + Hough lines quantify:
      • Count of long lines (length > 100 px in 512×512).
      • Fraction near-horizontal or near-vertical (H/V).
      • Overall edge density from Canny.
    """
    img = cv2.resize(gray, (512, 512))
    edges = cv2.Canny(img, 50, 150)
    edge_density = float(np.sum(edges > 0)) / (edges.size + 1e-12)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=100, maxLineGap=10)

    if lines is None or len(lines) == 0:
        return np.array([0.0, 0.0, edge_density], dtype=np.float64)

    n_long = len(lines)
    n_hv = sum(
        1 for line in lines
        if (lambda a: a < 15 or a > 75)(
            np.degrees(np.arctan2(abs(line.flatten()[3] - line.flatten()[1]),
                                   abs(line.flatten()[2] - line.flatten()[0]) + 1e-12))
        )
    )
    return np.array([float(n_long), n_hv / (n_long + 1e-12), edge_density],
                    dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Colour / saturation statistics (4)
# ---------------------------------------------------------------------------

def _color_features(bgr: np.ndarray) -> np.ndarray:
    """Characterise the colour gamut via HSV statistics.

    Screens have a uniform backlight and constrained gamut, visible in:
      • Mean and std of saturation channel.
      • Mean brightness (value channel).
      • Hue entropy — diversity of hue angles in image.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    hue_hist, _ = np.histogram(h, bins=36, range=(0, 180))
    hue_hist = hue_hist.astype(np.float64) / (hue_hist.sum() + 1e-12)
    hue_hist = hue_hist[hue_hist > 0]
    hue_entropy = float(-np.sum(hue_hist * np.log2(hue_hist)))

    return np.array([float(np.mean(s)), float(np.std(s)),
                     float(np.mean(v)), hue_entropy], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. Texture uniformity via LBP (3)
# ---------------------------------------------------------------------------

def _lbp_features(gray: np.ndarray) -> np.ndarray:
    """Quantify fine micro-texture using Local Binary Patterns.

    Screen sub-pixel grids create highly regular repetitive micro-texture
    absent in natural photographs. LBP histogram statistics capture this:
      • Histogram entropy    – low for uniform/repetitive textures.
      • Peak-bin ratio       – dominance of most common LBP code.
      • Significant bin count – number of bins with > 1% of pixels.
    """
    img = cv2.resize(gray, (256, 256))
    h, w = img.shape
    img = img.astype(np.int16)

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1,   1), (1,  0), (1, -1), (0, -1)]
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    centre = img[1:-1, 1:-1]
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = img[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        lbp |= ((neighbour >= centre).astype(np.uint8) << bit)

    hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
    hist  = hist.astype(np.float64)
    total = hist.sum() + 1e-12
    prob  = hist / total
    prob_nz = prob[prob > 0]

    return np.array([
        float(-np.sum(prob_nz * np.log2(prob_nz))),  # entropy
        float(np.max(hist)) / total,                  # peak ratio
        float(np.sum(hist > 0.01 * total)),           # sig bins
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 7. Sensor noise level (1)
# ---------------------------------------------------------------------------

def _noise_features(gray: np.ndarray) -> np.ndarray:
    """Estimate high-frequency random noise (sensor grain).

    Real camera sensors add photon shot noise — subtle random grain across
    the image. Screens are digitally rendered and essentially noiseless.
    We isolate noise by subtracting a Gaussian-blurred version and measuring
    the residual std: high → real photo grain; low → digital screen.
    """
    img = cv2.resize(gray, (256, 256)).astype(np.float64)
    blurred = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float64)
    return np.array([float(np.std(img - blurred))], dtype=np.float64)


# ---------------------------------------------------------------------------
# 8. JPEG / DCT block artifact score (1)
# ---------------------------------------------------------------------------

def _dct_block_features(gray: np.ndarray) -> np.ndarray:
    """Detect 8×8 JPEG block-boundary artifacts from double compression.

    Photographing a JPEG-compressed screen causes double JPEG compression,
    which reinforces 8×8 block boundaries. We measure the ratio of mean
    absolute difference at block-boundary columns/rows vs non-boundary ones.
    A high ratio indicates strong block structure → likely recapture.
    """
    img = cv2.resize(gray, (256, 256)).astype(np.float32)

    h_block, h_non, v_block, v_non = [], [], [], []
    for c in range(1, 256):
        d = float(np.mean(np.abs(img[:, c] - img[:, c - 1])))
        (h_block if c % 8 == 0 else h_non).append(d)
    for r in range(1, 256):
        d = float(np.mean(np.abs(img[r, :] - img[r - 1, :])))
        (v_block if r % 8 == 0 else v_non).append(d)

    mean_block = np.mean(h_block + v_block)
    mean_non   = np.mean(h_non   + v_non)
    return np.array([float(mean_block / (mean_non + 1e-12))], dtype=np.float64)


# ---------------------------------------------------------------------------
# 9. Chromatic aberration (1)
# ---------------------------------------------------------------------------

def _chromatic_aberration_features(bgr: np.ndarray) -> np.ndarray:
    """Measure colour fringing (chromatic aberration) at high-contrast edges.

    Real camera lenses focus R, G, B at slightly different points, producing
    colour fringes along sharp edges. Screen recaptures lack this lens
    aberration. We measure mean channel-std at Canny edge pixels — higher
    std means more colour fringing → real photo.
    """
    small = cv2.resize(bgr, (256, 256))
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    mask  = edges > 0
    if mask.sum() < 10:
        return np.array([0.0], dtype=np.float64)

    channels = np.stack([small[:, :, c].astype(np.float64)[mask]
                         for c in range(3)], axis=1)
    return np.array([float(np.mean(np.std(channels, axis=1)))], dtype=np.float64)


# ---------------------------------------------------------------------------
# 10. GLCM texture features (5)  ← NEW
# ---------------------------------------------------------------------------

def _glcm_features(gray: np.ndarray) -> np.ndarray:
    """Gray-Level Co-occurrence Matrix (GLCM) texture descriptors.

    GLCM captures second-order spatial statistics: how often pairs of pixel
    intensities co-occur at a given offset. It is much richer than LBP for
    discriminating fine regular textures (screen pixel grids) from the
    irregular textures of natural photographs.

    We compute GLCM at horizontal (0°) and vertical (90°) offsets, average
    them for rotation invariance, then extract five Haralick properties:
      • Contrast        – local intensity variation (high for natural textures).
      • Dissimilarity   – similar to contrast but linear, not squared.
      • Homogeneity     – how close values are to the GLCM diagonal.
      • Energy (ASM)    – uniformity; high for repetitive textures (screens).
      • Correlation     – linear dependency between pixel pairs.
    """
    img = cv2.resize(gray, (128, 128))
    levels = 16
    # Quantize to [0, levels-1]
    img_q = (img.astype(np.float32) / 256.0 * levels).astype(np.int32).clip(0, levels - 1)

    glcm = np.zeros((levels, levels), dtype=np.float64)

    # Horizontal pairs (offset 1,0)
    r = img_q[:, :-1].ravel()
    c = img_q[:, 1:].ravel()
    np.add.at(glcm, (r, c), 1)
    np.add.at(glcm, (c, r), 1)   # symmetric

    # Vertical pairs (offset 0,1)
    r = img_q[:-1, :].ravel()
    c = img_q[1:, :].ravel()
    np.add.at(glcm, (r, c), 1)
    np.add.at(glcm, (c, r), 1)

    glcm /= glcm.sum() + 1e-12   # normalise to probabilities

    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
    diff = i_idx - j_idx

    contrast      = float(np.sum(glcm * diff ** 2))
    dissimilarity = float(np.sum(glcm * np.abs(diff)))
    homogeneity   = float(np.sum(glcm / (1.0 + diff ** 2)))
    energy        = float(np.sqrt(np.sum(glcm ** 2)))

    mu_i = float(np.sum(i_idx * glcm))
    mu_j = float(np.sum(j_idx * glcm))
    sig_i = float(np.sqrt(np.sum(glcm * (i_idx - mu_i) ** 2)))
    sig_j = float(np.sqrt(np.sum(glcm * (j_idx - mu_j) ** 2)))
    if sig_i < 1e-10 or sig_j < 1e-10:
        correlation = 0.0
    else:
        correlation = float(
            np.sum(glcm * (i_idx - mu_i) * (j_idx - mu_j)) / (sig_i * sig_j)
        )

    return np.array([contrast, dissimilarity, homogeneity, energy, correlation],
                    dtype=np.float64)


# ---------------------------------------------------------------------------
# 11. Gabor Filter Banks (8)
# ---------------------------------------------------------------------------

def _gabor_features(gray: np.ndarray) -> np.ndarray:
    """Extract texture features using Gabor filter banks at multiple orientations.
    
    This captures specific spatial frequencies (like the sub-pixel grid) better
    than GLCM or LBP, and is more robust to compression.
    """
    img = cv2.resize(gray, (128, 128))
    features = []
    sigma = 3.0
    lamda = np.pi / 4.0
    gamma = 0.5
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        kernel = cv2.getGaborKernel((9, 9), sigma, theta, lamda, gamma, 0, ktype=cv2.CV_32F)
        filtered = cv2.filter2D(img, cv2.CV_32F, kernel)
        features.append(float(np.mean(filtered)))
        features.append(float(np.var(filtered)))
    return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# 12. ORB Keypoint Density (1)
# ---------------------------------------------------------------------------

def _orb_features(gray: np.ndarray) -> np.ndarray:
    """Measure the density of ORB keypoints.
    
    Natural scenes typically have highly distributed corners and keypoints
    (leaves, textures, 3D edges). Screens are relatively flat and predictable.
    """
    img = cv2.resize(gray, (256, 256))
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints = orb.detect(img, None)
    density = len(keypoints) / (img.shape[0] * img.shape[1] + 1e-12)
    return np.array([float(density)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_FEATURE_NAMES: list[str] = [
    # Moiré / frequency (4)
    "moire_mid_high_energy_ratio",
    "moire_peak_mid_magnitude",
    "moire_annular_ring_score",
    "moire_spectral_flatness",
    # Blur / sharpness (2)
    "blur_laplacian_variance",
    "blur_laplacian_mean_abs",
    # Specular highlights (2)
    "specular_pct_ge_250",
    "specular_pct_ge_240",
    # Edge / bezel (3)
    "edge_long_line_count",
    "edge_hv_fraction",
    "edge_density",
    # Colour / saturation (4)
    "color_mean_saturation",
    "color_std_saturation",
    "color_mean_value",
    "color_hue_entropy",
    # LBP texture (3)
    "lbp_entropy",
    "lbp_peak_bin_ratio",
    "lbp_significant_bins",
    # Sensor noise (1)
    "noise_std",
    # JPEG block artifacts (1)
    "dct_block_score",
    # Chromatic aberration (1)
    "chromatic_aberration",
    # GLCM texture (5)
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    # Gabor filters (8)
    "gabor_mean_0", "gabor_var_0",
    "gabor_mean_45", "gabor_var_45",
    "gabor_mean_90", "gabor_var_90",
    "gabor_mean_135", "gabor_var_135",
    # ORB Density (1)
    "orb_density",
]


def get_feature_names() -> list[str]:
    """Return human-readable names for each position in the feature vector."""
    return list(_FEATURE_NAMES)


def extract_features_from_array(bgr: np.ndarray) -> np.ndarray:
    """Extract the full 26-d feature vector from a BGR numpy array.

    Parameters
    ----------
    bgr : np.ndarray
        BGR image array as returned by cv2.imread.

    Returns
    -------
    np.ndarray
        1-D float64 array of shape (26,).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    features = np.concatenate([
        _moire_features(gray),                  # 4
        _blur_features(gray),                   # 2
        _specular_features(gray),               # 2
        _edge_features(gray),                   # 3
        _color_features(bgr),                   # 4
        _lbp_features(gray),                    # 3
        _noise_features(gray),                  # 1
        _dct_block_features(gray),              # 1
        _chromatic_aberration_features(bgr),    # 1
        _glcm_features(gray),                   # 5
        _gabor_features(gray),                  # 8
        _orb_features(gray),                    # 1
    ])
    assert features.shape == (35,), f"Expected 35 features, got {features.shape[0]}"
    return features


def extract_features(image_path: str) -> np.ndarray:
    """Load an image from *image_path* and return its 26-d feature vector.

    Raises
    ------
    ValueError
        If the file cannot be decoded as an image.
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    return extract_features_from_array(bgr)
