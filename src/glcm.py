"""Pure-NumPy Gray-Level Co-occurrence Matrix (GLCM) texture features."""

from __future__ import annotations

import numpy as np


def compute_glcm_features(
    gray_roi: np.ndarray,
    mask_roi: np.ndarray,
    levels: int = 16,
) -> dict[str, float]:
    """Compute symmetric, normalized GLCM texture descriptors inside a binary mask.

    Evaluates 4 orientations (0, 45, 90, 135 deg) at distance 1 using only pixel
    pairs where both endpoints fall inside ``mask_roi``.
    """
    if gray_roi.size == 0 or mask_roi.size == 0 or int(np.count_nonzero(mask_roi)) < 9:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_entropy": 0.0,
        }

    # Quantize intensities [0, 255] -> [0, levels - 1]
    quant = np.clip((gray_roi.astype(np.int32) * levels) // 256, 0, levels - 1)
    valid = mask_roi > 0

    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    glcm_total = np.zeros((levels, levels), dtype=np.float64)

    rows, cols = quant.shape
    for dy, dx in offsets:
        r0 = max(0, -dy)
        r1 = min(rows, rows - dy)
        c0 = max(0, -dx)
        c1 = min(cols, cols - dx)
        if r1 <= r0 or c1 <= c0:
            continue

        src_valid = valid[r0:r1, c0:c1]
        dst_valid = valid[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
        pair_mask = src_valid & dst_valid
        if not np.any(pair_mask):
            continue

        i_vals = quant[r0:r1, c0:c1][pair_mask]
        j_vals = quant[r0 + dy : r1 + dy, c0 + dx : c1 + dx][pair_mask]

        flat_idx = i_vals * levels + j_vals
        counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels)
        glcm_total += counts + counts.T  # Symmetric co-occurrence

    total_sum = glcm_total.sum()
    if total_sum <= 0:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_entropy": 0.0,
        }

    p = glcm_total / total_sum
    idx = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    diff = ii - jj

    contrast = float(np.sum((diff ** 2) * p))
    dissimilarity = float(np.sum(np.abs(diff) * p))
    homogeneity = float(np.sum(p / (1.0 + diff ** 2)))
    asm = float(np.sum(p ** 2))
    energy = float(np.sqrt(asm))

    mu_i = float(np.sum(ii * p))
    mu_j = float(np.sum(jj * p))
    std_i = float(np.sqrt(np.sum(((ii - mu_i) ** 2) * p)))
    std_j = float(np.sqrt(np.sum(((jj - mu_j) ** 2) * p)))
    if std_i > 1e-9 and std_j > 1e-9:
        correlation = float(np.sum(((ii - mu_i) * (jj - mu_j)) * p) / (std_i * std_j))
    else:
        correlation = 1.0

    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    return {
        "glcm_contrast": contrast,
        "glcm_dissimilarity": dissimilarity,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": correlation,
        "glcm_entropy": entropy,
    }
