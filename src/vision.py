"""Computer vision pipeline for green coffee bean segmentation, watershed separation, and feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from src.config import CATEGORY_BGR, CATEGORY_DISPLAY, VisionParams
from src.glcm import compute_glcm_features


FEATURE_COLUMNS: list[str] = [
    "area_mm2",
    "major_axis_mm",
    "minor_axis_mm",
    "aspect_ratio",
    "circularity",
    "solidity",
    "extent",
    "area_ratio",
    "h_mean",
    "h_std",
    "s_mean",
    "s_std",
    "v_mean",
    "v_std",
    "dark_pixel_frac",
    "very_dark_frac",
    "stain_pixel_frac",
    "broca_hole_count",
    "broca_hole_area_frac",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_entropy",
]


@dataclass
class ScaleCalibration:
    """Scale calibration result converting pixels to millimeters."""

    px_per_mm: float
    detected: bool
    marker_box: tuple[int, int, int, int] | None
    marker_mask: np.ndarray | None
    method: str


@dataclass
class VisionPipelineResult:
    """Complete intermediate and final outputs of the vision pipeline."""

    original_bgr: np.ndarray
    otsu_mask: np.ndarray
    morph_mask: np.ndarray
    distance_map_vis: np.ndarray
    watershed_labels: np.ndarray
    watershed_vis: np.ndarray
    scale: ScaleCalibration
    grains_df: pd.DataFrame
    grain_contours: dict[int, np.ndarray]
    grain_boxes: dict[int, tuple[int, int, int, int]]


def _ensure_odd(val: int, minimum: int = 3) -> int:
    val = max(minimum, int(val))
    return val if val % 2 == 1 else val + 1


def detect_scale_marker(
    image_bgr: np.ndarray,
    reference_mm: float,
    default_px_per_mm: float,
    auto_detect: bool = True,
) -> ScaleCalibration:
    """Detect a blue/cyan calibration reference square in the capture scene.

    Returns pixel-to-millimeter scale and a mask so the reference object is
    excluded from coffee grain segmentation.
    """
    h, w = image_bgr.shape[:2]
    if not auto_detect or reference_mm <= 0:
        return ScaleCalibration(
            px_per_mm=float(default_px_per_mm),
            detected=False,
            marker_box=None,
            marker_mask=None,
            method="Manual / .env",
        )

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Distinct cyan-blue calibration square/badge (never overlaps green/brown/black coffee)
    blue_mask = cv2.inRange(hsv, np.array([92, 85, 70]), np.array([128, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_contour = None
    best_area = 0.0
    min_marker_area = max(400.0, 0.002 * h * w)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_marker_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_extent = area / float(max(1, bw * bh))
        ratio = min(bw, bh) / float(max(1, max(bw, bh)))
        if rect_extent > 0.72 and ratio > 0.72 and area > best_area:
            best_area = area
            best_contour = cnt

    if best_contour is None:
        return ScaleCalibration(
            px_per_mm=float(default_px_per_mm),
            detected=False,
            marker_box=None,
            marker_mask=None,
            method="Manual / .env (referencia no detectada)",
        )

    x, y, bw, bh = cv2.boundingRect(best_contour)
    side_px = 0.5 * (bw + bh)
    px_per_mm = float(side_px / reference_mm)

    marker_mask = np.zeros((h, w), dtype=np.uint8)
    pad = 4
    cv2.rectangle(
        marker_mask,
        (max(0, x - pad), max(0, y - pad)),
        (min(w - 1, x + bw + pad), min(h - 1, y + bh + pad)),
        255,
        thickness=-1,
    )

    return ScaleCalibration(
        px_per_mm=px_per_mm,
        detected=True,
        marker_box=(x, y, bw, bh),
        marker_mask=marker_mask,
        method=f"Referencia automatica ({reference_mm:.1f} mm)",
    )


def segment_grains(
    image_bgr: np.ndarray,
    params: VisionParams,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment coffee grains using Otsu thresholding and morphological open/close."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_k = _ensure_odd(params.gaussian_blur_kernel, 3)
    blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

    mode = params.background_mode.lower()
    if mode == "auto":
        border = np.concatenate([
            blurred[0, :],
            blurred[-1, :],
            blurred[:, 0],
            blurred[:, -1],
        ])
        mode = "claro" if float(np.median(border)) >= 130.0 else "oscuro"

    thresh_flag = cv2.THRESH_BINARY_INV if mode == "claro" else cv2.THRESH_BINARY
    _, otsu_mask = cv2.threshold(blurred, 0, 255, thresh_flag | cv2.THRESH_OTSU)

    if exclude_mask is not None:
        otsu_mask[exclude_mask > 0] = 0

    open_k = _ensure_odd(params.morph_open_kernel, 3)
    close_k = _ensure_odd(params.morph_close_kernel, 3)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

    morph = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, k_open, iterations=params.morph_iterations)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, k_close, iterations=params.morph_iterations)

    if exclude_mask is not None:
        morph[exclude_mask > 0] = 0

    return otsu_mask, morph


def separate_grains_watershed(
    image_bgr: np.ndarray,
    fg_mask: np.ndarray,
    params: VisionParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate touching grains with per-component distance transform and watershed."""
    h, w = fg_mask.shape[:2]
    if np.count_nonzero(fg_mask) == 0:
        empty_labels = np.zeros((h, w), dtype=np.int32)
        empty_vis = np.zeros((h, w, 3), dtype=np.uint8)
        return empty_labels, empty_vis, empty_vis.copy()

    # Distance transform on foreground mask
    dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (11, 11), 3.0)

    # Local maxima detection using 2D dilation window sized to suppress intra-grain ridge ripples
    # while still keeping touching grains separated
    peak_kernel_size = max(25, int(round(params.watershed_dist_ratio * 75)) | 1)
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_kernel_size, peak_kernel_size))
    local_max_map = cv2.dilate(dist_smooth, peak_kernel)

    # Process connected components independently so small broken grains are not dropped
    num_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    sure_fg = np.zeros((h, w), dtype=np.uint8)

    for comp_id in range(1, num_comp):
        area = int(comp_stats[comp_id, cv2.CC_STAT_AREA])
        if area < max(40, params.min_grain_area_px // 2):
            continue
        x, y, bw, bh, _ = comp_stats[comp_id]
        sub_mask = comp_labels[y : y + bh, x : x + bw] == comp_id
        sub_dist = dist_smooth[y : y + bh, x : x + bw]
        sub_lmax = local_max_map[y : y + bh, x : x + bw]
        comp_max = float(sub_dist[sub_mask].max()) if np.any(sub_mask) else 0.0
        if comp_max <= 1.0:
            continue

        # A peak is a sure seed if it is a strong local max or above component ratio threshold
        seed_thresh = max(2.2, params.watershed_dist_ratio * comp_max)
        peaks = sub_mask & (sub_dist >= seed_thresh) & (sub_dist >= sub_lmax - 1e-4)

        if not np.any(peaks):
            peaks = sub_mask & (sub_dist >= 0.55 * comp_max)

        # Slightly dilate pinpoint peaks so watershed seeds are cohesive markers
        seed_u8 = (peaks.astype(np.uint8)) * 255
        seed_u8 = cv2.dilate(seed_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        seed_u8[~sub_mask] = 0
        sure_fg[y : y + bh, x : x + bw] = cv2.bitwise_or(sure_fg[y : y + bh, x : x + bw], seed_u8)

    sure_bg = cv2.dilate(fg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    ws_markers = markers.copy()
    cv2.watershed(image_bgr, ws_markers)

    # Build clean integer grain label map (1..N; 0 = background/boundary)
    grain_labels = np.where(ws_markers > 1, ws_markers - 1, 0).astype(np.int32)
    grain_labels[fg_mask == 0] = 0

    # Distance map visualization (normalized JET colormap)
    dist_norm = cv2.normalize(dist_smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_vis = cv2.applyColorMap(dist_norm, cv2.COLORMAP_TURBO)
    dist_vis[fg_mask == 0] = (18, 22, 20)

    # Watershed region visualization
    ws_vis = image_bgr.copy()
    ws_vis[ws_markers == -1] = (0, 255, 255)  # Cyan/Yellow watershed boundaries

    return grain_labels, dist_vis, ws_vis


def _count_broca_holes(
    v_roi: np.ndarray,
    interior_mask: np.ndarray,
    max_spot_area: int,
) -> tuple[int, float]:
    """Detect small circular dark boreholes (broca) inside a grain interior."""
    interior_pixels = int(np.count_nonzero(interior_mask))
    if interior_pixels < 30:
        return 0, 0.0

    # Morphological black-hat emphasizes small dark pits on brighter bean surface
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(v_roi, cv2.MORPH_BLACKHAT, bh_kernel)

    # A borehole must be locally much darker than surroundings AND genuinely dark in V
    hole_mask = ((blackhat >= 38) & (v_roi <= 92) & (interior_mask > 0)).astype(np.uint8) * 255
    num_spots, _, stats, _ = cv2.connectedComponentsWithStats(hole_mask, connectivity=8)

    holes = 0
    hole_area = 0
    for sid in range(1, num_spots):
        area = int(stats[sid, cv2.CC_STAT_AREA])
        bw = int(stats[sid, cv2.CC_STAT_WIDTH])
        bh = int(stats[sid, cv2.CC_STAT_HEIGHT])
        if 4 <= area <= max_spot_area:
            aspect = min(bw, bh) / float(max(1, max(bw, bh)))
            if aspect >= 0.42:
                holes += 1
                hole_area += area

    return holes, float(hole_area / interior_pixels)


def extract_grain_features_from_roi(
    grain_bgr: np.ndarray,
    grain_mask: np.ndarray,
    px_per_mm: float,
    expected_area_mm2: float = 36.0,
    broca_max_spot_area: int = 65,
) -> dict[str, float] | None:
    """Compute morphological, HSV color, defect-cue, and GLCM texture features for one grain."""
    contours, _ = cv2.findContours(grain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(cnt))
    if area_px <= 10.0:
        return None

    perimeter_px = float(cv2.arcLength(cnt, True))
    circularity = float(min(1.0, (4.0 * np.pi * area_px) / max(1e-6, perimeter_px ** 2)))

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(min(1.0, area_px / max(1e-6, hull_area)))

    x, y, bw, bh = cv2.boundingRect(cnt)
    extent = float(min(1.0, area_px / max(1e-6, float(bw * bh))))

    if len(cnt) >= 5:
        (_, _), (ax1, ax2), _ = cv2.fitEllipse(cnt)
        major_px = float(max(ax1, ax2))
        minor_px = float(min(ax1, ax2))
    else:
        major_px = float(max(bw, bh))
        minor_px = float(min(bw, bh))

    aspect_ratio = float(major_px / max(1e-6, minor_px))

    px_per_mm = max(1e-3, float(px_per_mm))
    area_mm2 = float(area_px / (px_per_mm ** 2))
    major_mm = float(major_px / px_per_mm)
    minor_mm = float(minor_px / px_per_mm)
    area_ratio = float(area_mm2 / max(1e-6, expected_area_mm2))

    # Erode slightly to avoid background anti-aliasing edge pixels in HSV measurements
    eroded = cv2.erode(grain_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    sample_mask = eroded if int(np.count_nonzero(eroded)) >= 25 else grain_mask
    interior = sample_mask > 0

    hsv = cv2.cvtColor(grain_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(grain_bgr, cv2.COLOR_BGR2GRAY)

    h_vals = hsv[:, :, 0][interior].astype(np.float64)
    s_vals = hsv[:, :, 1][interior].astype(np.float64)
    v_vals = hsv[:, :, 2][interior].astype(np.float64)

    n_pix = max(1, len(v_vals))
    dark_pixel_frac = float(np.sum(v_vals < 88.0) / n_pix)
    very_dark_frac = float(np.sum(v_vals < 65.0) / n_pix)

    # Stained pixels: brown/ochre/dark patches (low hue < 26 with moderate saturation or localized dark spots)
    # Healthy green coffee typically has OpenCV H in [27, 92] and V >= 115
    stain_cond = ((h_vals < 26.0) & (s_vals > 40.0) & (v_vals < 165.0)) | (
        (v_vals < 105.0) & (v_vals >= 55.0)
    )
    stain_pixel_frac = float(np.sum(stain_cond) / n_pix)

    broca_count, broca_area_frac = _count_broca_holes(
        hsv[:, :, 2],
        sample_mask,
        max_spot_area=broca_max_spot_area,
    )

    glcm_feats = compute_glcm_features(gray, sample_mask)

    features: dict[str, float] = {
        "area_px": area_px,
        "perimeter_px": perimeter_px,
        "area_mm2": area_mm2,
        "major_axis_mm": major_mm,
        "minor_axis_mm": minor_mm,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "extent": extent,
        "area_ratio": area_ratio,
        "h_mean": float(np.mean(h_vals)),
        "h_std": float(np.std(h_vals)),
        "s_mean": float(np.mean(s_vals)),
        "s_std": float(np.std(s_vals)),
        "v_mean": float(np.mean(v_vals)),
        "v_std": float(np.std(v_vals)),
        "dark_pixel_frac": dark_pixel_frac,
        "very_dark_frac": very_dark_frac,
        "stain_pixel_frac": stain_pixel_frac,
        "broca_hole_count": float(broca_count),
        "broca_hole_area_frac": broca_area_frac,
        **glcm_feats,
    }
    return features


def analyze_sample_image(
    image_bgr: np.ndarray,
    params: VisionParams,
    manual_px_per_mm: float | None = None,
    broca_max_spot_area: int = 65,
    expected_area_mm2: float = 36.0,
) -> VisionPipelineResult:
    """Run the full vision pipeline on a sample coffee photograph."""
    scale = detect_scale_marker(
        image_bgr,
        reference_mm=params.scale_reference_mm,
        default_px_per_mm=manual_px_per_mm or params.default_px_per_mm,
        auto_detect=params.auto_detect_scale_marker and manual_px_per_mm is None,
    )
    if manual_px_per_mm is not None:
        scale = ScaleCalibration(
            px_per_mm=float(manual_px_per_mm),
            detected=scale.detected,
            marker_box=scale.marker_box,
            marker_mask=scale.marker_mask,
            method=f"Manual ({manual_px_per_mm:.2f} px/mm)",
        )

    otsu_mask, morph_mask = segment_grains(
        image_bgr,
        params=params,
        exclude_mask=scale.marker_mask,
    )

    grain_labels, dist_vis, ws_vis = separate_grains_watershed(
        image_bgr,
        fg_mask=morph_mask,
        params=params,
    )

    unique_ids = [int(gid) for gid in np.unique(grain_labels) if gid > 0]
    rows: list[dict[str, float | int]] = []
    grain_contours: dict[int, np.ndarray] = {}
    grain_boxes: dict[int, tuple[int, int, int, int]] = {}

    next_id = 1
    for raw_id in unique_ids:
        mask_full = (grain_labels == raw_id).astype(np.uint8) * 255
        area_raw = int(np.count_nonzero(mask_full))
        if area_raw < params.min_grain_area_px or area_raw > params.max_grain_area_px:
            continue

        ys, xs = np.where(mask_full > 0)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        pad = 3
        h_img, w_img = image_bgr.shape[:2]
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w_img, x1 + pad), min(h_img, y1 + pad)

        roi_bgr = image_bgr[ry0:ry1, rx0:rx1]
        roi_mask = mask_full[ry0:ry1, rx0:rx1]

        feats = extract_grain_features_from_roi(
            roi_bgr,
            roi_mask,
            px_per_mm=scale.px_per_mm,
            expected_area_mm2=expected_area_mm2,
            broca_max_spot_area=broca_max_spot_area,
        )
        if feats is None:
            continue

        cnts, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        grain_contours[next_id] = max(cnts, key=cv2.contourArea)
        grain_boxes[next_id] = (x0, y0, x1 - x0, y1 - y0)

        rows.append(
            {
                "grain_id": next_id,
                "cx": float(np.mean(xs)),
                "cy": float(np.mean(ys)),
                **feats,
            }
        )
        next_id += 1

    grains_df = pd.DataFrame(rows)
    return VisionPipelineResult(
        original_bgr=image_bgr,
        otsu_mask=otsu_mask,
        morph_mask=morph_mask,
        distance_map_vis=dist_vis,
        watershed_labels=grain_labels,
        watershed_vis=ws_vis,
        scale=scale,
        grains_df=grains_df,
        grain_contours=grain_contours,
        grain_boxes=grain_boxes,
    )


def draw_annotated_result(
    result: VisionPipelineResult,
    labels: list[str],
) -> np.ndarray:
    """Draw contours, IDs, category tags, and scale reference box on the sample image."""
    annotated = result.original_bgr.copy()

    if result.scale.marker_box is not None:
        mx, my, mw, mh = result.scale.marker_box
        cv2.rectangle(annotated, (mx, my), (mx + mw, my + mh), (235, 160, 20), 2)
        cv2.putText(
            annotated,
            f"Escala {result.scale.px_per_mm:.1f} px/mm",
            (mx, max(18, my - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 160, 20),
            2,
            cv2.LINE_AA,
        )

    if result.grains_df.empty:
        return annotated

    for idx, row in result.grains_df.iterrows():
        gid = int(row["grain_id"])
        cat = labels[idx]
        color = CATEGORY_BGR.get(cat, (200, 200, 200))
        cnt = result.grain_contours.get(gid)
        if cnt is not None:
            cv2.drawContours(annotated, [cnt], -1, color, 2)

        cx = int(row["cx"])
        cy = int(row["cy"])
        tag = f"#{gid} {CATEGORY_DISPLAY.get(cat, cat)}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        tx = max(4, min(annotated.shape[1] - tw - 8, cx - tw // 2))
        ty = max(th + 8, cy)
        cv2.rectangle(annotated, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 3), color, -1)
        cv2.putText(
            annotated,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated
