"""Generate a realistic >=500-grain labeled coffee bank and sample inspection images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import CATEGORIES, AppConfig, VisionParams
from src.vision import extract_grain_features_from_roi, segment_grains


def _make_background(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Create a controlled off-white matte inspection tray background with subtle illumination gradient."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = height / 2.0, width / 2.0
    dist_norm = np.sqrt(((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2)
    base = 238.0 - 12.0 * np.clip(dist_norm, 0.0, 1.3)
    noise = rng.normal(0.0, 2.2, size=(height, width)).astype(np.float32)
    tray = np.clip(base + noise, 200, 250).astype(np.uint8)
    bgr = np.stack([tray - 4, tray, tray + 1], axis=-1)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def _draw_scale_marker(canvas: np.ndarray, px_per_mm: float, reference_mm: float) -> None:
    """Draw a cyan/blue calibration reference square of known physical size in top-left corner."""
    side = int(round(reference_mm * px_per_mm))
    x0, y0 = 24, 24
    x1, y1 = x0 + side, y0 + side
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (205, 130, 25), -1)  # BGR blue-cyan
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (150, 90, 10), 2)
    cv2.putText(
        canvas,
        f"{reference_mm:.0f}mm",
        (x0 + 6, y0 + side // 2 + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _render_single_grain_patch(
    category: str,
    rng: np.random.Generator,
    px_per_mm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one synthetic coffee bean on a local patch and return (bgr_patch, alpha_mask)."""
    patch_size = 140
    center = patch_size // 2

    # Base physical bean dimensions in mm (~8-9.5 mm long, ~5.5-6.6 mm wide -> ~36 mm^2)
    major_mm = float(rng.uniform(7.6, 9.6))
    minor_mm = float(rng.uniform(5.2, 6.5))
    rx = int(round((major_mm * px_per_mm) / 2.0))
    ry = int(round((minor_mm * px_per_mm) / 2.0))
    angle = float(rng.uniform(0.0, 180.0))

    mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
    cv2.ellipse(mask, (center, center), (rx, ry), angle, 0, 360, 255, -1)

    # Slight organic boundary irregularity
    yy, xx = np.mgrid[0:patch_size, 0:patch_size].astype(np.float32)
    dx = xx - center
    dy = yy - center
    theta = np.deg2rad(angle)
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)

    if category == "quebrado":
        # Break or chip the bean: either cut diagonally/irregularly or bite out a concave notch
        variant = rng.random()
        if variant < 0.55:
            # Irregular fractured half/two-thirds bean
            cut_pos = float(rng.uniform(-0.18 * rx, 0.28 * rx))
            slope = float(rng.uniform(-0.45, 0.45))
            wave = 4.5 * np.sin(v * 0.28 + rng.uniform(0, 6.28))
            keep = u < (cut_pos + slope * v + wave)
            mask[~keep] = 0
        else:
            # Concave bite/fracture notch on one side
            bite_cx = center + int(rng.choice([-1, 1]) * rx * rng.uniform(0.45, 0.85))
            bite_cy = center + int(rng.uniform(-0.5 * ry, 0.5 * ry))
            bite_r = int(rng.uniform(0.45 * ry, 0.78 * ry))
            cv2.circle(mask, (bite_cx, bite_cy), bite_r, 0, -1)

    # Ensure connected mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        mask[:] = 0
        cv2.drawContours(mask, [biggest], -1, 255, -1)

    # Generate HSV texture inside bean
    hsv_img = np.zeros((patch_size, patch_size, 3), dtype=np.float32)

    if category == "negro":
        # Very low V across nearly the entire bean (occasional slightly lighter border)
        h_base = float(rng.uniform(14.0, 34.0))
        s_base = float(rng.uniform(35.0, 95.0))
        v_base = float(rng.uniform(30.0, 68.0))
    else:
        # Healthy green-blue or yellow-green coffee base
        h_base = float(rng.uniform(32.0, 56.0))
        s_base = float(rng.uniform(55.0, 118.0))
        v_base = float(rng.uniform(135.0, 185.0))

    # Add 3D dome shading + natural cellular grain texture
    radial = np.sqrt((u / max(1.0, rx)) ** 2 + (v / max(1.0, ry)) ** 2)
    shading = 1.06 - 0.22 * np.clip(radial, 0.0, 1.2) ** 2
    fine_tex = rng.normal(0.0, 5.5, size=(patch_size, patch_size)).astype(np.float32)

    hsv_img[:, :, 0] = h_base + rng.normal(0.0, 2.2, size=(patch_size, patch_size))
    hsv_img[:, :, 1] = s_base + rng.normal(0.0, 7.0, size=(patch_size, patch_size))
    hsv_img[:, :, 2] = v_base * shading + fine_tex

    # Center parchment crease (characteristic line along major axis)
    crease_band = np.exp(-((v - rng.uniform(-2.0, 2.0)) ** 2) / 6.5) * (np.abs(u) < rx * 0.78)
    if category == "negro":
        hsv_img[:, :, 2] += 10.0 * crease_band
    else:
        hsv_img[:, :, 0] -= 4.0 * crease_band
        hsv_img[:, :, 2] -= 18.0 * crease_band

    if category == "manchado":
        # Add 1-3 localized brownish / ochre / dark stains covering 22-45% of bean
        num_stains = int(rng.integers(1, 4))
        for _ in range(num_stains):
            sx = float(rng.uniform(-0.45 * rx, 0.45 * rx))
            sy = float(rng.uniform(-0.45 * ry, 0.45 * ry))
            srx = float(rng.uniform(0.32 * rx, 0.65 * rx))
            sry = float(rng.uniform(0.30 * ry, 0.62 * ry))
            dist_stain = ((u - sx) / max(1.0, srx)) ** 2 + ((v - sy) / max(1.0, sry)) ** 2
            blob = np.clip(1.0 - dist_stain, 0.0, 1.0) ** 0.7
            stain_h = float(rng.uniform(10.0, 22.0))
            stain_s = float(rng.uniform(85.0, 155.0))
            stain_v = float(rng.uniform(62.0, 118.0))
            hsv_img[:, :, 0] = hsv_img[:, :, 0] * (1.0 - blob) + stain_h * blob
            hsv_img[:, :, 1] = hsv_img[:, :, 1] * (1.0 - blob) + stain_s * blob
            hsv_img[:, :, 2] = hsv_img[:, :, 2] * (1.0 - blob) + stain_v * blob

    if category == "brocado":
        # Add 1-3 small dark circular borer holes + subtle surrounding halo
        num_holes = int(rng.integers(1, 4))
        for _ in range(num_holes):
            hx = float(rng.uniform(-0.55 * rx, 0.55 * rx))
            hy = float(rng.uniform(-0.50 * ry, 0.50 * ry))
            hr = float(rng.uniform(2.3, 4.1))
            d2 = np.sqrt((u - hx) ** 2 + (v - hy) ** 2)
            halo = np.clip(1.0 - np.abs(d2 - hr * 1.3) / 3.0, 0.0, 1.0)
            hole = d2 <= hr
            hsv_img[:, :, 0][halo > 0.2] = 20.0
            hsv_img[:, :, 2] -= 28.0 * halo
            hsv_img[:, :, 0][hole] = float(rng.uniform(8.0, 20.0))
            hsv_img[:, :, 1][hole] = float(rng.uniform(30.0, 80.0))
            hsv_img[:, :, 2][hole] = float(rng.uniform(16.0, 42.0))

    if category == "quebrado" and rng.random() < 0.45:
        # Slight exposure of lighter inner endosperm on fractured edge
        hsv_img[:, :, 1] *= 0.85
        hsv_img[:, :, 2] += 10.0

    hsv_u8 = np.stack(
        [
            np.clip(hsv_img[:, :, 0], 0, 179),
            np.clip(hsv_img[:, :, 1], 0, 255),
            np.clip(hsv_img[:, :, 2], 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    bgr_grain = cv2.cvtColor(hsv_u8, cv2.COLOR_HSV2BGR)

    # Anti-aliased soft alpha edge for realistic blending onto inspection tray
    soft_mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
    return bgr_grain, soft_mask


def _composite_grain(
    canvas: np.ndarray,
    grain_bgr: np.ndarray,
    soft_mask: np.ndarray,
    cx: int,
    cy: int,
) -> None:
    """Alpha-blend a grain patch with subtle drop shadow onto canvas."""
    ph, pw = grain_bgr.shape[:2]
    x0 = cx - pw // 2
    y0 = cy - ph // 2
    x1 = x0 + pw
    y1 = y0 + ph

    h_img, w_img = canvas.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > w_img or y1 > h_img:
        return

    alpha = (soft_mask.astype(np.float32) / 255.0)[..., None]

    # Subtle shadow offset (+3, +3)
    shadow = np.zeros_like(alpha)
    shadow[3:, 3:, :] = alpha[:-3, :-3, :] * 0.22
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    roi = roi * (1.0 - shadow)
    roi = roi * (1.0 - alpha) + grain_bgr.astype(np.float32) * alpha
    canvas[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def generate_labeled_grain_bank(
    config: AppConfig,
    force: bool = False,
) -> pd.DataFrame:
    """Generate at least 500 labeled grains measured through the real vision pipeline."""
    csv_path = config.dataset_csv_path
    if csv_path.exists() and not force:
        existing = pd.read_csv(csv_path)
        if len(existing) >= 500:
            return existing

    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.examples_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(config.ml.random_state)
    px_per_mm = config.vision.default_px_per_mm
    per_class = max(100, config.ml.grains_per_class)  # 120 * 5 = 600 grains (>= 500)

    seg_params = VisionParams(
        scale_reference_mm=config.vision.scale_reference_mm,
        default_px_per_mm=px_per_mm,
        auto_detect_scale_marker=False,
        background_mode="claro",
        gaussian_blur_kernel=config.vision.gaussian_blur_kernel,
        morph_open_kernel=config.vision.morph_open_kernel,
        morph_close_kernel=config.vision.morph_close_kernel,
        morph_iterations=1,
        watershed_dist_ratio=config.vision.watershed_dist_ratio,
        min_grain_area_px=config.vision.min_grain_area_px,
        max_grain_area_px=config.vision.max_grain_area_px,
    )

    records: list[dict[str, float | str | int]] = []
    grain_counter = 1

    for category in CATEGORIES:
        saved_examples = 0
        attempts = 0
        count_for_cat = 0
        while count_for_cat < per_class and attempts < per_class * 3:
            attempts += 1
            bg = _make_background(180, 180, rng)
            grain_bgr, soft_mask = _render_single_grain_patch(category, rng, px_per_mm=px_per_mm)
            _composite_grain(bg, grain_bgr, soft_mask, 90, 90)

            _, morph_mask = segment_grains(bg, seg_params)
            if int(np.count_nonzero(morph_mask)) < config.vision.min_grain_area_px:
                continue

            feats = extract_grain_features_from_roi(
                bg,
                morph_mask,
                px_per_mm=px_per_mm,
                expected_area_mm2=36.0,
                broca_max_spot_area=config.rules.brocado_dark_spot_max_area,
            )
            if feats is None:
                continue

            count_for_cat += 1
            records.append(
                {
                    "sample_grain_id": grain_counter,
                    "label": category,
                    **feats,
                }
            )
            grain_counter += 1

            if saved_examples < 4:
                saved_examples += 1
                ex_path = config.examples_dir / f"{category}_{saved_examples}.png"
                cv2.imwrite(str(ex_path), bg)

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    return df


def _place_sample_scene(
    specs: list[tuple[str, int, int]],
    seed: int,
    px_per_mm: float = 10.0,
    reference_mm: float = 24.0,
    width: int = 960,
    height: int = 680,
) -> np.ndarray:
    """Compose a realistic controlled-lighting sample photograph with scale reference and touching grains."""
    rng = np.random.default_rng(seed)
    canvas = _make_background(height, width, rng)
    _draw_scale_marker(canvas, px_per_mm=px_per_mm, reference_mm=reference_mm)

    for category, cx, cy in specs:
        grain_bgr, soft_mask = _render_single_grain_patch(category, rng, px_per_mm=px_per_mm)
        _composite_grain(canvas, grain_bgr, soft_mask, cx, cy)

    return canvas


def generate_sample_photographs(config: AppConfig, force: bool = False) -> dict[str, Path]:
    """Create 3 ready-to-analyze sample inspection photographs (with touching beans and scale reference)."""
    config.samples_dir.mkdir(parents=True, exist_ok=True)
    px_per_mm = config.vision.default_px_per_mm
    ref_mm = config.vision.scale_reference_mm

    samples_spec: dict[str, tuple[int, list[tuple[str, int, int]]]] = {
        "muestra_exportacion_alta_calidad.png": (
            101,
            [
                ("bueno", 340, 140),
                ("bueno", 408, 152),   # Touching pair!
                ("bueno", 560, 130),
                ("bueno", 720, 145),
                ("bueno", 830, 165),
                ("bueno", 180, 320),
                ("bueno", 295, 310),
                ("manchado", 440, 315),
                ("bueno", 590, 300),
                ("bueno", 658, 312),   # Touching pair!
                ("bueno", 815, 325),
                ("bueno", 170, 490),
                ("quebrado", 320, 500),
                ("bueno", 480, 495),
                ("bueno", 640, 510),
                ("brocado", 790, 495),
            ],
        ),
        "muestra_beneficio_mixta.png": (
            202,
            [
                ("bueno", 350, 135),
                ("manchado", 418, 145),  # Touching bueno + manchado!
                ("negro", 565, 135),
                ("brocado", 715, 145),
                ("quebrado", 840, 150),
                ("bueno", 150, 330),
                ("negro", 285, 315),
                ("bueno", 354, 325),     # Touching negro + bueno!
                ("manchado", 500, 315),
                ("brocado", 645, 310),
                ("quebrado", 795, 325),
                ("bueno", 160, 505),
                ("brocado", 300, 500),
                ("manchado", 455, 510),
                ("negro", 615, 500),
                ("quebrado", 765, 505),
                ("bueno", 865, 520),
            ],
        ),
        "muestra_lote_defectuoso.png": (
            303,
            [
                ("negro", 350, 135),
                ("brocado", 495, 140),
                ("brocado", 564, 150),   # Touching brocado pair!
                ("manchado", 720, 145),
                ("quebrado", 845, 155),
                ("quebrado", 160, 320),
                ("negro", 295, 320),
                ("manchado", 445, 315),
                ("manchado", 514, 326),  # Touching manchado pair!
                ("brocado", 665, 320),
                ("bueno", 820, 320),
                ("negro", 170, 505),
                ("brocado", 315, 500),
                ("quebrado", 465, 505),
                ("manchado", 620, 510),
                ("bueno", 785, 500),
            ],
        ),
    }

    paths: dict[str, Path] = {}
    for filename, (seed, specs) in samples_spec.items():
        out_path = config.samples_dir / filename
        if not out_path.exists() or force:
            scene = _place_sample_scene(specs, seed=seed, px_per_mm=px_per_mm, reference_mm=ref_mm)
            cv2.imwrite(str(out_path), scene)
        paths[filename] = out_path
    return paths
