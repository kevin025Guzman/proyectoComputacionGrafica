"""Centralized configuration loaded from .env via python-dotenv."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

CATEGORIES: tuple[str, ...] = ("bueno", "negro", "brocado", "quebrado", "manchado")

CATEGORY_DISPLAY: dict[str, str] = {
    "bueno": "Bueno",
    "negro": "Negro",
    "brocado": "Brocado",
    "quebrado": "Quebrado",
    "manchado": "Manchado",
}

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "bueno": "Color verde azulado o amarillento uniforme y forma ovalada completa.",
    "negro": "Intensidad (V) muy baja en casi todo el grano por fermentacion o dano severo.",
    "brocado": "Orificios oscuros circulares puntuales causados por broca del cafe.",
    "quebrado": "Grano fragmentado o incompleto, con menor area o baja solidez.",
    "manchado": "Manchas oscuras o pardas localizadas sin ennegrecer todo el grano.",
}

# BGR colors for OpenCV annotation overlays (kept distinct and color-paired with text labels)
CATEGORY_BGR: dict[str, tuple[int, int, int]] = {
    "bueno": (61, 128, 21),      # Green
    "negro": (39, 31, 17),       # Charcoal
    "brocado": (175, 58, 124),   # Violet
    "quebrado": (38, 38, 220),   # Red
    "manchado": (9, 119, 217),   # Amber/Orange
}

CATEGORY_HEX: dict[str, str] = {
    "bueno": "#15803D",
    "negro": "#1F2937",
    "brocado": "#7C3AED",
    "quebrado": "#DC2626",
    "manchado": "#D97706",
}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "si", "on"}


def _env_path(name: str, default: str) -> Path:
    raw = os.getenv(name, default).strip()
    path = Path(raw)
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class RuleThresholds:
    """Thresholds for rule-based green coffee grain classification."""

    black_v_max: float
    black_dark_frac_min: float
    quebrado_solidity_max: float
    quebrado_area_ratio_min: float
    brocado_holes_min: int
    brocado_dark_spot_max_area: int
    manchado_stain_frac_min: float
    manchado_v_std_min: float


@dataclass(frozen=True)
class VisionParams:
    """Image processing parameters for segmentation, morphology, and watershed."""

    scale_reference_mm: float
    default_px_per_mm: float
    auto_detect_scale_marker: bool
    background_mode: str
    gaussian_blur_kernel: int
    morph_open_kernel: int
    morph_close_kernel: int
    morph_iterations: int
    watershed_dist_ratio: float
    min_grain_area_px: int
    max_grain_area_px: int


@dataclass(frozen=True)
class MLParams:
    """Machine learning training and evaluation parameters."""

    grains_per_class: int
    random_state: int
    cv_folds: int
    knn_n_neighbors: int
    rf_n_estimators: int
    rf_max_depth: int


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for the coffee quality classifier."""

    app_title: str
    cooperative_name: str
    data_dir: Path
    dataset_csv_path: Path
    samples_dir: Path
    examples_dir: Path
    model_bundle_path: Path
    vision: VisionParams
    rules: RuleThresholds
    ml: MLParams


def load_config() -> AppConfig:
    """Load configuration from environment variables with safe defaults."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return AppConfig(
        app_title=os.getenv("APP_TITLE", "Clasificador de Calidad de Cafe Oro"),
        cooperative_name=os.getenv("COOPERATIVE_NAME", "Beneficio Experimental de Cafe"),
        data_dir=_env_path("DATA_DIR", "data"),
        dataset_csv_path=_env_path("DATASET_CSV_PATH", "data/banco_granos_features.csv"),
        samples_dir=_env_path("SAMPLES_DIR", "data/muestras_ejemplo"),
        examples_dir=_env_path("EXAMPLES_DIR", "data/banco_ejemplos"),
        model_bundle_path=_env_path("MODEL_BUNDLE_PATH", "models/coffee_models.joblib"),
        vision=VisionParams(
            scale_reference_mm=_env_float("SCALE_REFERENCE_MM", 24.0),
            default_px_per_mm=_env_float("DEFAULT_PX_PER_MM", 10.0),
            auto_detect_scale_marker=_env_bool("AUTO_DETECT_SCALE_MARKER", True),
            background_mode=os.getenv("BACKGROUND_MODE", "auto").strip().lower(),
            gaussian_blur_kernel=_env_int("GAUSSIAN_BLUR_KERNEL", 5),
            morph_open_kernel=_env_int("MORPH_OPEN_KERNEL", 3),
            morph_close_kernel=_env_int("MORPH_CLOSE_KERNEL", 5),
            morph_iterations=_env_int("MORPH_ITERATIONS", 2),
            watershed_dist_ratio=_env_float("WATERSHED_DIST_RATIO", 0.38),
            min_grain_area_px=_env_int("MIN_GRAIN_AREA_PX", 220),
            max_grain_area_px=_env_int("MAX_GRAIN_AREA_PX", 18000),
        ),
        rules=RuleThresholds(
            black_v_max=_env_float("RULE_BLACK_V_MAX", 82.0),
            black_dark_frac_min=_env_float("RULE_BLACK_DARK_FRAC_MIN", 0.52),
            quebrado_solidity_max=_env_float("RULE_QUEBRADO_SOLIDITY_MAX", 0.95),
            quebrado_area_ratio_min=_env_float("RULE_QUEBRADO_AREA_RATIO_MIN", 0.80),
            brocado_holes_min=_env_int("RULE_BROCADO_HOLES_MIN", 1),
            brocado_dark_spot_max_area=_env_int("RULE_BROCADO_DARK_SPOT_MAX_AREA", 65),
            manchado_stain_frac_min=_env_float("RULE_MANCHADO_STAIN_FRAC_MIN", 0.16),
            manchado_v_std_min=_env_float("RULE_MANCHADO_V_STD_MIN", 24.0),
        ),
        ml=MLParams(
            grains_per_class=_env_int("DATASET_GRAINS_PER_CLASS", 120),
            random_state=_env_int("RANDOM_STATE", 42),
            cv_folds=_env_int("CV_FOLDS", 5),
            knn_n_neighbors=_env_int("KNN_N_NEIGHBORS", 7),
            rf_n_estimators=_env_int("RF_N_ESTIMATORS", 180),
            rf_max_depth=_env_int("RF_MAX_DEPTH", 14),
        ),
    )
