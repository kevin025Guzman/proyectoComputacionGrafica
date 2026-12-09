"""Unit tests for GLCM texture, vision segmentation/watershed, rules, and report exports."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import openpyxl
import pandas as pd

from src.config import CATEGORIES, load_config
from src.dataset_generator import _place_sample_scene
from src.glcm import compute_glcm_features
from src.reporting import (
    build_category_summary,
    build_sample_csv_bytes,
    build_sample_excel_bytes,
)
from src.rules import classify_dataframe_rules
from src.vision import analyze_sample_image


def test_glcm_features_valid_and_bounded():
    gray = np.tile(np.linspace(40, 200, 48, dtype=np.uint8), (48, 1))
    mask = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(mask, (24, 24), 18, 255, -1)

    feats = compute_glcm_features(gray, mask)
    assert feats["glcm_contrast"] >= 0.0
    assert 0.0 <= feats["glcm_homogeneity"] <= 1.0
    assert 0.0 <= feats["glcm_energy"] <= 1.0
    assert -1.0 <= feats["glcm_correlation"] <= 1.0
    assert feats["glcm_entropy"] >= 0.0


def test_vision_pipeline_separates_touching_grains_and_detects_scale():
    cfg = load_config()
    specs = [
        ("bueno", 340, 180),
        ("bueno", 412, 192),  # Touching pair
        ("negro", 580, 185),
        ("brocado", 740, 190),
        ("quebrado", 340, 420),
        ("manchado", 560, 420),
    ]
    scene = _place_sample_scene(specs, seed=77, px_per_mm=10.0, reference_mm=24.0)
    res = analyze_sample_image(scene, cfg.vision)

    assert res.scale.detected is True
    assert 9.0 <= res.scale.px_per_mm <= 11.2
    assert len(res.grains_df) == len(specs)

    preds, _ = classify_dataframe_rules(res.grains_df, cfg.rules)
    assert set(preds).issubset(set(CATEGORIES))
    assert "negro" in preds
    assert "brocado" in preds


def test_csv_and_excel_reports_structure():
    grains_df = pd.DataFrame(
        [
            {
                "grain_id": 1,
                "clasificacion_activa": "bueno",
                "pred_reglas": "bueno",
                "pred_knn": "bueno",
                "pred_rf": "bueno",
                "area_mm2": 36.2,
                "v_mean": 152.0,
            },
            {
                "grain_id": 2,
                "clasificacion_activa": "negro",
                "pred_reglas": "negro",
                "pred_knn": "negro",
                "pred_rf": "negro",
                "area_mm2": 34.8,
                "v_mean": 45.0,
            },
        ]
    )
    summary_df = build_category_summary(grains_df)
    assert int(summary_df["Conteo"].sum()) == 2

    csv_bytes = build_sample_csv_bytes(grains_df)
    assert b"grain_id" in csv_bytes
    assert b"bueno" in csv_bytes

    xlsx_bytes = build_sample_excel_bytes(
        grains_df=grains_df,
        summary_df=summary_df,
        sample_name="test_muestra.png",
        cooperative_name="Cooperativa Prueba",
        px_per_mm=10.0,
        scale_method="Referencia automatica",
        active_method_label="Random Forest",
    )
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    assert set(wb.sheetnames) == {"Resumen_Muestra", "Distribucion_Categorias", "Detalle_Granos"}
