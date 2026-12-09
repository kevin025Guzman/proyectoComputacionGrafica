"""Rule-based green coffee classifier justified by feature histograms."""

from __future__ import annotations

import pandas as pd

from src.config import RuleThresholds


def classify_grain_by_rules(
    row: pd.Series | dict[str, float],
    thresholds: RuleThresholds,
) -> tuple[str, str]:
    """Classify a single grain into one of the 5 quality categories using explicit rules."""
    v_mean = float(row["v_mean"])
    v_std = float(row["v_std"])
    dark_frac = float(row["dark_pixel_frac"])
    solidity = float(row["solidity"])
    area_ratio = float(row["area_ratio"])
    broca_holes = float(row["broca_hole_count"])
    stain_frac = float(row["stain_pixel_frac"])

    # 1. Negro: very low V intensity across most of the grain
    if v_mean <= thresholds.black_v_max and dark_frac >= thresholds.black_dark_frac_min:
        return (
            "negro",
            f"V medio ({v_mean:.1f}) <= {thresholds.black_v_max:.0f} y fraccion oscura ({dark_frac:.2f}) >= {thresholds.black_dark_frac_min:.2f}",
        )

    # 2. Brocado: one or more dark circular boreholes detected
    if broca_holes >= thresholds.brocado_holes_min:
        return (
            "brocado",
            f"Orificios circulares de broca detectados: {int(broca_holes)}",
        )

    # 3. Quebrado: incomplete or fragmented geometry (low solidity or small area)
    if solidity <= thresholds.quebrado_solidity_max or area_ratio <= thresholds.quebrado_area_ratio_min:
        return (
            "quebrado",
            f"Solidez ({solidity:.2f}) <= {thresholds.quebrado_solidity_max:.2f} o area relativa ({area_ratio:.2f}) <= {thresholds.quebrado_area_ratio_min:.2f}",
        )

    # 4. Manchado: localized dark/brown stains or uneven brightness
    if stain_frac >= thresholds.manchado_stain_frac_min or (
        v_std >= thresholds.manchado_v_std_min and dark_frac >= 0.12
    ):
        return (
            "manchado",
            f"Fraccion manchada ({stain_frac:.2f}) >= {thresholds.manchado_stain_frac_min:.2f} o std(V) ({v_std:.1f}) >= {thresholds.manchado_v_std_min:.0f}",
        )

    # 5. Bueno: uniform green hue, full oval shape, no holes or stains
    return ("bueno", "Color verde uniforme, solidez alta y sin defectos")


def classify_dataframe_rules(
    df: pd.DataFrame,
    thresholds: RuleThresholds,
) -> tuple[list[str], list[str]]:
    """Apply rule classification across all rows of a feature dataframe."""
    if df.empty:
        return [], []
    preds: list[str] = []
    reasons: list[str] = []
    for _, row in df.iterrows():
        cat, reason = classify_grain_by_rules(row, thresholds)
        preds.append(cat)
        reasons.append(reason)
    return preds, reasons
