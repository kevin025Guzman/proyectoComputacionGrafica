"""Rule justification via feature histograms across the labeled grain bank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

from src.config import CATEGORIES, CATEGORY_DISPLAY, RuleThresholds
from src.rules import classify_dataframe_rules
from src.ui_helpers import get_app_config, get_labeled_dataset

config = get_app_config()
dataset_df = get_labeled_dataset(config)

st.markdown(
    "Los umbrales del clasificador por reglas se justifican analizando las distribuciones de "
    "color HSV, geometria y deteccion de orificios sobre el banco etiquetado de "
    f"**{len(dataset_df)} granos**."
)

# Interactive threshold simulator initialized from .env defaults
with st.container(border=True):
    st.markdown("**Simulador de umbrales de reglas (valores iniciales desde `.env`)**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        black_v = st.slider(
            "V maximo para 'negro'",
            min_value=40.0,
            max_value=130.0,
            value=float(config.rules.black_v_max),
            step=1.0,
            key="sim_black_v",
        )
    with c2:
        queb_sol = st.slider(
            "Solidez maxima para 'quebrado'",
            min_value=0.70,
            max_value=0.98,
            value=float(config.rules.quebrado_solidity_max),
            step=0.01,
            key="sim_queb_sol",
        )
    with c3:
        queb_area = st.slider(
            "Area relativa maxima para 'quebrado'",
            min_value=0.45,
            max_value=0.95,
            value=float(config.rules.quebrado_area_ratio_min),
            step=0.02,
            key="sim_queb_area",
        )
    with c4:
        mancha_frac = st.slider(
            "Fraccion manchada minima para 'manchado'",
            min_value=0.05,
            max_value=0.45,
            value=float(config.rules.manchado_stain_frac_min),
            step=0.01,
            key="sim_mancha_frac",
        )

sim_thresholds = RuleThresholds(
    black_v_max=black_v,
    black_dark_frac_min=config.rules.black_dark_frac_min,
    quebrado_solidity_max=queb_sol,
    quebrado_area_ratio_min=queb_area,
    brocado_holes_min=config.rules.brocado_holes_min,
    brocado_dark_spot_max_area=config.rules.brocado_dark_spot_max_area,
    manchado_stain_frac_min=mancha_frac,
    manchado_v_std_min=config.rules.manchado_v_std_min,
)

y_true = dataset_df["label"].astype(str).tolist()
y_pred_sim, _ = classify_dataframe_rules(dataset_df, sim_thresholds)
sim_acc = accuracy_score(y_true, y_pred_sim)
sim_f1 = f1_score(y_true, y_pred_sim, labels=list(CATEGORIES), average="macro", zero_division=0)

with st.container(horizontal=True):
    st.metric("Exactitud de reglas (banco completo)", f"{sim_acc * 100:.1f}%", border=True)
    st.metric("F1 Macro de reglas", f"{sim_f1 * 100:.1f}%", border=True)

# Histogram helper using ECharts dataset.source
def _build_histogram_df(
    df: pd.DataFrame,
    column: str,
    bins: int,
    value_range: tuple[float, float],
) -> tuple[pd.DataFrame, list[str]]:
    edges = np.linspace(value_range[0], value_range[1], bins + 1)
    bin_labels = [f"{edges[i]:.2f}" if value_range[1] <= 2.0 else f"{edges[i]:.0f}" for i in range(bins)]
    out: dict[str, list[int | str]] = {"Rango": bin_labels}
    for cat in CATEGORIES:
        vals = df.loc[df["label"] == cat, column].to_numpy(dtype=float)
        counts, _ = np.histogram(vals, bins=edges)
        out[CATEGORY_DISPLAY[cat]] = counts.tolist()
    return pd.DataFrame(out), bin_labels


hist_specs = [
    ("v_mean", "Intensidad media V (HSV) — separa 'negro' del resto", 22, (20.0, 200.0), black_v),
    ("solidity", "Solidez del contorno — separa 'quebrado'", 22, (0.55, 1.0), queb_sol),
    ("area_ratio", "Area relativa respecto a grano sano — refuerza 'quebrado'", 22, (0.25, 1.35), queb_area),
    ("stain_pixel_frac", "Fraccion de pixeles manchados — separa 'manchado'", 22, (0.0, 0.70), mancha_frac),
]

for col_name, title, n_bins, rng_vals, threshold_val in hist_specs:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        hist_df, bin_labels = _build_histogram_df(dataset_df, col_name, n_bins, rng_vals)
        # Find nearest bin label to place an ECharts markLine
        edges = np.linspace(rng_vals[0], rng_vals[1], n_bins + 1)[:-1]
        nearest_idx = int(np.argmin(np.abs(edges - threshold_val)))
        mark_label = bin_labels[nearest_idx]

        series = []
        for idx_c, cat in enumerate(CATEGORIES):
            disp = CATEGORY_DISPLAY[cat]
            s_cfg: dict[str, object] = {
                "type": "bar",
                "name": disp,
                "stack": "hist",
                "encode": {"x": "Rango", "y": disp},
            }
            if idx_c == 0:
                s_cfg["markLine"] = {
                    "symbol": ["none", "none"],
                    "data": [{"xAxis": mark_label, "name": "Umbral"}],
                    "label": {"formatter": f"Umbral: {threshold_val:.2f}"},
                }
            series.append(s_cfg)

        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": hist_df},
                "xAxis": {"type": "category", "name": col_name},
                "yAxis": {"type": "value", "name": "Granos"},
                "series": series,
            },
            height=290,
            alt=f"Histograma de {col_name} por categoria con umbral marcado en {threshold_val:.2f}",
        )

# Explicit decision rules table
st.subheader("Arbol de reglas explicitas del nucleo", anchor=False)
rules_table = pd.DataFrame(
    [
        {
            "Orden": 1,
            "Categoria": "Negro",
            "Condicion": f"v_mean <= {black_v:.0f} y dark_pixel_frac >= {config.rules.black_dark_frac_min:.2f}",
            "Justificacion": "Baja reflectancia/intensidad V en casi toda la superficie del grano.",
        },
        {
            "Orden": 2,
            "Categoria": "Brocado",
            "Condicion": f"broca_hole_count >= {config.rules.brocado_holes_min} (area <= {config.rules.brocado_dark_spot_max_area} px)",
            "Justificacion": "Deteccion morfologica (black-hat) de perforaciones oscuras circulares.",
        },
        {
            "Orden": 3,
            "Categoria": "Quebrado",
            "Condicion": f"solidity <= {queb_sol:.2f} o area_ratio <= {queb_area:.2f}",
            "Justificacion": "Muescas concavas o perdida significativa de area respecto al grano entero.",
        },
        {
            "Orden": 4,
            "Categoria": "Manchado",
            "Condicion": f"stain_pixel_frac >= {mancha_frac:.2f} o (v_std >= {config.rules.manchado_v_std_min:.0f} y dark_frac >= 0.12)",
            "Justificacion": "Presencia localizada de tonos pardos/ocres o alta varianza de intensidad.",
        },
        {
            "Orden": 5,
            "Categoria": "Bueno",
            "Condicion": "Cumple uniformidad verde y forma ovalada sin defectos previos",
            "Justificacion": "Grano oro sano de color homogeneo y contorno completo.",
        },
    ]
)
st.table(rules_table, alt="Tabla ordenada de reglas de decision y su justificacion fisica")
