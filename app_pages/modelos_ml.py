"""Machine learning evaluation page: labeled bank, k-NN, Random Forest, CV, confusion matrices, and rule comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import CATEGORIES, CATEGORY_DISPLAY, MLParams
from src.ml_models import save_model_bundle, train_and_evaluate_models
from src.ui_helpers import (
    get_app_config,
    get_labeled_dataset,
    get_model_bundle,
)

config = get_app_config()
dataset_df = get_labeled_dataset(config)
bundle = get_model_bundle(config, len(dataset_df))

st.markdown(
    f"Banco etiquetado activo: **{len(dataset_df)} granos** equilibrados entre las 5 categorias "
    "(**bueno, negro, brocado, quebrado, manchado**), incluyendo descriptores morfologicos, color HSV y textura **GLCM**."
)

# Hyperparameter tuning & live retraining controls
with st.sidebar:
    st.subheader("Hiperparametros ML", anchor=False)
    with st.form("retrain_ml_form", border=False):
        knn_k = st.slider(
            "Vecinos k (k-NN)",
            min_value=1,
            max_value=21,
            value=int(config.ml.knn_n_neighbors),
            step=2,
            key="ml_knn_k",
        )
        rf_trees = st.slider(
            "Arboles (Random Forest)",
            min_value=50,
            max_value=400,
            value=int(config.ml.rf_n_estimators),
            step=25,
            key="ml_rf_trees",
        )
        rf_depth = st.slider(
            "Profundidad maxima (RF)",
            min_value=4,
            max_value=24,
            value=int(config.ml.rf_max_depth),
            step=2,
            key="ml_rf_depth",
        )
        cv_folds = st.slider(
            "Pliegues validacion cruzada",
            min_value=3,
            max_value=10,
            value=int(config.ml.cv_folds),
            step=1,
            key="ml_cv_folds",
        )
        submitted = st.form_submit_button(
            "Reentrenar modelos",
            icon=":material/model_training:",
            type="primary",
            width="stretch",
        )

if submitted:
    custom_ml = MLParams(
        grains_per_class=config.ml.grains_per_class,
        random_state=config.ml.random_state,
        cv_folds=cv_folds,
        knn_n_neighbors=knn_k,
        rf_n_estimators=rf_trees,
        rf_max_depth=rf_depth,
    )
    bundle = train_and_evaluate_models(dataset_df, custom_ml, config.rules)
    save_model_bundle(bundle, config)
    st.cache_resource.clear()
    st.success(
        f"Modelos reentrenados con k={knn_k}, RF={rf_trees} arboles y {cv_folds}-fold CV.",
        icon=":material/check_circle:",
    )

# KPI row comparing Rules vs k-NN vs Random Forest
ev_rules = bundle.evaluations["reglas"]
ev_knn = bundle.evaluations["knn"]
ev_rf = bundle.evaluations["random_forest"]

with st.container(horizontal=True):
    st.metric(
        "Reglas del nucleo",
        f"{ev_rules.accuracy * 100:.1f}%",
        f"F1 Macro {ev_rules.macro_f1 * 100:.1f}%",
        border=True,
    )
    st.metric(
        ev_knn.name,
        f"{ev_knn.accuracy * 100:.1f}%",
        f"{(ev_knn.accuracy - ev_rules.accuracy) * 100:+.1f}% vs reglas",
        border=True,
    )
    st.metric(
        ev_rf.name,
        f"{ev_rf.accuracy * 100:.1f}%",
        f"{(ev_rf.accuracy - ev_rules.accuracy) * 100:+.1f}% vs reglas",
        border=True,
    )
    st.metric(
        "Tamano del banco",
        f"{bundle.dataset_size} granos",
        f"{bundle.dataset_size // len(CATEGORIES)} por categoria",
        border=True,
    )

# Comparison table and bar chart
col_tbl, col_cmp = st.columns([1.2, 1.0])
with col_tbl:
    with st.container(border=True):
        st.markdown("**Tabla comparativa: Reglas del nucleo vs ML**")
        st.dataframe(
            bundle.comparison_df,
            hide_index=True,
            alt="Comparacion de exactitud y F1 entre reglas del nucleo, k-NN y Random Forest",
            column_config={
                "Metodo": st.column_config.TextColumn("Metodo"),
                "Exactitud (Accuracy)": st.column_config.NumberColumn("Exactitud", format="percent"),
                "F1 Macro": st.column_config.NumberColumn("F1 Macro", format="percent"),
                "F1 Ponderado": st.column_config.NumberColumn("F1 Ponderado", format="percent"),
                "Evaluacion": st.column_config.TextColumn("Esquema de evaluacion"),
            },
        )

with col_cmp:
    with st.container(border=True):
        st.markdown("**Exactitud y F1 Macro por metodo (%)**")
        cmp_chart_df = pd.DataFrame(
            {
                "Metodo": bundle.comparison_df["Metodo"],
                "Exactitud": (bundle.comparison_df["Exactitud (Accuracy)"] * 100.0).round(2),
                "F1 Macro": (bundle.comparison_df["F1 Macro"] * 100.0).round(2),
            }
        )
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": cmp_chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 60, "max": 100, "name": "%"},
                "series": [
                    {"type": "bar", "name": "Exactitud", "encode": {"x": "Metodo", "y": "Exactitud"}},
                    {"type": "bar", "name": "F1 Macro", "encode": {"x": "Metodo", "y": "F1 Macro"}},
                ],
            },
            height=260,
            alt="Grafica comparativa de exactitud y F1 Macro entre reglas, k-NN y Random Forest",
        )

# Confusion matrix + per-class report selector
st.subheader("Matriz de confusion y reporte por clase", anchor=False)
method_key_map = {
    "Random Forest": "random_forest",
    "k-NN": "knn",
    "Reglas del nucleo": "reglas",
}
selected_eval_label = st.segmented_control(
    "Modelo a inspeccionar",
    list(method_key_map.keys()),
    default="Random Forest",
    key="ml_inspect_method",
)
selected_eval = bundle.evaluations[method_key_map[selected_eval_label or "Random Forest"]]

cm_col, rep_col = st.columns(2)
with cm_col:
    with st.container(border=True):
        st.markdown(f"**Matriz de confusion — {selected_eval.name}**")
        cm_rows = []
        disp_cats = [CATEGORY_DISPLAY[c] for c in CATEGORIES]
        for r_idx, real_cat in enumerate(disp_cats):
            for c_idx, pred_cat in enumerate(disp_cats):
                cm_rows.append(
                    {
                        "Prediccion": pred_cat,
                        "Real": real_cat,
                        "Conteo": int(selected_eval.confusion[r_idx, c_idx]),
                    }
                )
        cm_df = pd.DataFrame(cm_rows)
        max_cm = max(1, int(selected_eval.confusion.max()))
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"top": 20, "bottom": 65, "left": 85, "right": 20},
                "dataset": {"source": cm_df},
                "xAxis": {"type": "category", "name": "Prediccion", "nameLocation": "middle", "nameGap": 25},
                "yAxis": {"type": "category", "name": "Real"},
                "visualMap": {
                    "min": 0,
                    "max": max_cm,
                    "calculable": False,
                    "orient": "horizontal",
                    "left": "center",
                    "bottom": 0,
                },
                "series": [
                    {
                        "type": "heatmap",
                        "label": {"show": True},
                        "encode": {"x": "Prediccion", "y": "Real", "value": "Conteo"},
                    }
                ],
            },
            height=340,
            alt=f"Matriz de confusion de {selected_eval.name} sobre {bundle.dataset_size} granos",
        )

with rep_col:
    with st.container(border=True):
        st.markdown(f"**Metricas por clase — {selected_eval.name}**")
        rep_df = selected_eval.report_df.copy()
        rep_df["Categoria"] = rep_df["Categoria"].map(lambda c: CATEGORY_DISPLAY.get(c, c))
        st.dataframe(
            rep_df,
            hide_index=True,
            height=300,
            alt=f"Precision, recall y F1-score por categoria para {selected_eval.name}",
            column_config={
                "Categoria": st.column_config.TextColumn("Categoria"),
                "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                "F1-Score": st.column_config.NumberColumn("F1-Score", format="percent"),
                "Soporte": st.column_config.NumberColumn("Granos", format="%d"),
            },
        )

# Feature importance including GLCM texture + Visual bank samples
st.subheader("Importancia de caracteristicas (incluyendo textura GLCM) y banco visual", anchor=False)
imp_col, bank_col = st.columns([1.15, 1.0])

with imp_col:
    with st.container(border=True):
        st.markdown("**Top 12 caracteristicas mas influyentes (Random Forest)**")
        top_imp = bundle.feature_importance_df.head(12).iloc[::-1].copy()
        top_imp["ImportanciaPct"] = (top_imp["Importancia"] * 100.0).round(2)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 145, "right": 25, "top": 15, "bottom": 30},
                "dataset": {"source": top_imp[["Caracteristica", "ImportanciaPct"]]},
                "xAxis": {"type": "value", "name": "%"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "ImportanciaPct", "y": "Caracteristica"},
                    }
                ],
            },
            height=360,
            alt="Ranking de las 12 caracteristicas mas importantes del modelo Random Forest",
        )

with bank_col:
    with st.container(border=True):
        st.markdown("**Ejemplos del banco etiquetado**")
        if config.examples_dir.exists():
            cat_cols = st.columns(len(CATEGORIES))
            for idx_cat, cat in enumerate(CATEGORIES):
                ex_file = config.examples_dir / f"{cat}_1.png"
                with cat_cols[idx_cat]:
                    if ex_file.exists():
                        st.image(
                            str(ex_file),
                            caption=CATEGORY_DISPLAY[cat],
                            alt=f"Ejemplo visual de grano clasificado como {CATEGORY_DISPLAY[cat]}",
                            width="stretch",
                        )
        st.caption(
            "El banco contiene 600 granos medidos con el mismo extractor (morfologia, HSV y GLCM) "
            "para garantizar coherencia entre entrenamiento e inferencia."
        )
