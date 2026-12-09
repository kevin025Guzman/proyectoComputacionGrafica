"""Main entrypoint for the green coffee quality vision and ML Streamlit app."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import get_app_config, get_labeled_dataset, get_model_bundle

config = get_app_config()

st.set_page_config(
    page_title=config.app_title,
    page_icon=":material/coffee:",
    layout="wide",
)

# Shared session state defaults
if "active_classifier" not in st.session_state:
    st.session_state.active_classifier = "Random Forest"

# Warm up dataset and models cleanly
dataset_df = get_labeled_dataset(config)
_ = get_model_bundle(config, len(dataset_df))

page = st.navigation(
    [
        st.Page(
            "app_pages/analisis_muestra.py",
            title="Analisis de muestra",
            icon=":material/biotech:",
            help=(
                "Sube una fotografia de cafe oro o usa una muestra incluida para segmentar "
                "granos con Otsu y watershed, clasificar las 5 categorias y descargar reportes CSV y Excel."
            ),
        ),
        st.Page(
            "app_pages/histogramas_reglas.py",
            title="Reglas e histogramas",
            icon=":material/bar_chart:",
            help=(
                "Justificacion de los umbrales de clasificacion por reglas mediante histogramas "
                "sobre el banco etiquetado de granos y simulacion de impacto."
            ),
        ),
        st.Page(
            "app_pages/modelos_ml.py",
            title="Modelos ML y comparativa",
            icon=":material/model_training:",
            help=(
                "Evaluacion de k-NN y Random Forest con validacion cruzada, matrices de confusion, "
                "metricas por clase, textura GLCM y comparacion frente a las reglas del nucleo."
            ),
        ),
    ],
    position="top",
)

with st.container(horizontal=True, vertical_alignment="center"):
    st.title(page.title, icon=page.icon, anchor=False)
    st.caption(f"{config.cooperative_name} · Banco de {len(dataset_df)} granos etiquetados")

page.run()
