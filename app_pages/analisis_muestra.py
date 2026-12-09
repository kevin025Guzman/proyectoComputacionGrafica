"""Sample coffee inspection page: Otsu, morphology, distance transform, watershed, classification, and reports."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import CATEGORIES, CATEGORY_DESCRIPTIONS, CATEGORY_DISPLAY, CATEGORY_HEX, VisionParams
from src.ml_models import predict_sample_with_ml
from src.reporting import (
    build_category_summary,
    build_sample_csv_bytes,
    build_sample_excel_bytes,
)
from src.rules import classify_dataframe_rules
from src.ui_helpers import (
    bgr_to_rgb,
    get_app_config,
    get_labeled_dataset,
    get_model_bundle,
    list_sample_images,
)
from src.vision import analyze_sample_image, draw_annotated_result

config = get_app_config()
dataset_df = get_labeled_dataset(config)
bundle = get_model_bundle(config, len(dataset_df))
sample_options = list_sample_images(config.samples_dir)

# Sidebar controls for capture calibration and vision parameters
with st.sidebar:
    st.subheader("Fuente de captura", anchor=False)
    source_mode = st.segmented_control(
        "Origen de imagen",
        ["Muestra incluida", "Subir foto", "Camara"],
        default="Muestra incluida",
        key="sample_source_mode",
    )

    uploaded_file = None
    camera_photo = None
    selected_sample_label = None

    if source_mode == "Muestra incluida":
        if sample_options:
            selected_sample_label = st.selectbox(
                "Fotografia de ejemplo",
                list(sample_options.keys()),
                key="sample_builtin_choice",
            )
        else:
            st.warning("No hay muestras incluidas en la carpeta configurada.", icon=":material/warning:")
    elif source_mode == "Subir foto":
        uploaded_file = st.file_uploader(
            "Subir fotografia de muestra",
            type=["png", "jpg", "jpeg", "bmp"],
            key="sample_file_uploader",
        )
    else:
        camera_photo = st.camera_input("Capturar muestra con camara", key="sample_camera_input")

    st.divider()
    st.subheader("Calibracion y vision", anchor=False)
    bg_mode = st.segmented_control(
        "Fondo de bandeja",
        ["auto", "claro", "oscuro"],
        default=config.vision.background_mode if config.vision.background_mode in {"auto", "claro", "oscuro"} else "auto",
        key="vision_bg_mode",
    )
    use_auto_scale = st.toggle(
        "Detectar referencia de escala",
        value=config.vision.auto_detect_scale_marker,
        key="vision_auto_scale",
        help="Busca automaticamente el cuadro de calibracion azul/cian de tamano conocido.",
    )
    manual_px_per_mm = None
    if not use_auto_scale:
        manual_px_per_mm = st.number_input(
            "Escala manual (px/mm)",
            min_value=1.0,
            max_value=80.0,
            value=float(config.vision.default_px_per_mm),
            step=0.5,
            key="vision_manual_px_mm",
        )

    morph_open_k = st.slider(
        "Kernel apertura morfologica (px)",
        min_value=3,
        max_value=11,
        value=int(config.vision.morph_open_kernel) | 1,
        step=2,
        key="vision_open_k",
    )
    morph_close_k = st.slider(
        "Kernel cierre morfologico (px)",
        min_value=3,
        max_value=15,
        value=int(config.vision.morph_close_kernel) | 1,
        step=2,
        key="vision_close_k",
    )
    watershed_ratio = st.slider(
        "Umbral transformada de distancia",
        min_value=0.20,
        max_value=0.70,
        value=float(config.vision.watershed_dist_ratio),
        step=0.02,
        key="vision_ws_ratio",
        help="Controla la separacion de granos pegados mediante picos de distancia para watershed.",
    )
    min_area_px = st.number_input(
        "Area minima de grano (px²)",
        min_value=50,
        max_value=2000,
        value=int(config.vision.min_grain_area_px),
        step=20,
        key="vision_min_area",
    )

# Load BGR image from active source
image_bgr: np.ndarray | None = None
sample_name = "Muestra"

if source_mode == "Muestra incluida" and selected_sample_label is not None:
    sample_path = sample_options[selected_sample_label]
    image_bgr = cv2.imread(str(sample_path))
    sample_name = sample_path.name
elif source_mode == "Subir foto" and uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    sample_name = uploaded_file.name
elif source_mode == "Camara" and camera_photo is not None:
    file_bytes = np.frombuffer(camera_photo.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    sample_name = "captura_camara.jpg"

if image_bgr is None:
    st.info(
        "Selecciona una muestra incluida en la barra lateral, sube una fotografia o toma una captura para iniciar el analisis.",
        title="Esperando fotografia de muestra",
        icon=":material/add_a_photo:",
    )
    st.stop()

# Active classifier toolbar
with st.container(horizontal=True, vertical_alignment="center"):
    classifier_choice = st.segmented_control(
        "Metodo de clasificacion",
        ["Random Forest", "k-NN", "Reglas del nucleo"],
        key="active_classifier",
    )

active_params = VisionParams(
    scale_reference_mm=config.vision.scale_reference_mm,
    default_px_per_mm=config.vision.default_px_per_mm,
    auto_detect_scale_marker=use_auto_scale,
    background_mode=bg_mode or "auto",
    gaussian_blur_kernel=config.vision.gaussian_blur_kernel,
    morph_open_kernel=morph_open_k,
    morph_close_kernel=morph_close_k,
    morph_iterations=config.vision.morph_iterations,
    watershed_dist_ratio=watershed_ratio,
    min_grain_area_px=int(min_area_px),
    max_grain_area_px=config.vision.max_grain_area_px,
)

vision_res = analyze_sample_image(
    image_bgr,
    params=active_params,
    manual_px_per_mm=manual_px_per_mm,
    broca_max_spot_area=config.rules.brocado_dark_spot_max_area,
)

grains_df = vision_res.grains_df.copy()

if grains_df.empty:
    st.warning(
        "No se detectaron granos validos con los parametros actuales. Ajusta el modo de fondo o el area minima en la barra lateral.",
        title="Sin granos detectados",
        icon=":material/warning:",
    )
    st.image(
        bgr_to_rgb(image_bgr),
        caption="Fotografia cargada sin granos segmentados",
        alt="Fotografia original de la muestra sin granos detectados tras la segmentacion",
        width="stretch",
    )
    st.stop()

# Run all 3 classifiers so user can inspect and compare agreements
rules_preds, rules_reasons = classify_dataframe_rules(grains_df, config.rules)
knn_preds, knn_probs, rf_preds, rf_probs = predict_sample_with_ml(grains_df, bundle)

grains_df["pred_reglas"] = rules_preds
grains_df["razon_reglas"] = rules_reasons
grains_df["pred_knn"] = knn_preds
grains_df["confianza_knn"] = knn_probs
grains_df["pred_rf"] = rf_preds
grains_df["confianza_rf"] = rf_probs

if classifier_choice == "Reglas del nucleo":
    active_preds = rules_preds
elif classifier_choice == "k-NN":
    active_preds = knn_preds
else:
    active_preds = rf_preds

grains_df["clasificacion_activa"] = active_preds
grains_df["categoria_etiqueta"] = [CATEGORY_DISPLAY[c] for c in active_preds]

annotated_bgr = draw_annotated_result(vision_res, active_preds)
summary_df = build_category_summary(grains_df, active_column="clasificacion_activa")

total_grains = len(grains_df)
good_count = int((grains_df["clasificacion_activa"] == "bueno").sum())
defect_count = total_grains - good_count
defect_pct = (defect_count / total_grains) * 100.0
good_pct = (good_count / total_grains) * 100.0

defect_rows = summary_df[(summary_df["Codigo"] != "bueno") & (summary_df["Conteo"] > 0)]
top_defect = (
    defect_rows.sort_values("Conteo", ascending=False).iloc[0]["Categoria"]
    if not defect_rows.empty
    else "Ninguno"
)

# KPI row
with st.container(horizontal=True):
    st.metric(
        "Granos analizados",
        f"{total_grains}",
        border=True,
        help="Total de granos individuales separados tras Otsu, morfologia y watershed.",
    )
    st.metric(
        "Granos buenos",
        f"{good_count} ({good_pct:.1f}%)",
        border=True,
        help="Granos clasificados en la categoria 'bueno'.",
    )
    st.metric(
        "Porcentaje de defectos",
        f"{defect_pct:.1f}%",
        f"{defect_count} granos defectuosos",
        delta_color="inverse" if defect_count > 0 else "off",
        border=True,
        help="Proporcion de granos con defecto (negro, brocado, quebrado o manchado).",
    )
    st.metric(
        "Defecto predominante",
        top_defect,
        border=True,
        help="Categoria de defecto con mayor conteo en la muestra.",
    )
    st.metric(
        "Calibracion de escala",
        f"{vision_res.scale.px_per_mm:.1f} px/mm",
        border=True,
        help=vision_res.scale.method,
    )

# Visual pipeline inspection
st.subheader("Inspeccion visual del pipeline de vision", anchor=False)
tab_annot, tab_otsu, tab_watershed = st.tabs(
    ["Resultado anotado", "Otsu y morfologia", "Distancia y watershed"],
    on_change="rerun",
)

with tab_annot:
    col_img, col_legend = st.columns([3, 1], vertical_alignment="top")
    with col_img:
        st.image(
            bgr_to_rgb(annotated_bgr),
            caption=f"Clasificacion activa ({classifier_choice}) sobre {sample_name}",
            alt=(
                f"Imagen de la muestra {sample_name} con {total_grains} granos etiquetados "
                f"por ID y categoria usando {classifier_choice}"
            ),
            width="stretch",
        )
    with col_legend:
        with st.container(border=True):
            st.markdown("**Categorias de cafe**")
            for cat in CATEGORIES:
                cnt = int(summary_df.loc[summary_df["Codigo"] == cat, "Conteo"].iloc[0])
                pct = float(summary_df.loc[summary_df["Codigo"] == cat, "Porcentaje"].iloc[0]) * 100.0
                st.markdown(f"**{CATEGORY_DISPLAY[cat]}**: {cnt} ({pct:.1f}%)")
                st.caption(CATEGORY_DESCRIPTIONS[cat])

if tab_otsu.open:
    with tab_otsu:
        c1, c2 = st.columns(2)
        with c1:
            st.image(
                vision_res.otsu_mask,
                caption="Umbralizacion automatica de Otsu",
                alt="Mascara binaria inicial obtenida con el metodo de umbralizacion de Otsu",
                width="stretch",
            )
        with c2:
            st.image(
                vision_res.morph_mask,
                caption="Mascara limpia tras apertura y cierre morfologico",
                alt="Mascara binaria refinada tras operaciones morfologicas de apertura y cierre",
                width="stretch",
            )

if tab_watershed.open:
    with tab_watershed:
        c1, c2 = st.columns(2)
        with c1:
            st.image(
                bgr_to_rgb(vision_res.distance_map_vis),
                caption="Transformada de distancia euclidiana",
                alt="Mapa de calor de la transformada de distancia mostrando los centros de cada grano",
                width="stretch",
            )
        with c2:
            st.image(
                bgr_to_rgb(vision_res.watershed_vis),
                caption="Fronteras watershed separando granos pegados",
                alt="Fronteras del algoritmo watershed separando granos en contacto",
                width="stretch",
            )

# Charts row: Category distribution + Method comparison on this sample
st.subheader("Distribucion por categoria y comparativa en la muestra", anchor=False)
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    with st.container(border=True):
        st.markdown("**Conteo por categoria**")
        chart_df = summary_df[["Categoria", "Conteo"]].copy()
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "minInterval": 1, "name": "Granos"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Categoria", "y": "Conteo"},
                        "label": {"show": True, "position": "top"},
                    }
                ],
            },
            height=300,
            alt=(
                f"Conteo de granos por categoria para {sample_name}: "
                f"{good_count} buenos y {defect_count} defectuosos"
            ),
        )

with chart_col2:
    with st.container(border=True):
        st.markdown("**Acuerdo entre Reglas, k-NN y Random Forest**")
        method_comp_rows = []
        for cat in CATEGORIES:
            method_comp_rows.append(
                {
                    "Categoria": CATEGORY_DISPLAY[cat],
                    "Reglas": int((grains_df["pred_reglas"] == cat).sum()),
                    "k-NN": int((grains_df["pred_knn"] == cat).sum()),
                    "Random Forest": int((grains_df["pred_rf"] == cat).sum()),
                }
            )
        method_comp_df = pd.DataFrame(method_comp_rows)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": method_comp_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "minInterval": 1, "name": "Granos"},
                "series": [
                    {"type": "bar", "name": "Reglas", "encode": {"x": "Categoria", "y": "Reglas"}},
                    {"type": "bar", "name": "k-NN", "encode": {"x": "Categoria", "y": "k-NN"}},
                    {"type": "bar", "name": "Random Forest", "encode": {"x": "Categoria", "y": "Random Forest"}},
                ],
            },
            height=300,
            alt="Comparacion de conteos por categoria entre reglas del nucleo, k-NN y Random Forest",
        )

# Per-grain measurements table and downloadable CSV / Excel reports
st.subheader("Mediciones por grano y reportes descargables", anchor=False)

display_cols = [
    "grain_id",
    "categoria_etiqueta",
    "pred_reglas",
    "pred_knn",
    "pred_rf",
    "area_mm2",
    "major_axis_mm",
    "minor_axis_mm",
    "circularity",
    "solidity",
    "h_mean",
    "s_mean",
    "v_mean",
    "broca_hole_count",
    "stain_pixel_frac",
    "glcm_contrast",
    "glcm_homogeneity",
]

st.dataframe(
    grains_df[display_cols],
    hide_index=True,
    alt="Tabla de mediciones morfologicas, de color HSV y textura GLCM por cada grano detectado",
    column_config={
        "grain_id": st.column_config.NumberColumn("ID", format="%d"),
        "categoria_etiqueta": st.column_config.TextColumn("Clasificacion activa"),
        "pred_reglas": st.column_config.TextColumn("Reglas"),
        "pred_knn": st.column_config.TextColumn("k-NN"),
        "pred_rf": st.column_config.TextColumn("Random Forest"),
        "area_mm2": st.column_config.NumberColumn("Area (mm²)", format="%.2f"),
        "major_axis_mm": st.column_config.NumberColumn("Eje mayor (mm)", format="%.2f"),
        "minor_axis_mm": st.column_config.NumberColumn("Eje menor (mm)", format="%.2f"),
        "circularity": st.column_config.NumberColumn("Circularidad", format="%.3f"),
        "solidity": st.column_config.NumberColumn("Solidez", format="%.3f"),
        "h_mean": st.column_config.NumberColumn("H medio", format="%.1f"),
        "s_mean": st.column_config.NumberColumn("S medio", format="%.1f"),
        "v_mean": st.column_config.NumberColumn("V medio", format="%.1f"),
        "broca_hole_count": st.column_config.NumberColumn("Orificios broca", format="%d"),
        "stain_pixel_frac": st.column_config.NumberColumn("Mancha", format="percent"),
        "glcm_contrast": st.column_config.NumberColumn("GLCM Contraste", format="%.2f"),
        "glcm_homogeneity": st.column_config.NumberColumn("GLCM Homog.", format="%.3f"),
    },
)

csv_bytes = build_sample_csv_bytes(grains_df)
xlsx_bytes = build_sample_excel_bytes(
    grains_df=grains_df,
    summary_df=summary_df,
    sample_name=sample_name,
    cooperative_name=config.cooperative_name,
    px_per_mm=vision_res.scale.px_per_mm,
    scale_method=vision_res.scale.method,
    active_method_label=classifier_choice or "Random Forest",
)

base_stem = sample_name.rsplit(".", 1)[0]
with st.container(horizontal=True):
    st.download_button(
        "Descargar reporte CSV (Nucleo)",
        data=csv_bytes,
        file_name=f"reporte_{base_stem}.csv",
        mime="text/csv",
        icon=":material/download:",
        key="dl_csv",
    )
    st.download_button(
        "Descargar reporte Excel (Avanzado)",
        data=xlsx_bytes,
        file_name=f"reporte_{base_stem}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/table_view:",
        type="primary",
        key="dl_xlsx",
    )
