"""Cached data/model loaders and shared UI helpers for the Streamlit application."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import AppConfig, load_config
from src.dataset_generator import generate_labeled_grain_bank, generate_sample_photographs
from src.ml_models import CoffeeModelBundle, load_or_train_model_bundle


@st.cache_resource
def get_app_config() -> AppConfig:
    """Load application configuration from .env once per process."""
    return load_config()


@st.cache_data(show_spinner="Cargando banco etiquetado de granos...")
def get_labeled_dataset(_config: AppConfig) -> pd.DataFrame:
    """Load or generate the >=500-grain labeled feature dataset."""
    generate_sample_photographs(_config, force=False)
    return generate_labeled_grain_bank(_config, force=False)


@st.cache_resource(show_spinner="Cargando modelos de aprendizaje automatico...")
def get_model_bundle(_config: AppConfig, dataset_size: int) -> CoffeeModelBundle:
    """Load cached k-NN and Random Forest bundle or train on the labeled bank."""
    _ = dataset_size  # Cache key invalidation when dataset row count changes
    df = get_labeled_dataset(_config)
    return load_or_train_model_bundle(df, _config, force_retrain=False)


def list_sample_images(samples_dir: Path) -> dict[str, Path]:
    """Return available built-in sample inspection photographs."""
    if not samples_dir.exists():
        return {}
    files = sorted(
        p for p in samples_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    return {p.stem.replace("_", " ").capitalize(): p for p in files}


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image array to RGB for Streamlit display."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
