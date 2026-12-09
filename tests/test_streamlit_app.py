"""Headless AppTest UI tests for all pages of the coffee classifier app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_all_pages_render_and_interact_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert len(at.metric) >= 5
    assert len(at.dataframe) >= 1
    assert len(at.echarts_chart) >= 2

    # Switch classifier on main sample analysis page
    at.segmented_control(key="active_classifier").set_value("Reglas del nucleo").run()
    assert not at.exception

    # Navigate to rule histograms page
    at.switch_page("app_pages/histogramas_reglas.py").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 4
    assert len(at.table) >= 1

    # Navigate to ML models & comparison page
    at.switch_page("app_pages/modelos_ml.py").run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.echarts_chart) >= 3
    at.segmented_control(key="ml_inspect_method").set_value("k-NN").run()
    assert not at.exception
