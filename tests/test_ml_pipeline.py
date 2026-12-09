"""Tests for >=500-grain dataset, k-NN, Random Forest, CV, and comparison against rules."""

from __future__ import annotations

from src.config import CATEGORIES, load_config
from src.dataset_generator import generate_labeled_grain_bank
from src.ml_models import load_or_train_model_bundle, predict_sample_with_ml


def test_dataset_has_at_least_500_balanced_grains():
    cfg = load_config()
    df = generate_labeled_grain_bank(cfg, force=False)
    assert len(df) >= 500
    assert set(df["label"].unique()) == set(CATEGORIES)
    counts = df["label"].value_counts()
    for cat in CATEGORIES:
        assert counts[cat] >= 100


def test_ml_models_cross_validation_and_comparison():
    cfg = load_config()
    df = generate_labeled_grain_bank(cfg, force=False)
    bundle = load_or_train_model_bundle(df, cfg, force_retrain=False)

    assert set(bundle.evaluations.keys()) == {"reglas", "knn", "random_forest"}
    assert len(bundle.comparison_df) == 3

    rf_eval = bundle.evaluations["random_forest"]
    knn_eval = bundle.evaluations["knn"]
    rules_eval = bundle.evaluations["reglas"]

    assert rf_eval.accuracy >= 0.90
    assert knn_eval.accuracy >= 0.90
    assert rules_eval.accuracy >= 0.75
    assert rf_eval.confusion.shape == (5, 5)
    assert len(rf_eval.report_df) == 5

    knn_p, knn_prob, rf_p, rf_prob = predict_sample_with_ml(df.head(10), bundle)
    assert len(knn_p) == 10
    assert len(rf_p) == 10
    assert all(0.0 <= p <= 1.0 for p in knn_prob + rf_prob)
