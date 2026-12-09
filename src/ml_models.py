"""Machine learning training, cross-validation, and comparison against rule-based classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CATEGORIES, AppConfig, MLParams, RuleThresholds
from src.rules import classify_dataframe_rules
from src.vision import FEATURE_COLUMNS


@dataclass
class ModelEvaluation:
    """Evaluation summary for one classification method."""

    name: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    confusion: np.ndarray
    report_df: pd.DataFrame
    cv_predictions: list[str]


@dataclass
class CoffeeModelBundle:
    """Trained k-NN and Random Forest pipelines plus evaluation benchmarks."""

    feature_columns: list[str]
    categories: tuple[str, ...]
    knn_pipeline: Pipeline
    rf_pipeline: Pipeline
    evaluations: dict[str, ModelEvaluation]
    comparison_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    dataset_size: int


def _build_report_df(y_true: list[str], y_pred: list[str]) -> pd.DataFrame:
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(CATEGORIES),
        output_dict=True,
        zero_division=0,
    )
    rows: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        metrics = report_dict[cat]
        rows.append(
            {
                "Categoria": cat,
                "Precision": float(metrics["precision"]),
                "Recall": float(metrics["recall"]),
                "F1-Score": float(metrics["f1-score"]),
                "Soporte": int(metrics["support"]),
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate_models(
    dataset_df: pd.DataFrame,
    ml_params: MLParams,
    rule_thresholds: RuleThresholds,
) -> CoffeeModelBundle:
    """Train k-NN and Random Forest with stratified cross-validation and compare against rules."""
    x_df = dataset_df[FEATURE_COLUMNS].astype(np.float64)
    y = dataset_df["label"].astype(str).tolist()

    cv = StratifiedKFold(
        n_splits=ml_params.cv_folds,
        shuffle=True,
        random_state=ml_params.random_state,
    )

    knn_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=ml_params.knn_n_neighbors,
                    weights="distance",
                ),
            ),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=ml_params.rf_n_estimators,
                    max_depth=ml_params.rf_max_depth,
                    random_state=ml_params.random_state,
                    n_jobs=-1,
                ),
            )
        ]
    )

    # Cross-validated out-of-fold predictions
    knn_cv_preds = cross_val_predict(knn_pipeline, x_df, y, cv=cv).tolist()
    rf_cv_preds = cross_val_predict(rf_pipeline, x_df, y, cv=cv).tolist()
    rules_preds, _ = classify_dataframe_rules(dataset_df, rule_thresholds)

    # Fit final models on full labeled bank for sample inference
    knn_pipeline.fit(x_df, y)
    rf_pipeline.fit(x_df, y)

    evaluations: dict[str, ModelEvaluation] = {}
    comp_rows: list[dict[str, Any]] = []
    for key, display_name, preds in [
        ("reglas", "Reglas del nucleo", rules_preds),
        ("knn", f"k-NN (k={ml_params.knn_n_neighbors})", knn_cv_preds),
        ("random_forest", f"Random Forest ({ml_params.rf_n_estimators} arb.)", rf_cv_preds),
    ]:
        acc = float(accuracy_score(y, preds))
        macro_f1 = float(f1_score(y, preds, labels=list(CATEGORIES), average="macro", zero_division=0))
        weighted_f1 = float(
            f1_score(y, preds, labels=list(CATEGORIES), average="weighted", zero_division=0)
        )
        cm = confusion_matrix(y, preds, labels=list(CATEGORIES))
        report_df = _build_report_df(y, preds)
        evaluations[key] = ModelEvaluation(
            name=display_name,
            accuracy=acc,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            confusion=cm,
            report_df=report_df,
            cv_predictions=preds,
        )
        comp_rows.append(
            {
                "Metodo": display_name,
                "Exactitud (Accuracy)": acc,
                "F1 Macro": macro_f1,
                "F1 Ponderado": weighted_f1,
                "Evaluacion": (
                    "Umbrales explicitos" if key == "reglas" else f"Validacion cruzada ({ml_params.cv_folds}-fold)"
                ),
            }
        )

    comparison_df = pd.DataFrame(comp_rows)

    rf_estimator = rf_pipeline.named_steps["rf"]
    importance_df = (
        pd.DataFrame(
            {
                "Caracteristica": FEATURE_COLUMNS,
                "Importancia": rf_estimator.feature_importances_.astype(float),
            }
        )
        .sort_values("Importancia", ascending=False)
        .reset_index(drop=True)
    )

    return CoffeeModelBundle(
        feature_columns=list(FEATURE_COLUMNS),
        categories=CATEGORIES,
        knn_pipeline=knn_pipeline,
        rf_pipeline=rf_pipeline,
        evaluations=evaluations,
        comparison_df=comparison_df,
        feature_importance_df=importance_df,
        dataset_size=len(dataset_df),
    )


def save_model_bundle(bundle: CoffeeModelBundle, config: AppConfig) -> None:
    """Persist trained model bundle to disk."""
    config.model_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.model_bundle_path)


def load_or_train_model_bundle(
    dataset_df: pd.DataFrame,
    config: AppConfig,
    force_retrain: bool = False,
) -> CoffeeModelBundle:
    """Load cached model bundle if matching dataset size, otherwise train and save."""
    if config.model_bundle_path.exists() and not force_retrain:
        bundle: CoffeeModelBundle = joblib.load(config.model_bundle_path)
        if bundle.dataset_size == len(dataset_df):
            return bundle

    bundle = train_and_evaluate_models(
        dataset_df=dataset_df,
        ml_params=config.ml,
        rule_thresholds=config.rules,
    )
    save_model_bundle(bundle, config)
    return bundle


def predict_sample_with_ml(
    grains_df: pd.DataFrame,
    bundle: CoffeeModelBundle,
) -> tuple[list[str], list[float], list[str], list[float]]:
    """Predict grain categories and confidence scores using k-NN and Random Forest."""
    if grains_df.empty:
        return [], [], [], []

    x_sample = grains_df[bundle.feature_columns].astype(np.float64)

    knn_preds = bundle.knn_pipeline.predict(x_sample).tolist()
    knn_probs = bundle.knn_pipeline.predict_proba(x_sample).max(axis=1).tolist()

    rf_preds = bundle.rf_pipeline.predict(x_sample).tolist()
    rf_probs = bundle.rf_pipeline.predict_proba(x_sample).max(axis=1).tolist()

    return knn_preds, knn_probs, rf_preds, rf_probs
