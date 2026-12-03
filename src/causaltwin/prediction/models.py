"""Module 4: Predictive Model Training, Honest Evaluation, and Inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from causaltwin.datasets import DatasetBundle
from .splits import LeakageFreeSplit, build_prediction_task


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_ROOT = PROJECT_ROOT / "models" / "module4"


@dataclass(frozen=True)
class ModelMetrics:
    """Genuine out-of-sample evaluation metrics on the untouched holdout split."""

    model_name: str
    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    balanced_accuracy: float
    brier_score: float
    confusion_matrix: dict[str, int]


@dataclass
class ModelComparisonResult:
    """Full comparison summary across candidate predictive model families."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    target_description: str
    compatibility_status: str
    split_strategy: str
    train_size: int
    test_size: int
    train_positive_rate: float
    test_positive_rate: float
    excluded_columns: list[str]
    best_model_name: str
    models: list[ModelMetrics]
    trained_at_utc: str


@dataclass
class TrainedPredictor:
    """Persisted best predictive pipeline + evaluation provenance."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    target_description: str
    compatibility_status: str
    best_model_name: str
    feature_columns: list[str]
    pipeline: Pipeline
    comparison: ModelComparisonResult


def _build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _candidate_estimators(y_train: np.ndarray) -> dict[str, Any]:
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    sample_balance_note = pos / max(1, neg)
    _ = sample_balance_note

    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        ),
    }


def _evaluate_pipeline(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> ModelMetrics:
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()

    return ModelMetrics(
        model_name=model_name,
        roc_auc=round(float(roc_auc_score(y_test, probs)), 4),
        pr_auc=round(float(average_precision_score(y_test, probs)), 4),
        f1=round(float(f1_score(y_test, preds, zero_division=0)), 4),
        precision=round(float(precision_score(y_test, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_test, preds, zero_division=0)), 4),
        balanced_accuracy=round(float(balanced_accuracy_score(y_test, preds)), 4),
        brier_score=round(float(brier_score_loss(y_test, probs)), 4),
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    )


def train_and_evaluate_task(
    bundle: DatasetBundle,
    task_name: str | None = None,
    models_root: Path | None = None,
    persist: bool = True,
) -> tuple[TrainedPredictor, LeakageFreeSplit]:
    """Train candidate models on a leakage-free split and select the best by PR-AUC."""
    split = build_prediction_task(bundle, task_name=task_name)

    trained_pipelines: dict[str, Pipeline] = {}
    metrics_list: list[ModelMetrics] = []

    for model_name, estimator in _candidate_estimators(split.y_train).items():
        preprocessor = _build_preprocessor(split.X_train)
        pipe = Pipeline([("preprocess", preprocessor), ("clf", estimator)])
        pipe.fit(split.X_train, split.y_train)
        metrics = _evaluate_pipeline(model_name, pipe, split.X_test, split.y_test)
        trained_pipelines[model_name] = pipe
        metrics_list.append(metrics)

    # Select best model by PR-AUC (primary for imbalanced industrial failure risk), then ROC-AUC.
    best_metrics = max(metrics_list, key=lambda m: (m.pr_auc, m.roc_auc))
    best_pipe = trained_pipelines[best_metrics.model_name]

    comparison = ModelComparisonResult(
        dataset_id=split.dataset_id,
        data_origin_type=split.data_origin_type,
        task_name=split.task_name,
        target_description=split.target_description,
        compatibility_status=split.compatibility_status,
        split_strategy=split.split_strategy,
        train_size=int(len(split.X_train)),
        test_size=int(len(split.X_test)),
        train_positive_rate=round(float(split.y_train.mean()), 4),
        test_positive_rate=round(float(split.y_test.mean()), 4),
        excluded_columns=split.excluded_columns,
        best_model_name=best_metrics.model_name,
        models=metrics_list,
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    predictor = TrainedPredictor(
        dataset_id=split.dataset_id,
        data_origin_type=split.data_origin_type,
        task_name=split.task_name,
        target_description=split.target_description,
        compatibility_status=split.compatibility_status,
        best_model_name=best_metrics.model_name,
        feature_columns=split.feature_columns,
        pipeline=best_pipe,
        comparison=comparison,
    )

    if persist:
        root = Path(models_root) if models_root else DEFAULT_MODELS_ROOT
        task_dir = root / split.dataset_id / split.task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(predictor, task_dir / "predictor.joblib")
        (task_dir / "evaluation.json").write_text(
            json.dumps(asdict(comparison), indent=2),
            encoding="utf-8",
        )

    return predictor, split


def load_trained_predictor(
    dataset_id: str,
    task_name: str,
    models_root: Path | None = None,
) -> TrainedPredictor:
    """Load a persisted TrainedPredictor artifact from disk."""
    root = Path(models_root) if models_root else DEFAULT_MODELS_ROOT
    path = root / dataset_id / task_name / "predictor.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run Module 4 training pipeline first."
        )
    return joblib.load(path)
