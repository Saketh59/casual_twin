"""Module 13b: Experiment C (Robust Preprocessing & Causal Filtering) and
Experiment D (Separate Non-Gaussian Sensor Fault Scenarios).

Strictly distinguishes Gaussian noise from spikes, stuck sensors, missing
values, drift, and sensor-group dropouts, and blocks temporal filtering on
non-sequential / non-wall-clock datasets (AI4I 2020 and UCI 447 cycle rows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from causaltwin.benchmarking.suite import _sensor_dropout_groups
from causaltwin.prediction.models import _candidate_estimators
from causaltwin.prediction.splits import LeakageFreeSplit
from .noise_augmentation import compute_training_feature_stds


class MedianMadClipper(BaseEstimator, TransformerMixin):
    """Training-fit median/MAD outlier clipper (no test leakage)."""

    def __init__(self, n_mad: float = 4.5) -> None:
        self.n_mad = n_mad
        self.medians_: np.ndarray | None = None
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: Any = None) -> "MedianMadClipper":
        arr = np.asarray(X, dtype=np.float64)
        med = np.nanmedian(arr, axis=0)
        mad = np.nanmedian(np.abs(arr - med), axis=0)
        # Consistent normal scale: 1.4826 * MAD, floored by fallback std
        scale = 1.4826 * mad
        fallback_std = np.nanstd(arr, axis=0, ddof=1)
        scale = np.where(scale > 1e-6, scale, np.maximum(fallback_std, 1e-6))
        self.medians_ = med
        self.lower_ = med - self.n_mad * scale
        self.upper_ = med + self.n_mad * scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.lower_ is None or self.upper_ is None:
            raise RuntimeError("MedianMadClipper must be fit before transform().")
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_, self.upper_)


def build_preprocessing_transformer(
    X_train: pd.DataFrame,
    strategy: str = "standard",
) -> ColumnTransformer:
    """Build numeric + categorical preprocessor for standard or robust scaling."""
    cat_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    if strategy == "standard":
        num_pipe: Any = StandardScaler()
    elif strategy == "robust_scaler":
        num_pipe = RobustScaler()
    elif strategy == "median_clip_robust":
        num_pipe = Pipeline([("clip", MedianMadClipper(n_mad=4.5)), ("scale", RobustScaler())])
    else:
        raise ValueError(f"Unknown preprocessing strategy '{strategy}'.")

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def apply_causal_ema_by_trajectory(
    X_df: pd.DataFrame,
    numeric_cols: list[str],
    group_labels: np.ndarray,
    alpha: float = 0.5,
) -> pd.DataFrame:
    """Apply strictly backward-only causal EMA within each ordered trajectory.

    Never reads future time steps (adjust=False, causal recursive filter).
    """
    out = X_df.copy(deep=True)
    for grp in pd.unique(group_labels):
        mask = group_labels == grp
        out.loc[mask, numeric_cols] = (
            out.loc[mask, numeric_cols].ewm(alpha=alpha, adjust=False).mean()
        )
    return out


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute complete Module 13 evaluation metric dictionary."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    far = float(fp / max(1, fp + tn))
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "false_alarm_rate": round(far, 4),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@dataclass(frozen=True)
class PreprocessingExperimentRow:
    """Result row for Experiment C (robust preprocessing & causal filtering)."""

    variant_name: str
    status: str
    clean_pr_auc: float | None
    noisy_025_pr_auc: float | None
    noisy_050_pr_auc: float | None
    noisy_025_retention_pct: float | None
    noisy_050_retention_pct: float | None
    note: str


@dataclass(frozen=True)
class SensorFaultStressResult:
    """Result for one non-Gaussian sensor stress scenario (Experiment D)."""

    scenario_name: str
    status: str
    description: str
    baseline_pr_auc: float | None
    enhanced_pr_auc: float | None
    baseline_recall: float | None
    enhanced_recall: float | None
    baseline_far: float | None
    enhanced_far: float | None
    pr_auc_delta: float | None
    note: str


def evaluate_preprocessing_variants(
    split: LeakageFreeSplit,
    model_name: str,
    seed: int = 42,
    tep_train_groups: np.ndarray | None = None,
    tep_test_groups: np.ndarray | None = None,
) -> list[PreprocessingExperimentRow]:
    """Experiment C: Compare scaling/outlier strategies and (if valid) causal EMA."""
    num_cols = [c for c in split.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]
    train_stds = compute_training_feature_stds(split.X_train, num_cols)
    rng = np.random.default_rng(seed)

    noise_025 = rng.normal(0.0, 0.25 * train_stds, size=(len(split.X_test), len(num_cols)))
    noise_050 = np.random.default_rng(seed + 1).normal(
        0.0, 0.50 * train_stds, size=(len(split.X_test), len(num_cols))
    )
    X_test_025 = split.X_test.copy()
    X_test_025[num_cols] = X_test_025[num_cols].to_numpy(dtype=np.float64) + noise_025
    X_test_050 = split.X_test.copy()
    X_test_050[num_cols] = X_test_050[num_cols].to_numpy(dtype=np.float64) + noise_050

    results: list[PreprocessingExperimentRow] = []
    for prep_name in ("standard", "robust_scaler", "median_clip_robust"):
        est = _candidate_estimators(split.y_train)[model_name]
        pipe = Pipeline(
            [("preprocess", build_preprocessing_transformer(split.X_train, prep_name)), ("clf", est)]
        )
        pipe.fit(split.X_train, split.y_train)
        pr_clean = float(average_precision_score(split.y_test, pipe.predict_proba(split.X_test)[:, 1]))
        pr_025 = float(average_precision_score(split.y_test, pipe.predict_proba(X_test_025)[:, 1]))
        pr_050 = float(average_precision_score(split.y_test, pipe.predict_proba(X_test_050)[:, 1]))
        results.append(
            PreprocessingExperimentRow(
                variant_name=prep_name,
                status="evaluated",
                clean_pr_auc=round(pr_clean, 4),
                noisy_025_pr_auc=round(pr_025, 4),
                noisy_050_pr_auc=round(pr_050, 4),
                noisy_025_retention_pct=round((pr_025 / max(pr_clean, 1e-6)) * 100.0, 2),
                noisy_050_retention_pct=round((pr_050 / max(pr_clean, 1e-6)) * 100.0, 2),
                note=f"Evaluated {prep_name} on clean training data with {model_name}.",
            )
        )

    # Causal backward-only temporal EMA filtering — strictly gated by genuine time order
    if split.dataset_id == "tep_benchmark" and tep_train_groups is not None and tep_test_groups is not None:
        X_tr_ema = apply_causal_ema_by_trajectory(split.X_train, num_cols, tep_train_groups, alpha=0.5)
        X_te_clean_ema = apply_causal_ema_by_trajectory(split.X_test, num_cols, tep_test_groups, alpha=0.5)
        X_te_025_ema = apply_causal_ema_by_trajectory(X_test_025, num_cols, tep_test_groups, alpha=0.5)
        X_te_050_ema = apply_causal_ema_by_trajectory(X_test_050, num_cols, tep_test_groups, alpha=0.5)

        est_ema = _candidate_estimators(split.y_train)[model_name]
        pipe_ema = Pipeline(
            [("preprocess", build_preprocessing_transformer(X_tr_ema, "standard")), ("clf", est_ema)]
        )
        pipe_ema.fit(X_tr_ema, split.y_train)
        pr_clean = float(average_precision_score(split.y_test, pipe_ema.predict_proba(X_te_clean_ema)[:, 1]))
        pr_025 = float(average_precision_score(split.y_test, pipe_ema.predict_proba(X_te_025_ema)[:, 1]))
        pr_050 = float(average_precision_score(split.y_test, pipe_ema.predict_proba(X_te_050_ema)[:, 1]))
        results.append(
            PreprocessingExperimentRow(
                variant_name="causal_ema_alpha_0.5",
                status="evaluated",
                clean_pr_auc=round(pr_clean, 4),
                noisy_025_pr_auc=round(pr_025, 4),
                noisy_050_pr_auc=round(pr_050, 4),
                noisy_025_retention_pct=round((pr_025 / max(pr_clean, 1e-6)) * 100.0, 2),
                noisy_050_retention_pct=round((pr_050 / max(pr_clean, 1e-6)) * 100.0, 2),
                note="Backward-only causal EMA (alpha=0.5) per TEP fault trajectory; zero future readings used.",
            )
        )
    else:
        reason = (
            "Temporal filtering is Not supported on AI4I 2020 (no timestamps; interleaved L/M/H snapshots)."
            if split.dataset_id == "ai4i_2020"
            else "Cycle-to-cycle temporal filtering is Not supported on UCI Hydraulic 447 summary rows (cycle_id steps across 194 factorial blocks, not continuous wall-clock time)."
        )
        results.append(
            PreprocessingExperimentRow(
                variant_name="causal_ema_temporal_filter",
                status="not_supported",
                clean_pr_auc=None,
                noisy_025_pr_auc=None,
                noisy_050_pr_auc=None,
                noisy_025_retention_pct=None,
                noisy_050_retention_pct=None,
                note=reason,
            )
        )

    return results


def _safe_eval_pipeline(
    pipe: Pipeline,
    X_mod: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        probs = pipe.predict_proba(X_mod)[:, 1]
        return compute_classification_metrics(y_test, probs, threshold=0.5), None
    except ValueError as exc:
        return None, str(exc)


def evaluate_sensor_fault_scenarios(
    split: LeakageFreeSplit,
    baseline_pipe: Pipeline,
    enhanced_pipe: Pipeline,
    seed: int = 42,
    tep_test_groups: np.ndarray | None = None,
) -> list[SensorFaultStressResult]:
    """Experiment D: Five distinct non-Gaussian sensor stress tests on X_test."""
    num_cols = [c for c in split.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]
    train_stds = compute_training_feature_stds(split.X_train, num_cols)
    train_medians = split.X_train[num_cols].median().to_dict()
    train_means = split.X_train[num_cols].mean().to_dict()
    rng = np.random.default_rng(seed)

    scenarios: list[SensorFaultStressResult] = []

    # 1. Sudden sensor spikes (5% of test numeric readings spiked by +/- 5 * train_std)
    X_spike = split.X_test.copy()
    arr = X_spike[num_cols].to_numpy(dtype=np.float64, copy=True)
    mask = rng.random(arr.shape) < 0.05
    signs = rng.choice([-1.0, 1.0], size=arr.shape)
    arr = arr + mask * signs * (5.0 * train_stds)
    X_spike[num_cols] = arr
    b_m, _ = _safe_eval_pipeline(baseline_pipe, X_spike, split.y_test)
    e_m, _ = _safe_eval_pipeline(enhanced_pipe, X_spike, split.y_test)
    assert b_m and e_m
    scenarios.append(
        SensorFaultStressResult(
            scenario_name="sudden_spikes",
            status="evaluated",
            description="5% of test numeric readings perturbed with +/-5.0 * train_std impulse spikes.",
            baseline_pr_auc=b_m["pr_auc"],
            enhanced_pr_auc=e_m["pr_auc"],
            baseline_recall=b_m["recall"],
            enhanced_recall=e_m["recall"],
            baseline_far=b_m["false_alarm_rate"],
            enhanced_far=e_m["false_alarm_rate"],
            pr_auc_delta=round(e_m["pr_auc"] - b_m["pr_auc"], 4),
            note="Separate impulse-spike stress test.",
        )
    )

    # 2. Stuck sensor readings (freeze 20% of numeric sensors at training median)
    n_stuck = max(1, int(round(0.2 * len(num_cols))))
    stuck_cols = [num_cols[i] for i in np.linspace(0, len(num_cols) - 1, n_stuck, dtype=int)]
    X_stuck = split.X_test.copy()
    for col in stuck_cols:
        X_stuck[col] = train_medians[col]
    b_m, _ = _safe_eval_pipeline(baseline_pipe, X_stuck, split.y_test)
    e_m, _ = _safe_eval_pipeline(enhanced_pipe, X_stuck, split.y_test)
    assert b_m and e_m
    scenarios.append(
        SensorFaultStressResult(
            scenario_name="stuck_sensors",
            status="evaluated",
            description=f"{len(stuck_cols)}/{len(num_cols)} channels ({stuck_cols[:3]}...) frozen at training median.",
            baseline_pr_auc=b_m["pr_auc"],
            enhanced_pr_auc=e_m["pr_auc"],
            baseline_recall=b_m["recall"],
            enhanced_recall=e_m["recall"],
            baseline_far=b_m["false_alarm_rate"],
            enhanced_far=e_m["false_alarm_rate"],
            pr_auc_delta=round(e_m["pr_auc"] - b_m["pr_auc"], 4),
            note="Simulates latched/stuck sensor transmitters.",
        )
    )

    # 3. Missing sensor values (10% NaN in X_test — reports natively unsupported estimators honestly)
    X_nan = split.X_test.copy()
    nan_arr = X_nan[num_cols].to_numpy(dtype=np.float64, copy=True)
    nan_mask = rng.random(nan_arr.shape) < 0.10
    nan_arr[nan_mask] = np.nan
    X_nan[num_cols] = nan_arr
    b_nan, b_err = _safe_eval_pipeline(baseline_pipe, X_nan, split.y_test)
    e_nan, e_err = _safe_eval_pipeline(enhanced_pipe, X_nan, split.y_test)
    if b_nan is None or e_nan is None:
        scenarios.append(
            SensorFaultStressResult(
                scenario_name="missing_sensor_values",
                status="partially_supported",
                description="10% of test numeric readings replaced with NaN (without adding synthetic imputation).",
                baseline_pr_auc=b_nan["pr_auc"] if b_nan else None,
                enhanced_pr_auc=e_nan["pr_auc"] if e_nan else None,
                baseline_recall=b_nan["recall"] if b_nan else None,
                enhanced_recall=e_nan["recall"] if e_nan else None,
                baseline_far=b_nan["false_alarm_rate"] if b_nan else None,
                enhanced_far=e_nan["false_alarm_rate"] if e_nan else None,
                pr_auc_delta=(
                    round(e_nan["pr_auc"] - b_nan["pr_auc"], 4) if (b_nan and e_nan) else None
                ),
                note=(
                    "At least one estimator lacks native NaN handling without explicit imputation. "
                    f"baseline_err={bool(b_err)}, enhanced_err={bool(e_err)}."
                ),
            )
        )
    else:
        scenarios.append(
            SensorFaultStressResult(
                scenario_name="missing_sensor_values",
                status="evaluated",
                description="10% of test numeric readings replaced with NaN; evaluated natively by both estimators.",
                baseline_pr_auc=b_nan["pr_auc"],
                enhanced_pr_auc=e_nan["pr_auc"],
                baseline_recall=b_nan["recall"],
                enhanced_recall=e_nan["recall"],
                baseline_far=b_nan["false_alarm_rate"],
                enhanced_far=e_nan["false_alarm_rate"],
                pr_auc_delta=round(e_nan["pr_auc"] - b_nan["pr_auc"], 4),
                note="Both pipelines support NaN natively.",
            )
        )

    # 4. Sensor drift (linear ramp on ordered TEP trajectories; constant calibration offset otherwise)
    X_drift = split.X_test.copy()
    drift_arr = X_drift[num_cols].to_numpy(dtype=np.float64, copy=True)
    if split.dataset_id == "tep_benchmark" and tep_test_groups is not None:
        for grp in pd.unique(tep_test_groups):
            idx = np.flatnonzero(tep_test_groups == grp)
            ramps = np.linspace(0.0, 1.0, len(idx))[:, None] * train_stds[None, :]
            drift_arr[idx] = drift_arr[idx] + ramps
        drift_desc = "Progressive linear calibration drift (0 -> +1.0 * train_std) along each ordered TEP trajectory."
        drift_note = "Temporal ramp drift preserves TEP trajectory order."
    else:
        drift_arr = drift_arr + (0.5 * train_stds[None, :])
        drift_desc = "Uniform +0.5 * train_std calibration bias across numeric channels."
        drift_note = (
            "Progressive temporal drift across rows is not applied because "
            f"{split.dataset_id} lacks a continuous wall-clock timeline; evaluated uniform offset drift."
        )
    X_drift[num_cols] = drift_arr
    b_m, _ = _safe_eval_pipeline(baseline_pipe, X_drift, split.y_test)
    e_m, _ = _safe_eval_pipeline(enhanced_pipe, X_drift, split.y_test)
    assert b_m and e_m
    scenarios.append(
        SensorFaultStressResult(
            scenario_name="sensor_drift",
            status="evaluated",
            description=drift_desc,
            baseline_pr_auc=b_m["pr_auc"],
            enhanced_pr_auc=e_m["pr_auc"],
            baseline_recall=b_m["recall"],
            enhanced_recall=e_m["recall"],
            baseline_far=b_m["false_alarm_rate"],
            enhanced_far=e_m["false_alarm_rate"],
            pr_auc_delta=round(e_m["pr_auc"] - b_m["pr_auc"], 4),
            note=drift_note,
        )
    )

    # 5. Primary sensor-group dropout (most critical physical sensor group frozen at training mean)
    groups = _sensor_dropout_groups(split.dataset_id, split.feature_columns)
    worst_grp = None
    worst_b: dict[str, Any] | None = None
    worst_e: dict[str, Any] | None = None
    worst_drop = -1.0
    clean_b_pr = float(average_precision_score(split.y_test, baseline_pipe.predict_proba(split.X_test)[:, 1]))

    for grp_name, cols in groups.items():
        if not cols:
            continue
        X_drop = split.X_test.copy()
        for c in cols:
            if c in train_means:
                X_drop[c] = train_means[c]
        b_d, _ = _safe_eval_pipeline(baseline_pipe, X_drop, split.y_test)
        e_d, _ = _safe_eval_pipeline(enhanced_pipe, X_drop, split.y_test)
        assert b_d and e_d
        drop = clean_b_pr - b_d["pr_auc"]
        if drop > worst_drop:
            worst_drop = drop
            worst_grp = grp_name
            worst_b = b_d
            worst_e = e_d

    if worst_grp is not None and worst_b is not None and worst_e is not None:
        scenarios.append(
            SensorFaultStressResult(
                scenario_name="sensor_group_dropout",
                status="evaluated",
                description=f"Most critical sensor group '{worst_grp}' frozen at training mean.",
                baseline_pr_auc=worst_b["pr_auc"],
                enhanced_pr_auc=worst_e["pr_auc"],
                baseline_recall=worst_b["recall"],
                enhanced_recall=worst_e["recall"],
                baseline_far=worst_b["false_alarm_rate"],
                enhanced_far=worst_e["false_alarm_rate"],
                pr_auc_delta=round(worst_e["pr_auc"] - worst_b["pr_auc"], 4),
                note="Tests whether noise-augmented training reduces single-group fragility.",
            )
        )

    return scenarios
