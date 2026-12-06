"""Module 12: Stress Testing and Reproducible Benchmarking Suite.

Executes reproducible model comparisons, controlled test-time Gaussian sensor
noise stress curves, real subgroup/regime-shift evaluations (e.g., stable vs.
transient cycles in UCI 447, L/M/H types in AI4I, fault types in TEP), and
sensor-group dropout resilience tests. Never fabricates benchmark numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from causaltwin.datasets import DatasetBundle
from causaltwin.prediction.models import _build_preprocessor, _candidate_estimators
from causaltwin.prediction.splits import LeakageFreeSplit, build_prediction_task


@dataclass(frozen=True)
class ModelBenchmarkRow:
    """Reproducible model comparison row with timing and discrimination metrics."""

    model_name: str
    roc_auc: float
    pr_auc: float
    f1: float
    balanced_accuracy: float
    brier_score: float
    fit_seconds: float
    predict_ms_per_1k: float


@dataclass(frozen=True)
class NoiseStressPoint:
    """Performance of the winning model under controlled test-time Gaussian noise."""

    noise_sigma: float
    roc_auc: float
    pr_auc: float
    f1: float
    balanced_accuracy: float
    pr_auc_retention_pct: float


@dataclass(frozen=True)
class SubgroupStressRow:
    """Performance evaluated on a real empirical subgroup of the holdout set."""

    subgroup_name: str
    sample_count: int
    positive_count: int
    roc_auc: float | None
    pr_auc: float | None
    f1: float
    balanced_accuracy: float | None
    note: str


@dataclass(frozen=True)
class SensorDropoutRow:
    """Performance impact when a physical sensor group freezes at training mean."""

    dropped_group: str
    dropped_feature_count: int
    roc_auc: float
    pr_auc: float
    f1: float
    balanced_accuracy: float
    pr_auc_drop: float


@dataclass
class BenchmarkExperimentReport:
    """Complete reproducible experimental configuration and stress-test results."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    split_strategy: str
    best_model_name: str
    robustness_retention_pct: float
    experiment_config: dict[str, Any]
    model_comparison: list[ModelBenchmarkRow]
    noise_stress_curve: list[NoiseStressPoint]
    subgroup_robustness: list[SubgroupStressRow]
    sensor_dropout_stress: list[SensorDropoutRow]
    limitations: list[str]
    executed_at_utc: str


def _safe_auc_metrics(y_true: np.ndarray, probs: np.ndarray) -> tuple[float | None, float | None]:
    if len(np.unique(y_true)) < 2:
        return None, None
    return (
        round(float(roc_auc_score(y_true, probs)), 4),
        round(float(average_precision_score(y_true, probs)), 4),
    )


def _evaluate_subgroups(
    bundle: DatasetBundle,
    split: LeakageFreeSplit,
    best_pipe: Pipeline,
) -> list[SubgroupStressRow]:
    test_meta = bundle.df.iloc[split.test_indices].reset_index(drop=True)
    probs = best_pipe.predict_proba(split.X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    y_test = split.y_test

    if bundle.dataset_id == "uci_hydraulic_447":
        groups = [
            ("Steady-state cycles (stable_flag = 0)", test_meta["stable_flag"].to_numpy() == 0),
            ("Transient / unstable cycles (stable_flag = 1)", test_meta["stable_flag"].to_numpy() == 1),
        ]
    elif bundle.dataset_id == "ai4i_2020":
        groups = [
            (f"Product Type {variant}", (test_meta["Type"] == variant).to_numpy())
            for variant in ("L", "M", "H")
        ]
    elif bundle.dataset_id == "tep_benchmark":
        # Group TEP test records into pre-fault/normal baseline vs early vs late fault periods
        is_normal = (test_meta["fault_id"] == 0) | (test_meta["sample_idx"] <= 160)
        is_early = (test_meta["fault_id"] > 0) & (test_meta["sample_idx"] > 160) & (test_meta["sample_idx"] <= 360)
        is_late = (test_meta["fault_id"] > 0) & (test_meta["sample_idx"] > 360)
        groups = [
            ("Fault-free / Pre-fault baseline (d00_te & sample<=160)", is_normal.to_numpy()),
            ("Early fault onset window (sample 161-360)", is_early.to_numpy()),
            ("Sustained fault window (sample 361-960)", is_late.to_numpy()),
        ]
    else:
        return []

    rows: list[SubgroupStressRow] = []
    for name, mask in groups:
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        y_sub = y_test[mask]
        p_sub = probs[mask]
        pred_sub = preds[mask]
        roc, pr = _safe_auc_metrics(y_sub, p_sub)
        f1 = round(float(f1_score(y_sub, pred_sub, zero_division=0)), 4)
        bal_acc = (
            round(float(balanced_accuracy_score(y_sub, pred_sub)), 4)
            if len(np.unique(y_sub)) >= 2
            else None
        )
        note = (
            "Both classes present"
            if roc is not None
            else f"Single class only (positives={int(y_sub.sum())}/{cnt}); AUC undefined"
        )
        rows.append(
            SubgroupStressRow(
                subgroup_name=name,
                sample_count=cnt,
                positive_count=int(y_sub.sum()),
                roc_auc=roc,
                pr_auc=pr,
                f1=f1,
                balanced_accuracy=bal_acc,
                note=note,
            )
        )
    return rows


def _sensor_dropout_groups(dataset_id: str, feature_columns: list[str]) -> dict[str, list[str]]:
    if dataset_id == "uci_hydraulic_447":
        return {
            "Pressure sensors (PS1-PS6)": [c for c in feature_columns if c.startswith("PS")],
            "Temperature sensors (TS1-TS4)": [c for c in feature_columns if c.startswith("TS")],
            "Cooling virtual channels (CE, CP)": [c for c in feature_columns if c.startswith(("CE_", "CP_"))],
            "Volume flow sensors (FS1-FS2)": [c for c in feature_columns if c.startswith("FS")],
            "Motor power & vibration (EPS1, VS1)": [c for c in feature_columns if c.startswith(("EPS1_", "VS1_"))],
        }
    if dataset_id == "ai4i_2020":
        return {
            "Thermal channels (Air/Process temp)": ["Air temperature [K]", "Process temperature [K]"],
            "Mechanical load (Speed, Torque)": ["Rotational speed [rpm]", "Torque [Nm]"],
            "Tool wear [min]": ["Tool wear [min]"],
        }
    if dataset_id == "tep_benchmark":
        return {
            "Manipulated valves (XMV_1..11)": [c for c in feature_columns if c.startswith("XMV_")],
            "Reactor/Separator temps (XMEAS_9,11,18,21,22)": [
                c for c in ("XMEAS_9", "XMEAS_11", "XMEAS_18", "XMEAS_21", "XMEAS_22") if c in feature_columns
            ],
            "Pressures & compressor (XMEAS_7,13,16,20)": [
                c for c in ("XMEAS_7", "XMEAS_13", "XMEAS_16", "XMEAS_20") if c in feature_columns
            ],
        }
    return {}


def run_benchmark_experiment(
    bundle: DatasetBundle,
    task_name: str | None = None,
    noise_levels: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0),
    seed: int = 42,
) -> BenchmarkExperimentReport:
    """Execute reproducible model benchmark and stress tests on real holdout data."""
    split = build_prediction_task(bundle, task_name=task_name)
    rng = np.random.default_rng(seed)

    # 1. Reproducible model comparison with exact fit/inference timing
    benchmark_rows: list[ModelBenchmarkRow] = []
    pipelines: dict[str, Pipeline] = {}
    for model_name, estimator in _candidate_estimators(split.y_train).items():
        pipe = Pipeline(
            [("preprocess", _build_preprocessor(split.X_train)), ("clf", estimator)]
        )
        t0 = time.perf_counter()
        pipe.fit(split.X_train, split.y_train)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = pipe.predict_proba(split.X_test)[:, 1]
        pred_sec = time.perf_counter() - t1
        preds = (probs >= 0.5).astype(int)

        benchmark_rows.append(
            ModelBenchmarkRow(
                model_name=model_name,
                roc_auc=round(float(roc_auc_score(split.y_test, probs)), 4),
                pr_auc=round(float(average_precision_score(split.y_test, probs)), 4),
                f1=round(float(f1_score(split.y_test, preds, zero_division=0)), 4),
                balanced_accuracy=round(float(balanced_accuracy_score(split.y_test, preds)), 4),
                brier_score=round(float(brier_score_loss(split.y_test, probs)), 4),
                fit_seconds=round(float(fit_sec), 3),
                predict_ms_per_1k=round(float((pred_sec / max(1, len(split.X_test))) * 1000.0 * 1000.0), 2),
            )
        )
        pipelines[model_name] = pipe

    best_row = max(benchmark_rows, key=lambda r: (r.pr_auc, r.roc_auc))
    best_pipe = pipelines[best_row.model_name]
    baseline_pr = max(best_row.pr_auc, 1e-6)

    # 2. Controlled test-time Gaussian sensor noise stress test
    num_cols = [c for c in split.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]
    train_stds = split.X_train[num_cols].std(ddof=1).replace(0.0, 1e-6).to_numpy(dtype=np.float64)
    train_means = split.X_train[num_cols].mean().to_dict()

    noise_curve: list[NoiseStressPoint] = []
    for sigma in noise_levels:
        X_noisy = split.X_test.copy()
        if sigma > 0.0:
            noise = rng.normal(
                loc=0.0,
                scale=sigma * train_stds,
                size=(len(X_noisy), len(num_cols)),
            )
            X_noisy[num_cols] = X_noisy[num_cols].to_numpy(dtype=np.float64) + noise
        probs_n = best_pipe.predict_proba(X_noisy)[:, 1]
        preds_n = (probs_n >= 0.5).astype(int)
        pr_n = float(average_precision_score(split.y_test, probs_n))
        noise_curve.append(
            NoiseStressPoint(
                noise_sigma=float(sigma),
                roc_auc=round(float(roc_auc_score(split.y_test, probs_n)), 4),
                pr_auc=round(pr_n, 4),
                f1=round(float(f1_score(split.y_test, preds_n, zero_division=0)), 4),
                balanced_accuracy=round(float(balanced_accuracy_score(split.y_test, preds_n)), 4),
                pr_auc_retention_pct=round((pr_n / baseline_pr) * 100.0, 2),
            )
        )

    moderate_pts = [p.pr_auc_retention_pct for p in noise_curve if 0.0 < p.noise_sigma <= 0.5]
    robustness_retention = round(float(np.mean(moderate_pts)) if moderate_pts else 100.0, 2)

    # 3. Empirical subgroup / regime-shift stress evaluation
    subgroup_rows = _evaluate_subgroups(bundle, split, best_pipe)

    # 4. Sensor-group dropout (frozen sensor) stress evaluation
    dropout_rows: list[SensorDropoutRow] = []
    for grp_name, cols in _sensor_dropout_groups(split.dataset_id, split.feature_columns).items():
        if not cols:
            continue
        X_drop = split.X_test.copy()
        for col in cols:
            if col in train_means:
                X_drop[col] = train_means[col]
        probs_d = best_pipe.predict_proba(X_drop)[:, 1]
        preds_d = (probs_d >= 0.5).astype(int)
        pr_d = float(average_precision_score(split.y_test, probs_d))
        dropout_rows.append(
            SensorDropoutRow(
                dropped_group=grp_name,
                dropped_feature_count=len(cols),
                roc_auc=round(float(roc_auc_score(split.y_test, probs_d)), 4),
                pr_auc=round(pr_d, 4),
                f1=round(float(f1_score(split.y_test, preds_d, zero_division=0)), 4),
                balanced_accuracy=round(float(balanced_accuracy_score(split.y_test, preds_d)), 4),
                pr_auc_drop=round(best_row.pr_auc - pr_d, 4),
            )
        )
    dropout_rows.sort(key=lambda r: r.pr_auc_drop, reverse=True)

    return BenchmarkExperimentReport(
        dataset_id=split.dataset_id,
        data_origin_type=split.data_origin_type,
        task_name=split.task_name,
        split_strategy=split.split_strategy,
        best_model_name=best_row.model_name,
        robustness_retention_pct=robustness_retention,
        experiment_config={
            "random_seed": seed,
            "noise_sigma_levels": list(noise_levels),
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "feature_count": int(len(split.feature_columns)),
            "dropout_replacement_policy": "training_mean_freeze",
        },
        model_comparison=benchmark_rows,
        noise_stress_curve=noise_curve,
        subgroup_robustness=subgroup_rows,
        sensor_dropout_stress=dropout_rows,
        limitations=[
            "Gaussian noise and sensor-freeze perturbations test model resilience on held-out test records; they do not simulate unrecorded hardware failure physics.",
            f"Data origin: {split.data_origin_type}.",
        ],
        executed_at_utc=datetime.now(timezone.utc).isoformat(),
    )
