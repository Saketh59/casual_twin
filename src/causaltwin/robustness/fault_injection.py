"""On-Demand Automated Fault Injection Engine (#19).

Evaluates predictive pipeline sensitivity to synthetic sensor faults
(Gaussian noise, frozen sensors, impulsive spikes, calibration drift, and
NaN dropout) without mutating verified datasets or claiming physical failure equivalence.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


SUPPORTED_FAULT_TYPES = (
    "gaussian_noise",
    "frozen_sensor",
    "spike_outliers",
    "bias_drift",
    "sensor_dropout",
)


def run_interactive_fault_injection(
    *,
    dataset_id: str,
    task_name: str,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray | None,
    feature_cols: list[str],
    baselines: dict[str, Any],
    train_stds: np.ndarray,
    predict_fn: Any,
    fault_type: str = "spike_outliers",
    severity: float = 0.5,
    target_channel: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Inject a reproducible sensor fault onto a copy of evaluation features and measure model impact."""
    if fault_type not in SUPPORTED_FAULT_TYPES:
        raise ValueError(f"Unsupported fault_type '{fault_type}'. Choose from {SUPPORTED_FAULT_TYPES}.")
    sev = float(severity)
    if not 0.0 <= sev <= 5.0:
        raise ValueError("severity must be between 0.0 and 5.0.")

    if target_channel and target_channel != "all":
        if target_channel not in feature_cols:
            raise ValueError(f"Channel '{target_channel}' not in model features.")
        chosen_cols = [target_channel]
    else:
        chosen_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X_eval[c])]
        if not chosen_cols:
            chosen_cols = list(feature_cols[:1])

    X_inj = X_eval.copy()
    rng = np.random.default_rng(seed)

    for col in chosen_cols:
        col_idx = feature_cols.index(col)
        col_std = float(train_stds[col_idx]) if col_idx < len(train_stds) and train_stds[col_idx] > 1e-9 else 1.0
        vals = pd.to_numeric(X_inj[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)

        if fault_type == "gaussian_noise":
            vals = vals + rng.normal(0.0, max(sev, 0.01) * col_std, size=len(vals))
        elif fault_type == "frozen_sensor":
            base_obj = baselines.get(col)
            fill_val = float(getattr(base_obj, "baseline_median", np.nanmedian(vals))) if base_obj else float(np.nanmedian(vals))
            vals = np.full(len(vals), fill_val, dtype=np.float64)
        elif fault_type == "spike_outliers":
            mask = rng.random(len(vals)) < 0.12
            vals = vals + mask * rng.normal(0.0, max(sev, 0.1) * 3.0 * col_std, size=len(vals))
        elif fault_type == "bias_drift":
            vals = vals + (sev * col_std)
        elif fault_type == "sensor_dropout":
            # Drop fraction of readings as missing NaN (or full dropout when sev >= 1.0)
            drop_frac = min(1.0, max(0.15, sev))
            mask = rng.random(len(vals)) <= drop_frac
            vals = np.where(mask, np.nan, vals)

        X_inj[col] = vals

    clean_probs = np.asarray(predict_fn(X_eval), dtype=np.float64)
    inj_probs = np.asarray(predict_fn(X_inj), dtype=np.float64)

    result: dict[str, Any] = {
        "dataset_id": dataset_id,
        "task_name": task_name,
        "fault_type": fault_type,
        "severity": round(sev, 3),
        "target_channels": chosen_cols if len(chosen_cols) <= 6 else chosen_cols[:6] + [f"+{len(chosen_cols) - 6} more"],
        "eval_samples": int(len(X_eval)),
        "clean_mean_risk": round(float(np.mean(clean_probs)), 4),
        "injected_mean_risk": round(float(np.mean(inj_probs)), 4),
        "mean_risk_shift": round(float(np.mean(inj_probs) - np.mean(clean_probs)), 4),
        "max_abs_risk_shift": round(float(np.max(np.abs(inj_probs - clean_probs))), 4),
    }

    if y_eval is not None and len(np.unique(y_eval)) == 2:
        def _cls_metrics(probs: np.ndarray) -> dict[str, float]:
            pred = (probs >= 0.5).astype(int)
            tn, fp, _, _ = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
            return {
                "pr_auc": round(float(average_precision_score(y_eval, probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_eval, probs)), 4),
                "f1": round(float(f1_score(y_eval, pred, zero_division=0)), 4),
                "false_alarm_rate": round(float(fp / max(fp + tn, 1)), 4),
            }

        cm = _cls_metrics(clean_probs)
        im = _cls_metrics(inj_probs)
        result["supervised"] = True
        result["clean_metrics"] = cm
        result["injected_metrics"] = im
        result["pr_auc_delta"] = round(im["pr_auc"] - cm["pr_auc"], 4)
        result["f1_delta"] = round(im["f1"] - cm["f1"], 4)
        result["far_delta"] = round(im["false_alarm_rate"] - cm["false_alarm_rate"], 4)
    else:
        rho, _ = spearmanr(clean_probs, inj_probs)
        result["supervised"] = False
        result["clean_high_risk_pct"] = round(100.0 * float(np.mean(clean_probs >= 0.5)), 2)
        result["injected_high_risk_pct"] = round(100.0 * float(np.mean(inj_probs >= 0.5)), 2)
        result["rank_stability_spearman"] = round(float(rho) if np.isfinite(rho) else 1.0, 4)

    result["scientific_note"] = (
        "Measures predictive pipeline sensitivity under injected synthetic telemetry faults on holdout samples; "
        "does not model unmeasured mechanical/thermal cascading physics."
    )
    return result
