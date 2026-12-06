"""Dynamic Feature & Model Drift Detection + Per-Sensor Data Trust Assessment.

Computes empirical distribution shift metrics (Population Stability Index,
two-sample Kolmogorov-Smirnov tests, standardized mean shifts) and rolling
prediction drift alongside transparent per-sensor trust indicators (missingness,
flatline/stuck behavior, and extreme outlier rates).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_sensor_trust(
    df: pd.DataFrame,
    baselines: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Evaluate empirical signal reliability (missingness, stuck/flatline, extreme spikes)."""
    out: dict[str, dict[str, Any]] = {}
    n = max(len(df), 1)
    for ch, base in baselines.items():
        if ch not in df.columns:
            continue
        ser = pd.to_numeric(df[ch], errors="coerce")
        missing_frac = float(ser.isna().sum() / n)
        valid = ser.dropna().to_numpy(dtype=np.float64)
        if len(valid) >= 3:
            diffs = np.abs(np.diff(valid))
            # Continuous physical signals rarely have exact zero diffs repeatedly unless frozen
            flatline_frac = float(np.mean(diffs <= 1e-12)) if np.unique(valid).size > 3 else 0.0
            scale = float(getattr(base, "scale", 1.0) or 1.0)
            med = float(getattr(base, "baseline_median", np.median(valid)))
            extreme_frac = float(np.mean(np.abs(valid - med) > 6.0 * max(scale, 1e-6)))
        else:
            flatline_frac = 1.0 if len(valid) <= 1 else 0.0
            extreme_frac = 0.0

        flat_penalty = max(0.0, flatline_frac - 0.15) * 0.45
        trust_score = max(
            0.0,
            min(1.0, 1.0 - (0.55 * missing_frac + flat_penalty + 0.25 * extreme_frac)),
        )
        if trust_score >= 0.85:
            trust_label = "Trusted"
        elif trust_score >= 0.60:
            trust_label = "Degraded"
        else:
            trust_label = "Low Trust"

        out[ch] = {
            "channel": ch,
            "trust_score": round(trust_score, 3),
            "trust_label": trust_label,
            "missing_pct": round(100.0 * missing_frac, 2),
            "flatline_pct": round(100.0 * flatline_frac, 2),
            "extreme_outlier_pct": round(100.0 * extreme_frac, 2),
        }
    return out


def _population_stability_index(ref_vals: np.ndarray, cur_vals: np.ndarray, n_bins: int = 10) -> float:
    """Compute smoothed quantile-binned Population Stability Index (PSI)."""
    if len(ref_vals) < 10 or len(cur_vals) < 10:
        return 0.0
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref_vals, qs)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)
    ref_pct = np.maximum(ref_counts / max(len(ref_vals), 1), 1e-4)
    cur_pct = np.maximum(cur_counts / max(len(cur_vals), 1), 1e-4)
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def compute_dynamic_drift(
    *,
    dataset_id: str,
    data_origin_type: str,
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    feature_cols: list[str],
    reference_label: str,
    current_label: str,
    ref_probs: np.ndarray | None = None,
    cur_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare reference/training vs current/holdout windows for feature & prediction drift."""
    channel_drifts: list[dict[str, Any]] = []
    for col in feature_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        r = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        c = pd.to_numeric(cur_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(r) < 5 or len(c) < 5:
            continue

        r_mean, c_mean = float(np.mean(r)), float(np.mean(c))
        r_std = float(np.std(r, ddof=1)) if len(r) > 1 else 1.0
        mean_shift_z = (c_mean - r_mean) / max(r_std, 1e-6)
        ks_stat, ks_p = ks_2samp(r, c)
        psi = _population_stability_index(r, c)

        if psi >= 0.25 or (ks_p < 0.01 and abs(mean_shift_z) >= 0.75):
            status = "Significant Drift"
        elif psi >= 0.10 or ks_p < 0.05:
            status = "Moderate Shift"
        else:
            status = "Stable"

        channel_drifts.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 6),
                "ref_mean": round(r_mean, 4),
                "cur_mean": round(c_mean, 4),
                "mean_shift_sigma": round(mean_shift_z, 3),
                "status": status,
            }
        )

    channel_drifts.sort(key=lambda d: (d["psi"], abs(d["mean_shift_sigma"])), reverse=True)

    sig_count = sum(1 for d in channel_drifts if d["status"] == "Significant Drift")
    mod_count = sum(1 for d in channel_drifts if d["status"] == "Moderate Shift")

    pred_drift: dict[str, Any] | None = None
    if ref_probs is not None and cur_probs is not None and len(ref_probs) >= 5 and len(cur_probs) >= 5:
        rp = np.asarray(ref_probs, dtype=np.float64)
        cp = np.asarray(cur_probs, dtype=np.float64)
        p_psi = _population_stability_index(rp, cp)
        p_ks, p_pval = ks_2samp(rp, cp)
        pred_drift = {
            "ref_mean_probability": round(float(np.mean(rp)), 4),
            "cur_mean_probability": round(float(np.mean(cp)), 4),
            "probability_shift": round(float(np.mean(cp) - np.mean(rp)), 4),
            "prediction_psi": round(p_psi, 4),
            "prediction_ks_stat": round(float(p_ks), 4),
            "prediction_ks_p_value": round(float(p_pval), 6),
            "status": "Significant Drift" if p_psi >= 0.25 else ("Moderate Shift" if p_psi >= 0.10 else "Stable"),
        }

    overall_status = (
        "Significant Drift"
        if sig_count > 0 or (pred_drift and pred_drift["status"] == "Significant Drift")
        else ("Moderate Shift" if mod_count > 0 else "Stable")
    )

    return {
        "dataset_id": dataset_id,
        "data_origin_type": data_origin_type,
        "overall_status": overall_status,
        "reference_label": reference_label,
        "current_label": current_label,
        "reference_count": int(len(ref_df)),
        "current_count": int(len(cur_df)),
        "monitored_features": len(channel_drifts),
        "significant_drift_count": sig_count,
        "moderate_shift_count": mod_count,
        "prediction_drift": pred_drift,
        "channel_drifts": channel_drifts[:20],
        "limitations": [
            "Statistical distribution drift (PSI and two-sample KS) detects covariate or prediction shift, not model calibration degradation unless ground-truth labels arrive for the new window.",
        ],
    }
