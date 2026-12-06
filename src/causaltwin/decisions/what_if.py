"""Module 8: Interactive What-If Model Sensitivity Explorer.

Allows adjusting genuinely observed operating variables within empirical data
bounds and evaluates the trained Module 4 predictive model's response.
Strictly distinguishes model-based input sensitivity (Level 1) from causally
identified (Level 3) or experimentally validated (Level 4) interventions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.datasets import DatasetBundle
from causaltwin.monitoring import get_sensor_catalog
from causaltwin.prediction import TrainedPredictor, build_prediction_task


WHAT_IF_LEVEL_NOTE = (
    "Level 1 — Model-Based Sensitivity Prediction: reflects how the predictive "
    "model responds to hypothetical input changes; NOT a causally identified "
    "intervention effect (Level 3) or experimentally validated outcome (Level 4)."
)

CANDIDATE_CONTROLS: dict[str, list[str]] = {
    "uci_hydraulic_447": [
        "CE_mean",
        "CP_mean",
        "TS4_mean",
        "TS1_mean",
        "PS1_mean",
        "FS1_mean",
        "EPS1_mean",
        "VS1_mean",
        "SE_mean",
    ],
    "ai4i_2020": [
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Air temperature [K]",
        "Process temperature [K]",
    ],
    "tep_benchmark": [
        "XMV_10",
        "XMV_11",
        "XMEAS_9",
        "XMEAS_7",
        "XMEAS_11",
        "XMEAS_20",
    ],
}


@dataclass(frozen=True)
class WhatIfControlSpec:
    """Empirical bounds and metadata for one adjustable operating variable."""

    feature: str
    label: str
    unit: str
    min_value: float
    max_value: float
    q05_value: float
    q95_value: float
    median_value: float
    step: float


@dataclass(frozen=True)
class WhatIfAdjustmentResult:
    """Result of evaluating a hypothetical operating adjustment."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    model_name: str
    record_index: int
    analysis_type: str
    evidence_level: str
    baseline_probability: float
    adjusted_probability: float
    delta_probability: float
    nearest_training_distance: float
    extrapolation_warning: bool
    ensemble_std: float | None
    adjustments: dict[str, dict[str, float]]
    uncertainty_note: str
    limitations: list[str]
    max_feature_z_distance: float
    max_feature_z_name: str
    prediction_reliability: str
    baseline_nearest_distance: float
    baseline_max_feature_z: float
    empirical_rms_caution: float
    empirical_rms_unreliable: float
    empirical_max_z_caution: float
    empirical_max_z_unreliable: float
    physical_consistency_warnings: list[str]
    is_promoted_model: bool = False
    experiment_mode: str = "baseline_unchanged"


class WhatIfSimulator:
    """Dataset-grounded What-If predictor sensitivity engine."""

    def __init__(
        self,
        bundle: DatasetBundle,
        predictor: TrainedPredictor,
        *,
        is_promoted_model: bool = False,
    ) -> None:
        if bundle.dataset_id != predictor.dataset_id:
            raise ValueError("DatasetBundle and TrainedPredictor dataset_id mismatch.")
        self.bundle = bundle
        self.predictor = predictor
        self.is_promoted_model = is_promoted_model
        self.split = build_prediction_task(bundle, task_name=predictor.task_name)
        self.controls = self._build_controls()
        self._ctrl_map = {c.feature: c for c in self.controls}

        # Precompute empirical min/max bounds for coherent sibling envelope shifts (_min/_max).
        self._col_bounds: dict[str, tuple[float, float]] = {}
        for col in self.predictor.feature_columns:
            if pd.api.types.is_numeric_dtype(self.bundle.df[col]):
                s = self.bundle.df[col].to_numpy(dtype=np.float64)
                self._col_bounds[col] = (float(np.min(s)), float(np.max(s)))

        # Precompute standardized numeric training reference matching StandardScaler (ddof=0).
        self._num_cols = [
            c
            for c in predictor.feature_columns
            if pd.api.types.is_numeric_dtype(self.split.X_train[c])
        ]
        self._num_col_idx = {c: i for i, c in enumerate(self._num_cols)}
        train_num = self.split.X_train[self._num_cols].to_numpy(dtype=np.float64)
        self._train_mean = train_num.mean(axis=0)
        raw_std = train_num.std(axis=0, ddof=0)
        # Match scikit-learn StandardScaler._handle_zeros_in_scale (0-variance cols -> scale 1.0).
        self._train_std = np.where(raw_std < 1e-9, 1.0, raw_std)
        self._train_z = (train_num - self._train_mean) / self._train_std

        # Calibrate empirical RMS & max-|dz| OOD thresholds from training leave-one-out support.
        (
            self._rms_caution,
            self._rms_unreliable,
            self._max_z_caution,
            self._max_z_unreliable,
        ) = self._calibrate_empirical_thresholds()

        # Precompute training correlations & physical thermal spread bounds for consistency warnings.
        self._train_corr = self.split.X_train[self._num_cols].corr().fillna(0.0)
        self._ts_spread_bounds: tuple[float, float] | None = None
        if "TS1_mean" in self.split.X_train.columns and "TS4_mean" in self.split.X_train.columns:
            spread = (self.split.X_train["TS1_mean"] - self.split.X_train["TS4_mean"]).to_numpy(dtype=np.float64)
            self._ts_spread_bounds = (
                float(np.percentile(spread, 1)) - 1.0,
                float(np.percentile(spread, 99)) + 1.0,
            )

    def _calibrate_empirical_thresholds(self) -> tuple[float, float, float, float]:
        n = len(self._train_z)
        if n <= 1:
            return 0.25, 0.75, 0.50, 2.00
        rng = np.random.default_rng(42)
        idx_sub = rng.choice(n, size=min(400, n), replace=False)
        loo_rms: list[float] = []
        loo_max_z: list[float] = []
        for i in idx_sub:
            diff = np.abs(self._train_z - self._train_z[i])
            rms = np.sqrt(np.mean(np.square(diff), axis=1))
            rms[i] = np.inf
            nn = int(np.argmin(rms))
            loo_rms.append(float(rms[nn]))
            loo_max_z.append(float(np.max(diff[nn])))

        rms_p95 = float(np.percentile(loo_rms, 95))
        rms_p99 = float(np.percentile(loo_rms, 99))
        max_z_p95 = float(np.percentile(loo_max_z, 95))
        max_z_p99 = float(np.percentile(loo_max_z, 99))

        rms_caution = round(max(rms_p95, 0.25), 4)
        rms_unreliable = round(max(rms_p99 * 1.25, rms_caution * 2.0, 0.55), 4)
        max_z_caution = round(max(max_z_p95, 0.50), 4)
        max_z_unreliable = round(max(max_z_p99 * 1.10, max_z_caution * 1.5, 1.25), 4)
        return rms_caution, rms_unreliable, max_z_caution, max_z_unreliable

    def _build_controls(self) -> list[WhatIfControlSpec]:
        catalog = get_sensor_catalog(self.bundle.dataset_id)
        candidates = CANDIDATE_CONTROLS.get(self.bundle.dataset_id, [])
        controls: list[WhatIfControlSpec] = []

        for col in candidates:
            if col not in self.predictor.feature_columns:
                continue
            vals = self.bundle.df[col].to_numpy(dtype=np.float64)
            v_min = float(np.min(vals))
            v_max = float(np.max(vals))
            q05 = float(np.percentile(vals, 5))
            q95 = float(np.percentile(vals, 95))
            med = float(np.median(vals))
            span = max(v_max - v_min, 1e-3)
            step = round(span / 100.0, 4)
            meta = catalog.get(col)
            # Floor min_value and ceil max_value so rounding never excludes true df extrema.
            safe_min = math.floor(v_min * 1e4) / 1e4
            safe_max = math.ceil(v_max * 1e4) / 1e4
            controls.append(
                WhatIfControlSpec(
                    feature=col,
                    label=meta.label if meta else col,
                    unit=meta.unit if meta else "",
                    min_value=safe_min,
                    max_value=safe_max,
                    q05_value=round(q05, 4),
                    q95_value=round(q95, 4),
                    median_value=round(med, 4),
                    step=max(step, 1e-4),
                )
            )
        return controls

    def get_controls(self) -> list[WhatIfControlSpec]:
        """Return empirically bounded What-If controls for this dataset/task."""
        return list(self.controls)

    def _nearest_distance_metrics(self, row_df: pd.DataFrame) -> tuple[float, float, str]:
        vec = row_df[self._num_cols].to_numpy(dtype=np.float64)[0]
        vec_z = (vec - self._train_mean) / self._train_std
        diff = np.abs(self._train_z - vec_z)
        dists = np.sqrt(np.mean(np.square(diff), axis=1))
        nn_idx = int(np.argmin(dists))
        nn_rms = float(dists[nn_idx])
        feat_gaps = diff[nn_idx]
        max_pos = int(np.argmax(feat_gaps))
        return nn_rms, float(feat_gaps[max_pos]), self._num_cols[max_pos]

    def _nearest_standardized_distance(self, row_df: pd.DataFrame) -> float:
        nn_rms, _, _ = self._nearest_distance_metrics(row_df)
        return nn_rms

    def _check_physical_consistency(
        self,
        base_row: pd.DataFrame,
        adj_row: pd.DataFrame,
        proposed_values: dict[str, float],
    ) -> list[str]:
        warnings: list[tuple[float, str]] = []
        changed_feats = [
            f
            for f in proposed_values
            if f in self._num_col_idx and abs(float(adj_row[f].iloc[0]) - float(base_row[f].iloc[0])) > 1e-6
        ]
        if not changed_feats:
            return []

        for feat in changed_feats:
            idx_f = self._num_col_idx[feat]
            dz_f = (float(adj_row[feat].iloc[0]) - float(base_row[feat].iloc[0])) / float(self._train_std[idx_f])
            if abs(dz_f) < 0.35:
                continue
            for partner in self._ctrl_map:
                if partner == feat or partner not in self._num_col_idx:
                    continue
                r = float(self._train_corr.loc[feat, partner])
                if abs(r) < 0.78:
                    continue
                idx_p = self._num_col_idx[partner]
                dz_p = (float(adj_row[partner].iloc[0]) - float(base_row[partner].iloc[0])) / float(self._train_std[idx_p])
                expected_dz_p = r * dz_f
                if partner not in changed_feats and abs(expected_dz_p) >= 0.50:
                    f_lbl = self._ctrl_map[feat].label
                    p_lbl = self._ctrl_map[partner].label
                    warnings.append(
                        (
                            abs(r * dz_f),
                            f"{f_lbl} ({feat}) shifted while strongly correlated {p_lbl} ({partner}, train r={r:+.2f}) remained fixed.",
                        )
                    )
                elif partner in changed_feats and abs(dz_p) >= 0.40 and (dz_p * expected_dz_p) < 0:
                    f_lbl = self._ctrl_map[feat].label
                    p_lbl = self._ctrl_map[partner].label
                    warnings.append(
                        (
                            abs(r * dz_f) + 0.5,
                            f"{f_lbl} ({feat}) and {p_lbl} ({partner}) moved opposite to their training correlation (r={r:+.2f}).",
                        )
                    )

        if self._ts_spread_bounds is not None and ("TS1_mean" in changed_feats or "TS4_mean" in changed_feats):
            spread = float(adj_row["TS1_mean"].iloc[0]) - float(adj_row["TS4_mean"].iloc[0])
            lo_s, hi_s = self._ts_spread_bounds
            if spread < lo_s or spread > hi_s:
                warnings.append(
                    (
                        99.0,
                        f"Empirical temperature differential (TS1 - TS4 = {spread:+.2f} °C) falls outside the 1st–99th training quantile range [{lo_s:.2f}, {hi_s:.2f}] °C.",
                    )
                )

        # Deduplicate while preserving highest severity warnings first.
        warnings.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        out: list[str] = []
        for _, msg in warnings:
            if msg not in seen:
                seen.add(msg)
                out.append(msg)
            if len(out) >= 4:
                break
        return out

    def _tree_ensemble_std(self, row_df: pd.DataFrame) -> float | None:
        clf = self.predictor.pipeline.named_steps["clf"]
        if self.predictor.best_model_name != "random_forest" or not hasattr(clf, "estimators_"):
            return None
        prep = self.predictor.pipeline.named_steps["preprocess"]
        X_trans = prep.transform(row_df)
        tree_probs = np.array([est.predict_proba(X_trans)[0, 1] for est in clf.estimators_])
        return round(float(np.std(tree_probs, ddof=1)), 4)

    def _prepare_adjusted_row(
        self,
        record_pos: int,
        proposed_values: dict[str, float],
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
        """Validate bounds and build base/adjusted feature frames with coherent envelope shifts."""
        if not 0 <= record_pos < len(self.bundle.df):
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {len(self.bundle.df) - 1}].")

        base_row = self.bundle.df.iloc[[record_pos]][self.predictor.feature_columns].copy()
        adj_row = base_row.copy()
        applied: dict[str, dict[str, float]] = {}

        for feat, new_val in proposed_values.items():
            if feat not in self._ctrl_map:
                raise ValueError(f"Feature '{feat}' is not an adjustable What-If control for {self.bundle.dataset_id}.")
            spec = self._ctrl_map[feat]
            val_f = float(new_val)
            if not math.isfinite(val_f):
                raise ValueError(f"Proposed value for '{feat}' must be a finite number.")
            if val_f < spec.min_value - 1e-9 or val_f > spec.max_value + 1e-9:
                raise ValueError(
                    f"Proposed value {val_f} for '{feat}' is outside observed dataset bounds "
                    f"[{spec.min_value}, {spec.max_value}]."
                )
            old_val = float(base_row[feat].iloc[0])
            delta = val_f - old_val
            adj_row[feat] = val_f
            applied[feat] = {
                "before": round(old_val, 4),
                "after": round(val_f, 4),
                "delta": round(delta, 4),
            }

            # For cycle-level *_mean features (e.g., CE_mean), shift matching *_min and *_max
            # envelope features coherently so mean remains bounded within min/max.
            if feat.endswith("_mean") and abs(delta) > 1e-9:
                base_prefix = feat[:-5]
                for suffix in ("_min", "_max"):
                    sib = f"{base_prefix}{suffix}"
                    if sib in self.predictor.feature_columns and sib not in proposed_values:
                        sib_old = float(base_row[sib].iloc[0])
                        lo, hi = self._col_bounds.get(sib, (sib_old, sib_old))
                        adj_row[sib] = float(np.clip(sib_old + delta, lo, hi))
        return base_row, adj_row, applied

    def simulate_adjustment(
        self,
        record_pos: int,
        proposed_values: dict[str, float],
    ) -> WhatIfAdjustmentResult:
        """Evaluate model response to proposed in-domain operating adjustments."""
        base_row, adj_row, applied = self._prepare_adjusted_row(record_pos, proposed_values)

        base_prob = float(self.predictor.pipeline.predict_proba(base_row)[0, 1])
        adj_prob = float(self.predictor.pipeline.predict_proba(adj_row)[0, 1])
        base_rms, base_max_z, _ = self._nearest_distance_metrics(base_row)
        nn_rms, max_dz, max_dz_col = self._nearest_distance_metrics(adj_row)
        phys_warnings = self._check_physical_consistency(base_row, adj_row, proposed_values)

        if nn_rms > self._rms_unreliable or max_dz > self._max_z_unreliable:
            reliability = "unreliable_out_of_distribution"
            extrapolation_warning = True
        elif nn_rms > self._rms_caution or max_dz > self._max_z_caution or bool(phys_warnings):
            reliability = "caution_partial_shift"
            extrapolation_warning = nn_rms > self._rms_caution or max_dz > self._max_z_caution
        else:
            reliability = "in_domain"
            extrapolation_warning = False

        ens_std = self._tree_ensemble_std(adj_row)
        changed_count = sum(1 for v in applied.values() if abs(v["delta"]) > 1e-6)
        if changed_count == 0:
            experiment_mode = "baseline_unchanged"
        elif changed_count == 1:
            experiment_mode = "independent_single_variable"
        else:
            experiment_mode = "coordinated_multi_variable"

        if reliability == "unreliable_out_of_distribution":
            uncertainty_note = (
                f"UNRELIABLE (Out-of-Distribution): Nearest training RMS = {nn_rms:.3f} (cutoff {self._rms_unreliable:.3f}), "
                f"max single-feature gap = {max_dz:.2f}σ on {max_dz_col} (cutoff {self._max_z_unreliable:.2f}σ). "
                "Model prediction is an unverified extrapolation and does not represent actual reduced machine failure risk."
            )
        elif reliability == "caution_partial_shift" and not extrapolation_warning:
            uncertainty_note = "In-domain model sensitivity; correlated operating variables were held constant."
        elif reliability == "caution_partial_shift":
            uncertainty_note = (
                f"Near Distribution Boundary: Nearest training RMS = {nn_rms:.3f} (unreliable cutoff {self._rms_unreliable:.3f}), "
                f"max single-feature gap = {max_dz:.2f}σ ({max_dz_col}). "
                "Selected controls moved near observed dataset support while unadjusted correlated variables remained fixed."
            )
        else:
            uncertainty_note = (
                f"In-Domain Support: Nearest training RMS = {nn_rms:.3f} (≤ {self._rms_caution:.3f}), "
                f"max single-feature gap = {max_dz:.2f}σ ({max_dz_col}). Note: statistical model sensitivity only, not proven causal effect."
            )

        return WhatIfAdjustmentResult(
            dataset_id=self.bundle.dataset_id,
            data_origin_type=self.bundle.data_origin_type,
            task_name=self.predictor.task_name,
            model_name=self.predictor.best_model_name,
            record_index=record_pos,
            analysis_type="Model-Based Sensitivity Prediction (Non-Causal)",
            evidence_level=WHAT_IF_LEVEL_NOTE,
            baseline_probability=round(base_prob, 4),
            adjusted_probability=round(adj_prob, 4),
            delta_probability=round(adj_prob - base_prob, 4),
            nearest_training_distance=round(nn_rms, 4),
            extrapolation_warning=extrapolation_warning,
            ensemble_std=ens_std,
            adjustments=applied,
            uncertainty_note=uncertainty_note,
            limitations=[
                "Model-based sensitivity only — never proves causal intervention effect or actual machine safety.",
                "Adjusting selected controls leaves unadjusted channels fixed rather than co-varying with observed training correlations.",
                f"Data origin: {self.bundle.data_origin_type}.",
            ],
            max_feature_z_distance=round(max_dz, 4),
            max_feature_z_name=max_dz_col,
            prediction_reliability=reliability,
            baseline_nearest_distance=round(base_rms, 4),
            baseline_max_feature_z=round(base_max_z, 4),
            empirical_rms_caution=self._rms_caution,
            empirical_rms_unreliable=self._rms_unreliable,
            empirical_max_z_caution=self._max_z_caution,
            empirical_max_z_unreliable=self._max_z_unreliable,
            physical_consistency_warnings=phys_warnings,
            is_promoted_model=self.is_promoted_model,
            experiment_mode=experiment_mode,
        )
