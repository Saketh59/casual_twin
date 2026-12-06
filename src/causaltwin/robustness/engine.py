"""Module 13c: Controlled Noise-Resilience & Robustness Enhancement Engine.

Preserves original Module 4/12 clean models as untouched baselines, uses a
leakage-free inner validation split to select noise augmentation and robust
preprocessing strategies, and performs fair paired evaluation on the untouched
final test set across Gaussian noise, preprocessing variants, and separate
non-Gaussian sensor-fault scenarios.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from causaltwin.datasets import DatasetBundle, assign_hydraulic_condition_blocks
from causaltwin.prediction.models import _candidate_estimators
from causaltwin.prediction.splits import LeakageFreeSplit, build_prediction_task
from .noise_augmentation import (
    NoiseAugmentationConfig,
    augment_training_data,
    compute_training_feature_stds,
    get_default_augmentation_configs,
)
from .stress_scenarios import (
    PreprocessingExperimentRow,
    SensorFaultStressResult,
    build_preprocessing_transformer,
    compute_classification_metrics,
    evaluate_preprocessing_variants,
    evaluate_sensor_fault_scenarios,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROBUST_MODELS_ROOT = PROJECT_ROOT / "models" / "module13"


@dataclass(frozen=True)
class InnerValidationSplit:
    """Leakage-free inner split of split.X_train for augmentation selection."""

    X_train_inner: pd.DataFrame
    X_val_inner: pd.DataFrame
    y_train_inner: np.ndarray
    y_val_inner: np.ndarray
    train_groups: np.ndarray | None
    val_groups: np.ndarray | None
    strategy_note: str


@dataclass(frozen=True)
class NoiseRobustnessResult:
    """Paired baseline vs. noise-enhanced evaluation at one noise severity."""

    noise_sigma: float
    baseline_metrics: dict[str, Any]
    enhanced_metrics: dict[str, Any]
    baseline_pr_auc_retention_pct: float
    enhanced_pr_auc_retention_pct: float
    pr_auc_improvement: float
    recall_improvement: float
    far_change: float


@dataclass(frozen=True)
class RobustnessComparisonRow:
    """Clean vs. noisy summary comparing baseline and enhanced configurations."""

    variant_role: str
    model_name: str
    augmentation_strategy: str
    preprocessing_strategy: str
    fit_seconds: float
    augmented_train_rows: int
    clean_metrics: dict[str, Any]
    noisy_sigma_0_25_metrics: dict[str, Any]
    noisy_sigma_0_50_metrics: dict[str, Any]
    noisy_sigma_1_00_metrics: dict[str, Any]
    mean_retention_moderate_pct: float
    mean_retention_all_positive_pct: float
    validation_tuned_threshold_metrics: dict[str, Any]


@dataclass
class RobustnessExperimentReport:
    """Complete reproducible Module 13 experimental report."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    split_strategy: str
    validation_split_strategy: str
    experiment_config: dict[str, Any]
    module12_retention_audit_note: str
    baseline_summary: RobustnessComparisonRow
    enhanced_summary: RobustnessComparisonRow
    per_sigma_comparison: list[NoiseRobustnessResult]
    validation_candidates: list[dict[str, Any]]
    preprocessing_experiment: list[PreprocessingExperimentRow]
    sensor_fault_scenarios: list[SensorFaultStressResult]
    benefited_from_augmentation: bool
    summary_verdict: str
    limitations: list[str]
    executed_at_utc: str


def build_train_validation_split(
    bundle: DatasetBundle,
    split: LeakageFreeSplit,
) -> InnerValidationSplit:
    """Split ONLY split.X_train into inner train/val without touching X_test."""
    df_train_meta = bundle.df.iloc[split.train_indices].reset_index(drop=True)

    if bundle.dataset_id == "uci_hydraulic_447":
        blocks_train = assign_hydraulic_condition_blocks(df_train_meta)
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, val_idx = next(sgkf.split(split.X_train, split.y_train, groups=blocks_train))
        tr_b = set(blocks_train.iloc[tr_idx].tolist())
        val_b = set(blocks_train.iloc[val_idx].tolist())
        assert len(tr_b & val_b) == 0, "Inner validation block leakage detected!"
        return InnerValidationSplit(
            X_train_inner=split.X_train.iloc[tr_idx].reset_index(drop=True),
            X_val_inner=split.X_train.iloc[val_idx].reset_index(drop=True),
            y_train_inner=split.y_train[tr_idx],
            y_val_inner=split.y_train[val_idx],
            train_groups=None,
            val_groups=None,
            strategy_note="StratifiedGroupKFold (3-fold, fold 0 val) on training blocks only (0 overlapping blocks).",
        )

    if bundle.dataset_id == "ai4i_2020":
        tr_mask = (df_train_meta["UDI"] <= 5625).to_numpy()
        val_mask = (df_train_meta["UDI"] > 5625).to_numpy()
        return InnerValidationSplit(
            X_train_inner=split.X_train.loc[tr_mask].reset_index(drop=True),
            X_val_inner=split.X_train.loc[val_mask].reset_index(drop=True),
            y_train_inner=split.y_train[tr_mask],
            y_val_inner=split.y_train[val_mask],
            train_groups=None,
            val_groups=None,
            strategy_note="Chronological UDI split within training range (train: <=5,625; val: 5,626..7,500).",
        )

    if bundle.dataset_id == "tep_benchmark":
        # Within each fault_id trajectory, take first 75% steps for train_inner and last 25% for val_inner.
        tr_indices: list[int] = []
        val_indices: list[int] = []
        for _, grp in df_train_meta.groupby("fault_id", sort=False):
            idxs = grp.index.to_numpy()
            cutoff = int(round(0.75 * len(idxs)))
            tr_indices.extend(idxs[:cutoff].tolist())
            val_indices.extend(idxs[cutoff:].tolist())
        tr_idx_arr = np.array(tr_indices, dtype=int)
        val_idx_arr = np.array(val_indices, dtype=int)
        return InnerValidationSplit(
            X_train_inner=split.X_train.iloc[tr_idx_arr].reset_index(drop=True),
            X_val_inner=split.X_train.iloc[val_idx_arr].reset_index(drop=True),
            y_train_inner=split.y_train[tr_idx_arr],
            y_val_inner=split.y_train[val_idx_arr],
            train_groups=df_train_meta.iloc[tr_idx_arr]["fault_id"].to_numpy(),
            val_groups=df_train_meta.iloc[val_idx_arr]["fault_id"].to_numpy(),
            strategy_note="Within-trajectory chronological split (first 75% steps train_inner, last 25% val_inner per fault_id).",
        )

    raise ValueError(f"Unsupported dataset_id: {bundle.dataset_id}")


def _select_validation_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.80, 13):
        preds = (val_probs >= thresh).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def _fit_candidate_pipeline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_name: str,
    aug_config: NoiseAugmentationConfig,
    prep_strategy: str,
    numeric_cols: list[str],
    group_labels: np.ndarray | None = None,
) -> tuple[Pipeline, float, int]:
    X_aug, y_aug, _ = augment_training_data(
        X_train=X_train,
        y_train=y_train,
        config=aug_config,
        numeric_columns=numeric_cols,
        group_labels=group_labels,
    )
    est = _candidate_estimators(y_aug)[model_name]
    pipe = Pipeline(
        [("preprocess", build_preprocessing_transformer(X_aug, prep_strategy)), ("clf", est)]
    )
    t0 = time.perf_counter()
    pipe.fit(X_aug, y_aug)
    fit_sec = time.perf_counter() - t0
    return pipe, fit_sec, int(len(X_aug))


def run_robustness_experiment(
    bundle: DatasetBundle,
    task_name: str | None = None,
    noise_levels: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0),
    seed: int = 42,
    persist: bool = True,
    models_root: Path | None = None,
    aug_configs: list[NoiseAugmentationConfig] | None = None,
) -> RobustnessExperimentReport:
    """Execute Experiments A-D cleanly for one dataset and prediction task."""
    split = build_prediction_task(bundle, task_name=task_name)
    inner = build_train_validation_split(bundle, split)
    num_cols = [c for c in split.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]

    df_train_meta = bundle.df.iloc[split.train_indices].reset_index(drop=True)
    df_test_meta = bundle.df.iloc[split.test_indices].reset_index(drop=True)
    tep_train_groups = df_train_meta["fault_id"].to_numpy() if bundle.dataset_id == "tep_benchmark" else None
    tep_test_groups = df_test_meta["fault_id"].to_numpy() if bundle.dataset_id == "tep_benchmark" else None

    # 1. Identify exact clean Module 4/12 baseline winner on split.X_train -> split.X_test
    clean_cfg = NoiseAugmentationConfig(
        strategy_name="clean_only",
        sigmas=(),
        copies_per_sigma=0,
        augmentation_strength=0.0,
        include_clean_original=True,
        preserve_temporal_order=(bundle.dataset_id == "tep_benchmark"),
        random_seed=seed,
    )

    baseline_candidates: list[tuple[str, Pipeline, float, float, float]] = []
    for model_name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        pipe, fit_sec, _ = _fit_candidate_pipeline(
            split.X_train,
            split.y_train,
            model_name=model_name,
            aug_config=clean_cfg,
            prep_strategy="standard",
            numeric_cols=num_cols,
            group_labels=tep_train_groups,
        )
        probs = pipe.predict_proba(split.X_test)[:, 1]
        m = compute_classification_metrics(split.y_test, probs, threshold=0.5)
        baseline_candidates.append((model_name, pipe, fit_sec, m["pr_auc"], m["roc_auc"]))

    base_winner_name, base_winner_pipe, base_fit_sec, _, _ = max(
        baseline_candidates, key=lambda item: (item[3], item[4])
    )

    # 2. Inner validation search over model families, augmentation configs, and scaling
    val_stds = compute_training_feature_stds(inner.X_train_inner, num_cols)
    rng_val = np.random.default_rng(seed + 100)
    val_noisy_025 = inner.X_val_inner.copy()
    val_noisy_025[num_cols] = val_noisy_025[num_cols].to_numpy(dtype=np.float64) + rng_val.normal(
        0.0, 0.25 * val_stds, size=(len(inner.X_val_inner), len(num_cols))
    )
    val_noisy_050 = inner.X_val_inner.copy()
    val_noisy_050[num_cols] = val_noisy_050[num_cols].to_numpy(dtype=np.float64) + rng_val.normal(
        0.0, 0.50 * val_stds, size=(len(inner.X_val_inner), len(num_cols))
    )

    # Reference clean validation PR-AUC from clean_only baseline winner
    base_val_pipe, _, _ = _fit_candidate_pipeline(
        inner.X_train_inner,
        inner.y_train_inner,
        model_name=base_winner_name,
        aug_config=clean_cfg,
        prep_strategy="standard",
        numeric_cols=num_cols,
        group_labels=inner.train_groups,
    )
    base_val_clean_pr = float(
        average_precision_score(
            inner.y_val_inner, base_val_pipe.predict_proba(inner.X_val_inner)[:, 1]
        )
    )
    base_val_threshold = _select_validation_threshold(
        inner.y_val_inner, base_val_pipe.predict_proba(inner.X_val_inner)[:, 1]
    )

    aug_configs = aug_configs or get_default_augmentation_configs(bundle.dataset_id, seed=seed)
    val_records: list[dict[str, Any]] = []
    best_candidate_score = -1.0
    best_choice: tuple[str, NoiseAugmentationConfig, str, float] = (
        base_winner_name,
        clean_cfg,
        "standard",
        base_val_threshold,
    )

    for aug_cfg in aug_configs:
        for model_name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
            prep_choices = (
                ("standard", "robust_scaler")
                if model_name == "logistic_regression"
                else ("standard", "median_clip_robust")
            )
            for prep_name in prep_choices:
                val_pipe, val_fit_sec, aug_rows = _fit_candidate_pipeline(
                    inner.X_train_inner,
                    inner.y_train_inner,
                    model_name=model_name,
                    aug_config=aug_cfg,
                    prep_strategy=prep_name,
                    numeric_cols=num_cols,
                    group_labels=inner.train_groups,
                )
                p_clean = val_pipe.predict_proba(inner.X_val_inner)[:, 1]
                p_025 = val_pipe.predict_proba(val_noisy_025)[:, 1]
                p_050 = val_pipe.predict_proba(val_noisy_050)[:, 1]

                pr_c = float(average_precision_score(inner.y_val_inner, p_clean))
                pr_25 = float(average_precision_score(inner.y_val_inner, p_025))
                pr_50 = float(average_precision_score(inner.y_val_inner, p_050))
                qualifies_clean = pr_c >= max(base_val_clean_pr - 0.025, 0.95 * base_val_clean_pr)
                composite = 0.40 * pr_c + 0.30 * pr_25 + 0.30 * pr_50
                val_thresh = _select_validation_threshold(inner.y_val_inner, p_clean)

                val_records.append(
                    {
                        "model_name": model_name,
                        "augmentation_strategy": aug_cfg.strategy_name,
                        "preprocessing_strategy": prep_name,
                        "augmented_inner_rows": aug_rows,
                        "val_clean_pr_auc": round(pr_c, 4),
                        "val_noisy_025_pr_auc": round(pr_25, 4),
                        "val_noisy_050_pr_auc": round(pr_50, 4),
                        "qualifies_clean_guard": bool(qualifies_clean),
                        "composite_score": round(composite, 4),
                        "fit_seconds": round(val_fit_sec, 3),
                    }
                )

                if qualifies_clean and composite > best_candidate_score:
                    best_candidate_score = composite
                    best_choice = (model_name, aug_cfg, prep_name, val_thresh)

    enh_model_name, enh_aug_cfg, enh_prep_name, enh_val_thresh = best_choice

    # 3. Retrain winning enhanced config on full split.X_train and evaluate on untouched X_test
    enh_pipe, enh_fit_sec, enh_aug_rows = _fit_candidate_pipeline(
        split.X_train,
        split.y_train,
        model_name=enh_model_name,
        aug_config=enh_aug_cfg,
        prep_strategy=enh_prep_name,
        numeric_cols=num_cols,
        group_labels=tep_train_groups,
    )

    # 4. Paired evaluation on untouched split.X_test with identical noise tensors per sigma
    test_stds = compute_training_feature_stds(split.X_train, num_cols)
    rng_test = np.random.default_rng(seed)

    per_sigma: list[NoiseRobustnessResult] = []
    base_clean_pr: float | None = None
    enh_clean_pr: float | None = None
    base_by_sigma: dict[float, dict[str, Any]] = {}
    enh_by_sigma: dict[float, dict[str, Any]] = {}
    base_ret_by_sigma: dict[float, float] = {}
    enh_ret_by_sigma: dict[float, float] = {}

    for sigma in noise_levels:
        X_te_eval = split.X_test.copy()
        if sigma > 0.0:
            noise = rng_test.normal(
                loc=0.0,
                scale=sigma * test_stds,
                size=(len(X_te_eval), len(num_cols)),
            )
            X_te_eval[num_cols] = X_te_eval[num_cols].to_numpy(dtype=np.float64) + noise

        b_probs = base_winner_pipe.predict_proba(X_te_eval)[:, 1]
        e_probs = enh_pipe.predict_proba(X_te_eval)[:, 1]
        b_metrics = compute_classification_metrics(split.y_test, b_probs, threshold=0.5)
        e_metrics = compute_classification_metrics(split.y_test, e_probs, threshold=0.5)

        if sigma == 0.0:
            base_clean_pr = max(b_metrics["pr_auc"], 1e-6)
            enh_clean_pr = max(e_metrics["pr_auc"], 1e-6)

        assert base_clean_pr is not None and enh_clean_pr is not None
        b_ret = round((b_metrics["pr_auc"] / base_clean_pr) * 100.0, 2)
        e_ret = round((e_metrics["pr_auc"] / enh_clean_pr) * 100.0, 2)

        base_by_sigma[float(sigma)] = b_metrics
        enh_by_sigma[float(sigma)] = e_metrics
        base_ret_by_sigma[float(sigma)] = b_ret
        enh_ret_by_sigma[float(sigma)] = e_ret

        per_sigma.append(
            NoiseRobustnessResult(
                noise_sigma=float(sigma),
                baseline_metrics=b_metrics,
                enhanced_metrics=e_metrics,
                baseline_pr_auc_retention_pct=b_ret,
                enhanced_pr_auc_retention_pct=e_ret,
                pr_auc_improvement=round(e_metrics["pr_auc"] - b_metrics["pr_auc"], 4),
                recall_improvement=round(e_metrics["recall"] - b_metrics["recall"], 4),
                far_change=round(e_metrics["false_alarm_rate"] - b_metrics["false_alarm_rate"], 4),
            )
        )

    base_mod_ret = round(
        float(np.mean([base_ret_by_sigma[s] for s in noise_levels if 0.0 < s <= 0.5])), 2
    )
    base_all_ret = round(
        float(np.mean([base_ret_by_sigma[s] for s in noise_levels if s > 0.0])), 2
    )
    enh_mod_ret = round(
        float(np.mean([enh_ret_by_sigma[s] for s in noise_levels if 0.0 < s <= 0.5])), 2
    )
    enh_all_ret = round(
        float(np.mean([enh_ret_by_sigma[s] for s in noise_levels if s > 0.0])), 2
    )

    base_val_thresh_metrics = compute_classification_metrics(
        split.y_test,
        base_winner_pipe.predict_proba(split.X_test)[:, 1],
        threshold=base_val_threshold,
    )
    enh_val_thresh_metrics = compute_classification_metrics(
        split.y_test,
        enh_pipe.predict_proba(split.X_test)[:, 1],
        threshold=enh_val_thresh,
    )

    baseline_summary = RobustnessComparisonRow(
        variant_role="baseline_clean_only",
        model_name=base_winner_name,
        augmentation_strategy="clean_only",
        preprocessing_strategy="standard",
        fit_seconds=round(base_fit_sec, 3),
        augmented_train_rows=int(len(split.X_train)),
        clean_metrics=base_by_sigma[0.0],
        noisy_sigma_0_25_metrics=base_by_sigma[0.25],
        noisy_sigma_0_50_metrics=base_by_sigma[0.5],
        noisy_sigma_1_00_metrics=base_by_sigma[1.0],
        mean_retention_moderate_pct=base_mod_ret,
        mean_retention_all_positive_pct=base_all_ret,
        validation_tuned_threshold_metrics=base_val_thresh_metrics,
    )
    enhanced_summary = RobustnessComparisonRow(
        variant_role="noise_enhanced_selected",
        model_name=enh_model_name,
        augmentation_strategy=enh_aug_cfg.strategy_name,
        preprocessing_strategy=enh_prep_name,
        fit_seconds=round(enh_fit_sec, 3),
        augmented_train_rows=enh_aug_rows,
        clean_metrics=enh_by_sigma[0.0],
        noisy_sigma_0_25_metrics=enh_by_sigma[0.25],
        noisy_sigma_0_50_metrics=enh_by_sigma[0.5],
        noisy_sigma_1_00_metrics=enh_by_sigma[1.0],
        mean_retention_moderate_pct=enh_mod_ret,
        mean_retention_all_positive_pct=enh_all_ret,
        validation_tuned_threshold_metrics=enh_val_thresh_metrics,
    )

    # 5. Experiment C (Robust preprocessing & causal filtering) + Experiment D (5 sensor faults)
    prep_exp = evaluate_preprocessing_variants(
        split=split,
        model_name=base_winner_name,
        seed=seed,
        tep_train_groups=tep_train_groups,
        tep_test_groups=tep_test_groups,
    )
    fault_scenarios = evaluate_sensor_fault_scenarios(
        split=split,
        baseline_pipe=base_winner_pipe,
        enhanced_pipe=enh_pipe,
        seed=seed,
        tep_test_groups=tep_test_groups,
    )

    clean_diff = enh_by_sigma[0.0]["pr_auc"] - base_by_sigma[0.0]["pr_auc"]
    noisy_gain_mean = float(
        np.mean([r.pr_auc_improvement for r in per_sigma if r.noise_sigma > 0.0])
    )
    benefited = (enh_aug_cfg.strategy_name != "clean_only") and (noisy_gain_mean > 0.005) and (clean_diff >= -0.02)

    if benefited:
        verdict = (
            f"Noise augmentation ('{enh_aug_cfg.strategy_name}' + '{enh_prep_name}' on {enh_model_name}) "
            f"improved mean noisy PR-AUC by {noisy_gain_mean:+.4f} on untouched X_test "
            f"(clean PR-AUC change: {clean_diff:+.4f}; all-sigma retention: "
            f"{base_all_ret:.1f}% -> {enh_all_ret:.1f}%)."
        )
    elif enh_aug_cfg.strategy_name == "clean_only":
        verdict = (
            f"Validation selection kept 'clean_only' ({enh_model_name} + '{enh_prep_name}'): "
            "noise augmentation did not outperform clean training under the clean-preservation constraint."
        )
    else:
        verdict = (
            f"Selected '{enh_aug_cfg.strategy_name}' on validation, yielding mean noisy test PR-AUC "
            f"change of {noisy_gain_mean:+.4f} and clean PR-AUC change of {clean_diff:+.4f} "
            "(marginal or mixed benefit)."
        )

    audit_note = (
        "Module 12's 'robustness_retention_pct' was verified in src/causaltwin/benchmarking/suite.py "
        "lines 282-283 to equal mean(pr_auc_retention_pct for 0.0 < sigma <= 0.5), excluding sigma=1.0. "
        "Module 13 reports per-sigma retention, moderate-mean retention (0.1..0.5), and all-positive-mean "
        "retention (0.1..1.0) separately without modifying Module 12 reports."
    )

    report = RobustnessExperimentReport(
        dataset_id=split.dataset_id,
        data_origin_type=split.data_origin_type,
        task_name=split.task_name,
        split_strategy=split.split_strategy,
        validation_split_strategy=inner.strategy_note,
        experiment_config={
            "random_seed": seed,
            "noise_levels": list(noise_levels),
            "fair_comparison_threshold": 0.5,
            "baseline_val_threshold": base_val_threshold,
            "enhanced_val_threshold": enh_val_thresh,
            "augmentation_config": asdict(enh_aug_cfg),
            "preprocessing_strategy": enh_prep_name,
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
        },
        module12_retention_audit_note=audit_note,
        baseline_summary=baseline_summary,
        enhanced_summary=enhanced_summary,
        per_sigma_comparison=per_sigma,
        validation_candidates=val_records,
        preprocessing_experiment=prep_exp,
        sensor_fault_scenarios=fault_scenarios,
        benefited_from_augmentation=benefited,
        summary_verdict=verdict,
        limitations=[
            "Evaluates robustness under simulated Gaussian noise, scaling, and synthetic sensor faults; does NOT prove real-world industrial noise resilience without validation against representative real sensor disturbances.",
            f"Data origin: {split.data_origin_type}.",
        ],
        executed_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    if persist:
        m_dir = (Path(models_root) if models_root else DEFAULT_ROBUST_MODELS_ROOT) / split.dataset_id / split.task_name
        m_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "dataset_id": split.dataset_id,
                "task_name": split.task_name,
                "model_name": enh_model_name,
                "augmentation_config": asdict(enh_aug_cfg),
                "preprocessing_strategy": enh_prep_name,
                "pipeline": enh_pipe,
            },
            m_dir / "robust_predictor.joblib",
        )

    return report
