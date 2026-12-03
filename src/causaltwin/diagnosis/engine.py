"""Module 5: Fault Detection and Diagnosis Engine.

Identifies abnormal operating conditions, diagnoses specific fault modes and
degraded subsystems across authentic physical telemetry and benchmark datasets,
and ranks contributing sensor signatures without fabricating findings.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist, norm as norm_dist
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from causaltwin.datasets import DatasetBundle, assign_hydraulic_condition_blocks
from causaltwin.monitoring import get_sensor_catalog


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIAGNOSIS_MODELS_ROOT = PROJECT_ROOT / "models" / "module5"


@dataclass(frozen=True)
class FaultSignature:
    """Ranked contributing sensor variable distinguishing a fault from baseline."""

    channel: str
    label: str
    unit: str
    baseline_mean: float
    fault_mean: float
    effect_size_z: float
    direction: str


@dataclass
class FaultDiagnosisReport:
    """Verified fault detection & diagnosis report for one dataset."""

    dataset_id: str
    data_origin_type: str
    summary: dict[str, Any]
    per_fault_metrics: list[dict[str, Any]]
    fault_signatures: dict[str, list[FaultSignature]]
    limitations: list[str]
    generated_at_utc: str


def _compute_group_signatures(
    df: pd.DataFrame,
    baseline_mask: pd.Series,
    fault_mask: pd.Series,
    channels: list[str],
    dataset_id: str,
    top_k: int = 6,
) -> list[FaultSignature]:
    """Compute standardized mean shift (effect size) between fault and baseline."""
    catalog = get_sensor_catalog(dataset_id)
    base_df = df.loc[baseline_mask]
    flt_df = df.loc[fault_mask]
    if base_df.empty or flt_df.empty:
        return []

    sigs: list[FaultSignature] = []
    for ch in channels:
        if ch not in df.columns or not pd.api.types.is_numeric_dtype(df[ch]):
            continue
        b_vals = base_df[ch].to_numpy(dtype=np.float64)
        f_vals = flt_df[ch].to_numpy(dtype=np.float64)
        b_mean = float(np.mean(b_vals))
        f_mean = float(np.mean(f_vals))
        n_b, n_f = len(b_vals), len(f_vals)
        if n_b > 1 and n_f > 1:
            b_var = float(np.var(b_vals, ddof=1))
            f_var = float(np.var(f_vals, ddof=1))
            pooled_std = float(np.sqrt(((n_b - 1) * b_var + (n_f - 1) * f_var) / (n_b + n_f - 2)))
        else:
            pooled_std = float(np.std(np.concatenate([b_vals, f_vals]), ddof=1)) if (n_b + n_f) > 1 else 0.0
        scale = max(pooled_std, 1e-6)
        z = (f_mean - b_mean) / scale
        meta = catalog.get(ch)
        sigs.append(
            FaultSignature(
                channel=ch,
                label=meta.label if meta else ch,
                unit=meta.unit if meta else "",
                baseline_mean=round(b_mean, 4),
                fault_mean=round(f_mean, 4),
                effect_size_z=round(float(z), 2),
                direction="elevated" if z >= 0 else "depressed",
            )
        )

    sigs.sort(key=lambda s: abs(s.effect_size_z), reverse=True)
    return sigs[:top_k]


class TepPcaDetector:
    """Multivariate PCA T^2 and SPE (Q-statistic) fault detector for TEP."""

    def __init__(self, variance_threshold: float = 0.90, alpha: float = 0.01) -> None:
        self.variance_threshold = variance_threshold
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.n_components_: int = 0
        self.t2_limit_: float = 0.0
        self.spe_limit_: float = 0.0
        self.feature_columns: list[str] = []

    def fit(self, X_normal: pd.DataFrame) -> "TepPcaDetector":
        self.feature_columns = list(X_normal.columns)
        X_scaled = self.scaler.fit_transform(X_normal)

        full_pca = PCA(random_state=42).fit(X_scaled)
        cum_var = np.cumsum(full_pca.explained_variance_ratio_)
        n_comp = int(np.searchsorted(cum_var, self.variance_threshold) + 1)
        n_comp = max(1, min(n_comp, X_scaled.shape[1] - 1))

        self.pca = PCA(n_components=n_comp, random_state=42).fit(X_scaled)
        self.n_components_ = n_comp

        # Hotelling T^2 upper control limit (F-distribution)
        n = len(X_normal)
        k = n_comp
        f_crit = float(f_dist.ppf(1.0 - self.alpha, k, max(1, n - k)))
        self.t2_limit_ = (k * (n - 1) * (n + 1)) / (n * max(1, n - k)) * f_crit

        # Jackson-Mudholkar (1979) analytical SPE (Q-statistic) upper control limit
        resid_eigvals = full_pca.explained_variance_[k:]
        theta1 = float(np.sum(resid_eigvals))
        theta2 = float(np.sum(resid_eigvals ** 2))
        theta3 = float(np.sum(resid_eigvals ** 3))
        if theta1 > 0 and theta2 > 0:
            h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2 ** 2))
            h0 = max(h0, 1e-3)
            z_alpha = float(norm_dist.ppf(1.0 - self.alpha))
            inner = (z_alpha * np.sqrt(2.0 * theta2 * (h0 ** 2)) / theta1) + 1.0 + (
                theta2 * h0 * (h0 - 1.0) / (theta1 ** 2)
            )
            self.spe_limit_ = float(theta1 * (max(inner, 1e-6) ** (1.0 / h0)))
        else:
            _, spe_train, _ = self.score(X_normal)
            self.spe_limit_ = float(np.percentile(spe_train, 99.0))
        return self

    def score(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (T^2, SPE, per-variable squared residual matrix)."""
        if self.pca is None:
            raise RuntimeError("TepPcaDetector must be fit before calling score().")
        X_scaled = self.scaler.transform(X[self.feature_columns])
        scores = self.pca.transform(X_scaled)
        eigvals = np.maximum(self.pca.explained_variance_, 1e-12)
        t2 = np.sum((scores ** 2) / eigvals, axis=1)

        reconstructed = self.pca.inverse_transform(scores)
        sq_residuals = (X_scaled - reconstructed) ** 2
        spe = np.sum(sq_residuals, axis=1)
        return t2, spe, sq_residuals


def diagnose_hydraulic_subsystems(
    bundle: DatasetBundle,
    persist: bool = True,
    models_root: Path | None = None,
) -> FaultDiagnosisReport:
    """Multi-grade subsystem fault diagnosis on UCI Hydraulic 447 (block-grouped)."""
    if bundle.dataset_id != "uci_hydraulic_447":
        raise ValueError("Expected uci_hydraulic_447 bundle.")

    df = bundle.df
    blocks = assign_hydraulic_condition_blocks(df)
    X = df[bundle.feature_columns]
    all_channels = list(bundle.feature_columns)

    baseline_mask = (
        (df["cooler_condition"] == 100)
        & (df["valve_condition"] == 100)
        & (df["pump_leakage"] == 0)
        & (df["accumulator_bar"] == 130)
        & (df["stable_flag"] == 0)
    )

    subsystem_defs = {
        "cooler_condition": {
            "severe_val": 3,
            "optimal_val": 100,
            "description": "Cooler efficiency grades (3=near-failure, 20=reduced, 100=optimal)",
        },
        "valve_condition": {
            "severe_val": 73,
            "optimal_val": 100,
            "description": "Valve switching grades (73=near-failure, 80=severe lag, 90=small lag, 100=optimal)",
        },
        "pump_leakage": {
            "severe_val": 2,
            "optimal_val": 0,
            "description": "Internal pump leakage grades (0=none, 1=weak, 2=severe)",
        },
        "accumulator_bar": {
            "severe_val": 90,
            "optimal_val": 130,
            "description": "Hydraulic accumulator pressure (90=near-failure, 100/115=reduced, 130=optimal)",
        },
    }

    per_subsystem: list[dict[str, Any]] = []
    signatures: dict[str, list[FaultSignature]] = {}
    trained_models: dict[str, Any] = {}

    for target_col, info in subsystem_defs.items():
        y = df[target_col].to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
        train_idx, test_idx = next(sgkf.split(X, y, groups=blocks))

        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X.iloc[train_idx], y[train_idx])
        preds = clf.predict(X.iloc[test_idx])

        bal_acc = float(balanced_accuracy_score(y[test_idx], preds))
        macro_f1 = float(f1_score(y[test_idx], preds, average="macro", zero_division=0))
        per_subsystem.append(
            {
                "subsystem": target_col,
                "description": info["description"],
                "classes": [int(c) for c in sorted(np.unique(y))],
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "balanced_accuracy": round(bal_acc, 4),
                "macro_f1": round(macro_f1, 4),
            }
        )
        trained_models[target_col] = clf

        # Compare severe fault grade against subsystem's own optimal grade across steady cycles
        opt_mask = (df[target_col] == info["optimal_val"]) & (df["stable_flag"] == 0)
        sev_mask = (df[target_col] == info["severe_val"]) & (df["stable_flag"] == 0)
        if not opt_mask.any():
            opt_mask = baseline_mask
        signatures[target_col] = _compute_group_signatures(
            df=df,
            baseline_mask=opt_mask,
            fault_mask=sev_mask,
            channels=all_channels,
            dataset_id="uci_hydraulic_447",
            top_k=6,
        )

    if persist:
        out_dir = (Path(models_root) if models_root else DEFAULT_DIAGNOSIS_MODELS_ROOT) / "uci_hydraulic_447"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(trained_models, out_dir / "subsystem_classifiers.joblib")

    return FaultDiagnosisReport(
        dataset_id="uci_hydraulic_447",
        data_origin_type=bundle.data_origin_type,
        summary={
            "method": "Block-grouped Multi-Grade HistGradientBoosting + Cohen's d Sensor Shift Signatures",
            "subsystem_count": len(per_subsystem),
            "mean_balanced_accuracy": round(
                float(np.mean([m["balanced_accuracy"] for m in per_subsystem])), 4
            ),
            "mean_macro_f1": round(
                float(np.mean([m["macro_f1"] for m in per_subsystem])), 4
            ),
            "overlapping_blocks": 0,
        },
        per_fault_metrics=per_subsystem,
        fault_signatures=signatures,
        limitations=[
            "Evaluated using block-grouped splits across 194 factorial condition blocks.",
            "Signatures reflect statistical sensor shifts on the ZeMA test rig, not field repair records.",
        ],
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def diagnose_tep_faults(
    bundle: DatasetBundle,
    persist: bool = True,
    models_root: Path | None = None,
) -> FaultDiagnosisReport:
    """Unsupervised PCA T^2/SPE fault detection + 22-class fault diagnosis on TEP."""
    if bundle.dataset_id != "tep_benchmark":
        raise ValueError("Expected tep_benchmark bundle.")

    df = bundle.df
    feature_cols = list(bundle.feature_columns)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    normal_train = train_df[train_df["fault_id"] == 0][feature_cols]
    pca_detector = TepPcaDetector(variance_threshold=0.90, alpha=0.0027).fit(normal_train)

    # Evaluate PCA SPE & T^2 on d00_te (false alarm rate) and active faults sample > 160
    normal_test = test_df[test_df["fault_id"] == 0][feature_cols]
    t2_norm, spe_norm, _ = pca_detector.score(normal_test)
    far_spe = float(np.mean(spe_norm > pca_detector.spe_limit_))
    far_t2 = float(np.mean(t2_norm > pca_detector.t2_limit_))

    # Multi-class fault diagnosis classifier trained strictly on d00..d21
    clf = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(train_df[feature_cols], train_df["fault_id"].to_numpy())

    # Evaluate on active fault window (sample_idx > 160 for faults 1..21) + normal d00_te
    eval_mask = (test_df["fault_id"] == 0) | (test_df["sample_idx"] > 160)
    eval_df = test_df.loc[eval_mask].reset_index(drop=True)
    eval_preds = clf.predict(eval_df[feature_cols])
    overall_macro_f1 = float(
        f1_score(eval_df["fault_id"].to_numpy(), eval_preds, average="macro", zero_division=0)
    )
    overall_bal_acc = float(
        balanced_accuracy_score(eval_df["fault_id"].to_numpy(), eval_preds)
    )

    per_fault_metrics: list[dict[str, Any]] = []
    signatures: dict[str, list[FaultSignature]] = {}
    catalog = get_sensor_catalog("tep_benchmark")

    base_train_mask = (df["split"] == "train") & (df["fault_id"] == 0)
    for fid in range(1, 22):
        sub = test_df[(test_df["fault_id"] == fid) & (test_df["sample_idx"] > 160)]
        t2_f, spe_f, sq_res = pca_detector.score(sub[feature_cols])
        det_rate_spe = float(np.mean(spe_f > pca_detector.spe_limit_))
        det_rate_t2 = float(np.mean(t2_f > pca_detector.t2_limit_))

        # First sample where 3 consecutive steps exceed SPE or T^2 limit
        alarm = (spe_f > pca_detector.spe_limit_) | (t2_f > pca_detector.t2_limit_)
        delay_steps: int | None = None
        for idx in range(len(alarm) - 2):
            if alarm[idx] and alarm[idx + 1] and alarm[idx + 2]:
                delay_steps = idx
                break

        f_preds = clf.predict(sub[feature_cols])
        diag_recall = float(np.mean(f_preds == fid))

        # Top contributing sensor by mean SPE residual
        mean_res = sq_res.mean(axis=0)
        top_idx = int(np.argmax(mean_res))
        top_ch = feature_cols[top_idx]
        top_label = catalog[top_ch].label if top_ch in catalog else top_ch

        per_fault_metrics.append(
            {
                "fault_id": int(fid),
                "pca_spe_detection_rate": round(det_rate_spe, 4),
                "pca_t2_detection_rate": round(det_rate_t2, 4),
                "detection_delay_minutes": (delay_steps * 3) if delay_steps is not None else None,
                "diagnosis_recall": round(diag_recall, 4),
                "top_spe_contributor": f"{top_ch} ({top_label})",
            }
        )

        flt_mask = (df["split"] == "test") & (df["fault_id"] == fid) & (df["sample_idx"] > 160)
        signatures[f"fault_{fid}"] = _compute_group_signatures(
            df=df,
            baseline_mask=base_train_mask,
            fault_mask=flt_mask,
            channels=feature_cols,
            dataset_id="tep_benchmark",
            top_k=5,
        )

    if persist:
        out_dir = (Path(models_root) if models_root else DEFAULT_DIAGNOSIS_MODELS_ROOT) / "tep_benchmark"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pca_detector": pca_detector, "fault_classifier": clf}, out_dir / "tep_diagnosis.joblib")

    return FaultDiagnosisReport(
        dataset_id="tep_benchmark",
        data_origin_type=bundle.data_origin_type,
        summary={
            "method": "PCA T^2 & SPE Detection + 22-Class RandomForest Fault Diagnosis",
            "pca_components_retained": pca_detector.n_components_,
            "d00_te_false_alarm_rate_spe": round(far_spe, 4),
            "d00_te_false_alarm_rate_t2": round(far_t2, 4),
            "active_fault_macro_f1": round(overall_macro_f1, 4),
            "active_fault_balanced_accuracy": round(overall_bal_acc, 4),
        },
        per_fault_metrics=per_fault_metrics,
        fault_signatures=signatures,
        limitations=[
            "Process simulation benchmark (not real physical factory logs).",
            "Subtle TEP disturbances (notably Faults 3, 9, and 15) overlap normal closed-loop variation in single-sample classification.",
        ],
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def diagnose_ai4i_modes(bundle: DatasetBundle) -> FaultDiagnosisReport:
    """Evaluate AI4I 2020 failure-mode diagnosis and extract mode sensor signatures."""
    if bundle.dataset_id != "ai4i_2020":
        raise ValueError("Expected ai4i_2020 bundle.")

    df = bundle.df.copy()
    # One-hot encode Type numerically for diagnostic classification on UDI <= 7500 -> > 7500
    X_full = pd.get_dummies(df[bundle.feature_columns], columns=["Type"], drop_first=False)
    train_mask = df["UDI"] <= 7500
    test_mask = df["UDI"] > 7500

    modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    numeric_channels = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    baseline_mask = df["Machine failure"] == 0

    per_mode: list[dict[str, Any]] = []
    signatures: dict[str, list[FaultSignature]] = {}

    for mode in modes:
        y = df[mode].astype(int).to_numpy()
        y_train, y_test = y[train_mask], y[test_mask]
        test_pos = int(y_test.sum())

        if test_pos > 0 and int(y_train.sum()) > 0:
            clf = RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )
            clf.fit(X_full.loc[train_mask], y_train)
            preds = clf.predict(X_full.loc[test_mask])
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec = float(recall_score(y_test, preds, zero_division=0))
            f1 = float(f1_score(y_test, preds, zero_division=0))
        else:
            prec, rec, f1 = 0.0, 0.0, 0.0

        per_mode.append(
            {
                "mode": mode,
                "train_positives": int(y_train.sum()),
                "test_positives": test_pos,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
        signatures[mode] = _compute_group_signatures(
            df=df,
            baseline_mask=baseline_mask,
            fault_mask=df[mode] == 1,
            channels=numeric_channels,
            dataset_id="ai4i_2020",
            top_k=5,
        )

    untagged_failures = int(
        ((df["Machine failure"] == 1) & (df[modes].sum(axis=1) == 0)).sum()
    )
    rnf_uncounted = int(((df["RNF"] == 1) & (df["Machine failure"] == 0)).sum())

    return FaultDiagnosisReport(
        dataset_id="ai4i_2020",
        data_origin_type=bundle.data_origin_type,
        summary={
            "method": "Forward UDI Per-Mode RandomForest Diagnosis + Mode Sensor Signatures",
            "modes_evaluated": modes,
            "untagged_machine_failures": untagged_failures,
            "rnf_rows_with_machine_failure_zero": rnf_uncounted,
        },
        per_fault_metrics=per_mode,
        fault_signatures=signatures,
        limitations=[
            "Synthetic equation-generated benchmark (not real physical machine logs).",
            f"Audit caveat preserved: {untagged_failures} Machine failure=1 rows lack a mode tag, and {rnf_uncounted} RNF=1 rows have Machine failure=0.",
            "RNF is stochastic random noise by design and cannot be reliably predicted from sensor inputs.",
        ],
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
