"""Custom CSV Ingestion and Adaptive Analysis Engine.

Allows users to upload arbitrary industrial telemetry or tabular CSV files,
performs non-fabricating quality audits, adaptive baseline monitoring, fault/anomaly
diagnosis, leakage-free risk prediction & SHAP (or honest unsupervised anomaly
scoring when no target label exists), gated PCMCI+ temporal causal discovery,
bounded What-If sensitivity, and grounded AI Assistant evidence synthesis.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from causaltwin.causal.scm import fit_observational_scm
from causaltwin.datasets.preprocessing import DataQualityReport, DatasetBundle, inspect_dataframe
from causaltwin.diagnosis.engine import FaultSignature
from causaltwin.explainability.explainer import FeatureAttribution
from causaltwin.monitoring.drift_and_trust import compute_dynamic_drift, compute_sensor_trust
from causaltwin.monitoring.engine import SensorBaseline, SensorDeviation, _classify_sensor_severity, _classify_status
from causaltwin.robustness.fault_injection import run_interactive_fault_injection

CUSTOM_ORIGIN_TYPES = {
    "user_uploaded_csv",
    "real_physical_sensor_telemetry",
    "process_simulation_benchmark",
    "synthetic_benchmark",
}

LIKELY_TARGET_NAMES = (
    "failure",
    "fault",
    "target",
    "label",
    "anomaly",
    "defect",
    "status",
    "broken",
    "is_fault",
    "machine_failure",
)

LIKELY_TIME_NAMES = (
    "timestamp",
    "time",
    "datetime",
    "date",
    "step",
    "sample",
    "cycle",
    "index",
    "elapsed",
)


def _slugify(name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(name).stem).strip("_").lower()
    return (stem or "uploaded_csv")[:36]


def _detect_time_column(df: pd.DataFrame, requested: str | None) -> tuple[str | None, float | None]:
    """Identify an explicit or monotonic sequential time/order column without inventing timestamps."""
    req_norm = (requested or "").strip()
    if req_norm.lower() in ("__none__", "none"):
        return None, None
    if req_norm and req_norm.lower() not in ("auto", "__auto__"):
        if req_norm not in df.columns:
            raise ValueError(f"Requested time column '{req_norm}' not found in CSV.")
        col = req_norm
    else:
        col = None
        lowered = {c.lower(): c for c in df.columns}
        for key in LIKELY_TIME_NAMES:
            for lc, orig in lowered.items():
                if key in lc:
                    col = orig
                    break
            if col:
                break

    if col is None:
        return None, None

    ser = df[col]
    if pd.api.types.is_numeric_dtype(ser):
        vals = ser.dropna().to_numpy(dtype=np.float64)
        if len(vals) >= 2 and np.all(np.diff(vals) >= 0):
            diffs = np.diff(vals)
            pos_diffs = diffs[diffs > 0]
            dt = float(np.median(pos_diffs)) if len(pos_diffs) else None
            return col, dt
        return col, None

    parsed = pd.to_datetime(ser, errors="coerce")
    if parsed.notna().sum() >= max(2, int(0.8 * len(df))):
        diffs = parsed.dropna().diff().dt.total_seconds().dropna()
        pos = diffs[diffs > 0]
        dt = float(pos.median()) if not pos.empty else None
        return col, dt
    return col, None


def _coerce_binary_target(series: pd.Series) -> np.ndarray | None:
    """Convert binary numeric/boolean/string failure labels into 0/1 ints if valid."""
    non_null = series.dropna()
    uniq = list(dict.fromkeys(non_null.tolist()))
    if len(uniq) != 2:
        return None
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        vals = non_null.to_numpy(dtype=np.float64)
        if set(np.unique(vals)).issubset({0.0, 1.0}):
            return series.fillna(0).astype(int).to_numpy()
        hi = max(uniq)
        return (series == hi).astype(int).to_numpy()
    low_tokens = {"0", "false", "no", "normal", "ok", "healthy", "none", "pass"}
    mapped = series.astype(str).str.strip().str.lower().map(lambda v: 0 if v in low_tokens else 1)
    if mapped.nunique() == 2:
        return mapped.to_numpy(dtype=int)
    pos_label = str(uniq[-1]).strip().lower()
    return (series.astype(str).str.strip().str.lower() == pos_label).astype(int).to_numpy()


def _detect_target_column(df: pd.DataFrame, requested: str | None, exclude: set[str]) -> str | None:
    req_norm = (requested or "").strip()
    if req_norm.lower() in ("__none__", "none"):
        return None
    if req_norm and req_norm.lower() not in ("auto", "__auto__"):
        if req_norm not in df.columns:
            raise ValueError(f"Requested target column '{req_norm}' not found in CSV.")
        if _coerce_binary_target(df[req_norm]) is None:
            raise ValueError(
                f"Target column '{req_norm}' must contain exactly 2 distinct classes (e.g., 0/1 or normal/fault)."
            )
        return req_norm

    # Auto-detect only when column name strongly indicates failure/fault/label AND has 2 classes.
    for col in df.columns:
        if col in exclude:
            continue
        lc = col.lower()
        if any(tok in lc for tok in LIKELY_TARGET_NAMES) and _coerce_binary_target(df[col]) is not None:
            return col
    return None


def _select_numeric_features(df: pd.DataFrame, excluded: set[str]) -> list[str]:
    feats: list[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = df[col].dropna()
        if len(s) < 3:
            continue
        if float(s.std(ddof=0)) <= 1e-12:
            continue
        # Exclude pure monotonic row-id integer counters (0,1,2...N-1) if named like an ID.
        if any(tok in col.lower() for tok in ("id", "index", "row")) and s.is_monotonic_increasing:
            if len(s.unique()) == len(df):
                continue
        feats.append(str(col))
    return feats


def _build_baseline_mask(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str | None,
    baseline_mode: str,
) -> tuple[pd.Series, str]:
    if target_col and baseline_mode in {"auto", "target_zero"}:
        y = _coerce_binary_target(df[target_col])
        if y is not None and int((y == 0).sum()) >= 5:
            mask = pd.Series(y == 0, index=df.index)
            return mask, f"Observed non-failure rows ({target_col} == 0, n={int(mask.sum())})"

    if baseline_mode == "first_quarter":
        n_base = max(5, len(df) // 4)
        mask = pd.Series([i < n_base for i in range(len(df))], index=df.index)
        return mask, f"Initial {n_base} operating observations (first 25% of CSV)"

    # Default unsupervised baseline: central 50% multivariate robust IQR rows.
    num_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    med = num_df.median()
    iqr = (num_df.quantile(0.75) - num_df.quantile(0.25)).replace(0.0, np.nan)
    std = num_df.std(ddof=0).replace(0.0, 1.0)
    scale = (iqr / 1.349).fillna(std).clip(lower=1e-6)
    z_max = ((num_df - med).abs() / scale).fillna(0.0).max(axis=1)
    thresh = float(np.percentile(z_max, 55))
    mask = z_max <= thresh
    if int(mask.sum()) < 5:
        mask = pd.Series([True] * len(df), index=df.index)
    return mask, f"Central empirical distribution ({int(mask.sum())} lowest-deviation rows)"


def _compute_baseline_and_scores(
    df: pd.DataFrame,
    feature_cols: list[str],
    baseline_mask: pd.Series,
) -> tuple[dict[str, SensorBaseline], np.ndarray]:
    base_df = df.loc[baseline_mask]
    baselines: dict[str, SensorBaseline] = {}
    z_cols: list[np.ndarray] = []

    for col in feature_cols:
        b_vals = pd.to_numeric(base_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        all_s = pd.to_numeric(df[col], errors="coerce")
        all_vals = all_s.dropna().to_numpy(dtype=np.float64)
        if len(all_vals) == 0:
            continue
        if len(b_vals) == 0:
            b_vals = all_vals

        b_med = float(np.median(b_vals))
        b_mean = float(np.mean(b_vals))
        b_std = float(np.std(b_vals, ddof=1)) if len(b_vals) > 1 else 0.0
        q75, q25 = np.percentile(all_vals, [75, 25])
        iqr = float(q75 - q25)
        scale = max(b_std, 0.15 * (iqr / 1.349), 1e-6)

        baselines[col] = SensorBaseline(
            channel=col,
            label=col,
            unit="",
            category="Numeric Sensor",
            baseline_median=b_med,
            baseline_mean=b_mean,
            baseline_std=b_std,
            scale=float(scale),
            global_min=float(np.min(all_vals)),
            global_max=float(np.max(all_vals)),
            global_q05=float(np.percentile(all_vals, 5)),
            global_q95=float(np.percentile(all_vals, 95)),
        )
        filled = all_s.fillna(b_med).to_numpy(dtype=np.float64)
        z_cols.append(np.abs(filled - b_med) / scale)

    z_mat = np.column_stack(z_cols)
    top_k = min(5, z_mat.shape[1])
    sorted_z = np.sort(z_mat, axis=1)[:, -top_k:]
    scores = np.sqrt(np.mean(np.square(sorted_z), axis=1))
    return baselines, scores


def ingest_custom_csv(
    *,
    csv_text: str,
    filename: str,
    custom_root: Path,
    dataset_name: str | None = None,
    target_column: str | None = None,
    time_column: str | None = None,
    data_origin_type: str = "user_uploaded_csv",
    baseline_mode: str = "auto",
) -> dict[str, Any]:
    """Validate, audit, train models/baselines, and persist a custom uploaded CSV."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Uploaded CSV is empty.")

    origin = data_origin_type if data_origin_type in CUSTOM_ORIGIN_TYPES else "user_uploaded_csv"
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty or len(df) < 10:
        raise ValueError(f"Uploaded CSV must contain at least 10 rows (got {len(df)}).")
    if len(df.columns) < 2:
        raise ValueError("Uploaded CSV must contain at least 2 columns.")

    # Clean column whitespace safely
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    detected_time, dt_sec = _detect_time_column(df, time_column)
    exclude_set: set[str] = set()
    if detected_time:
        exclude_set.add(detected_time)

    detected_target = _detect_target_column(df, target_column, exclude_set)
    if detected_target:
        exclude_set.add(detected_target)

    feature_cols = _select_numeric_features(df, exclude_set)
    if not feature_cols:
        raise ValueError("No usable non-constant numeric sensor columns found in uploaded CSV.")

    # Create unique persistent dataset_id prefixed with 'custom_'
    base_slug = f"custom_{_slugify(dataset_name or filename)}"
    custom_root.mkdir(parents=True, exist_ok=True)
    dataset_id = base_slug
    suffix = 2
    while (custom_root / dataset_id).exists():
        dataset_id = f"{base_slug}_{suffix}"
        suffix += 1

    # Add deterministic order column without overwriting user columns
    order_col = detected_time if detected_time and pd.api.types.is_numeric_dtype(df[detected_time]) else "__row_index"
    df_store = df.copy()
    if order_col == "__row_index":
        df_store[order_col] = np.arange(len(df_store), dtype=np.int64)

    target_list = [detected_target] if detected_target else []
    qreport: DataQualityReport = inspect_dataframe(
        df=df_store,
        dataset_id=dataset_id,
        feature_columns=feature_cols,
        target_columns=target_list,
        order_column=order_col,
        time_column=detected_time,
        sampling_interval_seconds=dt_sec,
    )

    baseline_mask, baseline_desc = _build_baseline_mask(df_store, feature_cols, detected_target, baseline_mode)
    baselines, anomaly_scores = _compute_baseline_and_scores(df_store, feature_cols, baseline_mask)

    # Train predictive risk model (supervised RF + SHAP) OR unsupervised IsolationForest
    prediction_artifacts: dict[str, Any] = _fit_custom_predictor(
        df=df_store,
        dataset_id=dataset_id,
        origin=origin,
        feature_cols=feature_cols,
        target_col=detected_target,
        is_temporal=bool(detected_time or qreport.is_monotonic_ordered),
        anomaly_scores=anomaly_scores,
        baselines=baselines,
    )

    ds_dir = custom_root / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    df_store.to_parquet(ds_dir / "data.parquet", index=False)
    joblib.dump(prediction_artifacts, ds_dir / "predictor.joblib")

    display_name = (dataset_name or Path(filename).stem).strip() or dataset_id
    metadata = {
        "dataset_id": dataset_id,
        "name": display_name,
        "is_custom": True,
        "data_origin_type": origin,
        "filename": Path(filename).name,
        "task_name": prediction_artifacts["task_name"],
        "target_column": detected_target,
        "time_column": detected_time,
        "order_column": order_col,
        "sampling_interval_seconds": dt_sec,
        "feature_columns": feature_cols,
        "baseline_description": baseline_desc,
        "baseline_mask": [bool(x) for x in baseline_mask.tolist()],
        "has_supervised_target": bool(prediction_artifacts["has_supervised_target"]),
        "default_record_pos": int(np.argmax(anomaly_scores)),
        "quality_report": asdict(qreport),
        "uploaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ds_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _split_custom_supervised(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    is_temporal: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, str] | None:
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_all = _coerce_binary_target(df[target_col])
    if y_all is None or len(df) < 25:
        return None
    pos_cnt = int((y_all == 1).sum())
    neg_cnt = int((y_all == 0).sum())
    if pos_cnt < 5 or neg_cnt < 5:
        return None

    if is_temporal:
        split_pt = int(len(df) * 0.75)
        y_tr_c, y_te_c = y_all[:split_pt], y_all[split_pt:]
        if len(np.unique(y_tr_c)) == 2 and len(np.unique(y_te_c)) == 2:
            return (
                X_all.iloc[:split_pt].reset_index(drop=True),
                X_all.iloc[split_pt:].reset_index(drop=True),
                y_tr_c,
                y_te_c,
                f"Chronological 75/25 holdout ({split_pt} train / {len(df) - split_pt} test)",
            )
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.25, stratify=y_all, random_state=42
        )
        return (
            X_train.reset_index(drop=True),
            X_test.reset_index(drop=True),
            y_train,
            y_test,
            "Stratified 75/25 holdout (chronological holdout lacked both classes)",
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=42
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train,
        y_test,
        "Stratified 75/25 holdout",
    )


def _fit_custom_predictor(
    *,
    df: pd.DataFrame,
    dataset_id: str,
    origin: str,
    feature_cols: list[str],
    target_col: str | None,
    is_temporal: bool,
    anomaly_scores: np.ndarray,
    baselines: dict[str, SensorBaseline],
) -> dict[str, Any]:
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    split_res = (
        _split_custom_supervised(df, feature_cols, target_col, is_temporal)
        if target_col
        else None
    )

    if split_res is not None:
        X_train, X_test, y_train, y_test, split_strategy = split_res

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        metrics = {
            "model_name": "random_forest",
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, preds)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

        # Global SHAP via TreeExplainer on transformed holdout sample
        X_te_t = pipe.named_steps["scaler"].transform(pipe.named_steps["imputer"].transform(X_test.iloc[: min(200, len(X_test))]))
        explainer = shap.TreeExplainer(pipe.named_steps["clf"])
        raw_shap = explainer.shap_values(X_te_t)
        sv = _extract_class1_shap(raw_shap)
        mean_abs = np.mean(np.abs(sv), axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:10]
        global_feats = [
            asdict(
                FeatureAttribution(
                    feature=feature_cols[i],
                    display_name=feature_cols[i],
                    unit="",
                    raw_value=None,
                    attribution=round(float(mean_abs[i]), 5),
                    direction="global_magnitude",
                )
            )
            for i in top_idx
        ]

        X_tr_imp = pipe.named_steps["imputer"].transform(X_train)
        tr_mean = X_tr_imp.mean(axis=0)
        tr_std = np.where(X_tr_imp.std(axis=0, ddof=0) < 1e-9, 1.0, X_tr_imp.std(axis=0, ddof=0))
        tr_z = (X_tr_imp - tr_mean) / tr_std

        return {
            "has_supervised_target": True,
            "task_name": f"{target_col}",
            "target_description": f"Binary target '{target_col}' from uploaded CSV",
            "split_strategy": split_strategy,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "feature_columns": feature_cols,
            "pipeline": pipe,
            "metrics": metrics,
            "global_top_features": global_feats,
            "global_sample_count": int(len(X_te_t)),
            "train_mean": tr_mean,
            "train_std": tr_std,
            "train_z": tr_z,
            "train_corr": pd.DataFrame(X_tr_imp, columns=feature_cols).corr().fillna(0.0),
        }

    # Honest Unsupervised Anomaly Risk Mode (IsolationForest + baseline z-deviations)
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imp = imp.fit_transform(X_all)
    X_sc = scaler.fit_transform(X_imp)
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=42)
    iso.fit(X_sc)

    tr_mean = X_imp.mean(axis=0)
    tr_std = np.where(X_imp.std(axis=0, ddof=0) < 1e-9, 1.0, X_imp.std(axis=0, ddof=0))
    tr_z = (X_imp - tr_mean) / tr_std

    # Global unsupervised importance: mean standardized |z| across observations
    mean_z = np.mean(np.abs(tr_z), axis=0)
    top_idx = np.argsort(mean_z)[::-1][:10]
    global_feats = [
        asdict(
            FeatureAttribution(
                feature=feature_cols[i],
                display_name=feature_cols[i],
                unit="",
                raw_value=None,
                attribution=round(float(mean_z[i] / max(mean_z.sum(), 1e-6)), 5),
                direction="global_magnitude",
            )
        )
        for i in top_idx
    ]

    return {
        "has_supervised_target": False,
        "task_name": "anomaly_detection",
        "target_description": "Unsupervised multivariate anomaly risk (no supervised failure label selected)",
        "split_strategy": "Unsupervised full-dataset anomaly baseline (no failure target column)",
        "train_size": int(len(df)),
        "test_size": 0,
        "train_positive_rate": 0.0,
        "test_positive_rate": 0.0,
        "feature_columns": feature_cols,
        "imputer": imp,
        "scaler": scaler,
        "iso_forest": iso,
        "metrics": None,
        "global_top_features": global_feats,
        "global_sample_count": int(len(df)),
        "train_mean": tr_mean,
        "train_std": tr_std,
        "train_z": tr_z,
        "train_corr": pd.DataFrame(X_imp, columns=feature_cols).corr().fillna(0.0),
        "anomaly_scores_ref": anomaly_scores,
        "baselines_ref": baselines,
    }


def _extract_class1_shap(raw_shap: Any) -> np.ndarray:
    arr = np.asarray(raw_shap)
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1], dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1].astype(np.float64)
    return arr.astype(np.float64)


def _predict_custom_row_prob(art: dict[str, Any], row_df: pd.DataFrame) -> float:
    if art["has_supervised_target"]:
        return float(art["pipeline"].predict_proba(row_df)[0, 1])
    X_imp = art["imputer"].transform(row_df)
    X_sc = art["scaler"].transform(X_imp)
    # IsolationForest decision_function: negative = anomalous, positive = inlier.
    raw_score = float(-art["iso_forest"].decision_function(X_sc)[0])
    # Smooth logistic calibration centered around boundary 0.0 -> 0.5 probability
    return float(1.0 / (1.0 + math.exp(-5.0 * raw_score)))


class CustomCsvService:
    """Manages persistence, monitoring, prediction, causal discovery, and What-If for custom CSVs."""

    def __init__(self, project_root: Path) -> None:
        self.custom_root = Path(project_root) / "data" / "custom"
        self._cache: dict[str, dict[str, Any]] = {}
        self._bench_cache: dict[str, dict[str, Any]] = {}

    def list_custom_datasets(self) -> list[dict[str, Any]]:
        if not self.custom_root.exists():
            return []
        items: list[dict[str, Any]] = []
        for sub in sorted(self.custom_root.iterdir()):
            meta_path = sub / "metadata.json"
            pq_path = sub / "data.parquet"
            if not (sub.is_dir() and meta_path.exists() and pq_path.exists()):
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            qr = meta.get("quality_report") or {}
            items.append(
                {
                    "dataset_id": meta["dataset_id"],
                    "name": f"{meta['name']} (Uploaded CSV)",
                    "data_origin_type": meta.get("data_origin_type", "user_uploaded_csv"),
                    "is_loaded": True,
                    "is_custom": True,
                    "row_count": qr.get("row_count"),
                    "column_count": qr.get("column_count"),
                    "default_task": meta.get("task_name", "anomaly_detection"),
                    "available_tasks": [meta.get("task_name", "anomaly_detection")],
                    "compatibility": {
                        "monitoring": "compatible",
                        "failure_prediction": "compatible" if meta.get("has_supervised_target") else "unsupervised",
                        "temporal_causal_discovery": "conditional",
                    },
                }
            )
        return items

    def is_custom_id(self, dataset_id: str) -> bool:
        return dataset_id.startswith("custom_") and (self.custom_root / dataset_id / "metadata.json").exists()

    def delete_custom_dataset(self, dataset_id: str) -> None:
        if not dataset_id.startswith("custom_"):
            raise ValueError("Only user-uploaded custom datasets can be deleted.")
        target_dir = self.custom_root / dataset_id
        if not target_dir.exists():
            raise KeyError(f"Custom dataset '{dataset_id}' not found.")
        shutil.rmtree(target_dir)
        self._cache.pop(dataset_id, None)
        self._bench_cache.pop(dataset_id, None)

    def _load(self, dataset_id: str) -> dict[str, Any]:
        if dataset_id not in self._cache:
            d = self.custom_root / dataset_id
            if not (d / "metadata.json").exists():
                raise KeyError(f"Custom dataset '{dataset_id}' not found.")
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
            df = pd.read_parquet(d / "data.parquet")
            art = joblib.load(d / "predictor.joblib")
            base_mask = pd.Series(meta["baseline_mask"], index=df.index)
            baselines, scores = _compute_baseline_and_scores(df, meta["feature_columns"], base_mask)
            self._cache[dataset_id] = {
                "meta": meta,
                "df": df,
                "art": art,
                "base_mask": base_mask,
                "baselines": baselines,
                "scores": scores,
            }
        return self._cache[dataset_id]

    def get_dataset_meta(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta = st["meta"]
        qr = meta["quality_report"]
        task_name = meta.get("task_name", "anomaly_detection")
        return {
            "dataset_id": dataset_id,
            "name": f"{meta['name']} (Uploaded CSV)",
            "data_origin_type": meta["data_origin_type"],
            "is_custom": True,
            "default_task": task_name,
            "available_tasks": [task_name],
            "default_record_pos": int(meta.get("default_record_pos", 0)),
            "row_count": qr.get("row_count"),
            "column_count": qr.get("column_count"),
            "verification": {
                "known_limitations": [
                    f"User-uploaded CSV '{meta['filename']}' ({qr['row_count']} rows, {len(meta['feature_columns'])} numeric signals).",
                    "Controlled maintenance intervention histories are not provided; outputs are observational/predictive only.",
                ]
            },
        }

    def get_monitoring_summary(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, baselines, scores = st["meta"], st["df"], st["baselines"], st["scores"]
        statuses = pd.Series([_classify_status(float(s)) for s in scores])
        status_counts = {lvl: int((statuses == lvl).sum()) for lvl in ("Healthy", "Attention Required", "High Risk", "Critical")}
        base_scores = scores[st["base_mask"].to_numpy()]

        tcol = meta.get("target_column")
        if tcol and tcol in df.columns:
            y = _coerce_binary_target(df[tcol])
            fault_mask = (y == 1) if y is not None else (scores >= 4.5)
            fault_label = f"Target positives ({tcol} == 1)"
        else:
            fault_mask = scores >= max(float(np.percentile(scores, 85)), 2.0)
            fault_label = "Top anomalous observations (anomaly index >= p85)"
        fault_scores = scores[fault_mask] if int(fault_mask.sum()) > 0 else scores[-1:]

        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "row_count": int(len(df)),
            "monitored_channel_count": len(baselines),
            "baseline_description": meta["baseline_description"],
            "baseline_row_count": int(st["base_mask"].sum()),
            "status_distribution": status_counts,
            "separation_check": {
                "baseline_mean_anomaly_index": round(float(np.mean(base_scores)), 3),
                "baseline_p95_anomaly_index": round(float(np.percentile(base_scores, 95)), 3),
                "fault_subset_label": fault_label,
                "fault_row_count": int(fault_mask.sum()),
                "fault_mean_anomaly_index": round(float(np.mean(fault_scores)), 3),
                "fault_p95_anomaly_index": round(float(np.percentile(fault_scores, 95)), 3),
            },
            "sensor_baselines": {k: asdict(v) for k, v in baselines.items()},
            "sensor_trust": compute_sensor_trust(df, baselines),
        }

    def get_record_assessment(self, dataset_id: str, record_pos: int) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, baselines = st["meta"], st["df"], st["baselines"]
        if not 0 <= record_pos < len(df):
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {len(df) - 1}].")
        row = df.iloc[record_pos]
        tcol = meta.get("time_column")
        rec_id = f"{tcol}={row[tcol]}" if tcol and tcol in df.columns else f"row_{record_pos}"

        deviations: list[SensorDeviation] = []
        primary_readings: dict[str, dict[str, Any]] = {}
        for idx, (col, base) in enumerate(baselines.items()):
            raw = row[col]
            val = float(raw) if pd.notna(raw) else base.baseline_median
            z = float((val - base.baseline_median) / base.scale)
            sev = _classify_sensor_severity(abs(z))
            if idx < 12:
                primary_readings[col] = {
                    "label": base.label,
                    "unit": "",
                    "category": base.category,
                    "value": round(val, 4),
                    "baseline_median": round(base.baseline_median, 4),
                    "z_score": round(z, 2),
                    "severity": sev,
                }
            deviations.append(
                SensorDeviation(
                    channel=col,
                    label=base.label,
                    unit="",
                    category=base.category,
                    actual_value=round(val, 4),
                    baseline_median=round(base.baseline_median, 4),
                    z_score=round(z, 2),
                    severity=sev,
                )
            )
        deviations.sort(key=lambda d: abs(d.z_score), reverse=True)
        top_k = min(5, len(deviations))
        anomaly_index = float(np.sqrt(np.mean([d.z_score ** 2 for d in deviations[:top_k]])))
        abnormal = [asdict(d) for d in deviations if abs(d.z_score) >= 2.0][:10]

        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "record_id": rec_id,
            "status": _classify_status(anomaly_index),
            "anomaly_index": round(anomaly_index, 3),
            "baseline_description": meta["baseline_description"],
            "abnormal_sensors": abnormal,
            "primary_readings": primary_readings,
            "limitations": f"User-uploaded CSV '{meta['filename']}'. Deviations are computed relative to: {meta['baseline_description']}.",
        }

    def get_trends(self, dataset_id: str, limit: int = 500) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, baselines, scores = st["meta"], st["df"], st["baselines"], st["scores"]
        n = min(limit, len(df))
        sub = df.iloc[:n]
        sub_scores = scores[:n]
        # Pick top 5 highest-variance / most deviating channels
        chans = sorted(
            meta["feature_columns"],
            key=lambda c: float(np.max(np.abs((pd.to_numeric(sub[c], errors="coerce").fillna(baselines[c].baseline_median) - baselines[c].baseline_median) / baselines[c].scale))),
            reverse=True,
        )[:5]
        tcol = meta.get("time_column")
        x_vals = [str(v) if not pd.api.types.is_numeric_dtype(sub[tcol]) else float(v) for v in sub[tcol]] if (tcol and tcol in sub.columns) else list(range(n))
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "x_axis_name": tcol or "row_index",
            "x_axis_label": f"{tcol} (Uploaded CSV)" if tcol else "Row Index (no timestamp column detected)",
            "is_continuous_wall_clock": bool(tcol),
            "x": x_vals,
            "series": {
                c: pd.to_numeric(sub[c], errors="coerce").fillna(baselines[c].baseline_median).round(4).tolist()
                for c in chans
            },
            "anomaly_index": np.round(sub_scores, 3).tolist(),
        }

    def get_prediction_summary(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, art = st["meta"], st["art"]
        models = [art["metrics"]] if art.get("metrics") else []
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "task_name": art["task_name"],
            "target_description": art["target_description"],
            "compatibility_status": "compatible" if art["has_supervised_target"] else "unsupervised",
            "comparison": {
                "best_model_name": "random_forest" if art["has_supervised_target"] else "isolation_forest",
                "split_strategy": art["split_strategy"],
                "train_size": art["train_size"],
                "test_size": art["test_size"],
                "models": models,
            },
            "global_xai": {
                "dataset_id": dataset_id,
                "data_origin_type": meta["data_origin_type"],
                "task_name": art["task_name"],
                "sample_count": art["global_sample_count"],
                "evidence_level": "Predictive Model Attribution (Non-Causal)" if art["has_supervised_target"] else "Unsupervised Anomaly Attribution",
                "top_features": art["global_top_features"],
            },
            "promotion_decision": {
                "decision": "KEEP_BASELINE",
                "rationale": "Trained directly on uploaded CSV.",
            },
        }

    def explain_record(self, dataset_id: str, record_pos: int) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art, baselines = st["meta"], st["df"], st["art"], st["baselines"]
        if not 0 <= record_pos < len(df):
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {len(df) - 1}].")
        feat_cols = art["feature_columns"]
        row_df = df.iloc[[record_pos]][feat_cols].apply(pd.to_numeric, errors="coerce")
        prob = _predict_custom_row_prob(art, row_df)
        risk_lbl = "Healthy" if prob < 0.2 else ("Attention Required" if prob < 0.5 else ("High Risk" if prob < 0.8 else "Critical"))

        if art["has_supervised_target"]:
            pipe = art["pipeline"]
            X_t = pipe.named_steps["scaler"].transform(pipe.named_steps["imputer"].transform(row_df))
            explainer = shap.TreeExplainer(pipe.named_steps["clf"])
            sv = _extract_class1_shap(explainer.shap_values(X_t))[0]
            base_val = float(np.atleast_1d(explainer.expected_value)[-1])
            model_name = "random_forest"
            ev_level = "Predictive Model Attribution (Non-Causal)"
        else:
            X_imp = art["imputer"].transform(row_df)[0]
            sv = np.array(
                [(float(X_imp[i]) - baselines[c].baseline_median) / baselines[c].scale for i, c in enumerate(feat_cols)],
                dtype=np.float64,
            )
            base_val = 0.0
            model_name = "isolation_forest"
            ev_level = "Unsupervised Standardized Deviation Attribution"

        order = np.argsort(np.abs(sv))[::-1][:6]
        top_drivers = []
        for idx in order:
            c = feat_cols[int(idx)]
            raw = row_df[c].iloc[0]
            val_r = round(float(raw), 4) if pd.notna(raw) else round(baselines[c].baseline_median, 4)
            contrib = float(sv[int(idx)])
            direction = "increases_risk" if (contrib >= 0 if art["has_supervised_target"] else abs(contrib) >= 2.0) else "decreases_risk"
            top_drivers.append(
                asdict(
                    FeatureAttribution(
                        feature=c,
                        display_name=c,
                        unit="",
                        raw_value=val_r,
                        attribution=round(contrib if art["has_supervised_target"] else abs(contrib), 5),
                        direction=direction,
                    )
                )
            )

        driver_txt = ", ".join(f"{d['display_name']} ({d['raw_value']})" for d in top_drivers[:3])
        summary_prefix = "Estimated risk" if art["has_supervised_target"] else "Unsupervised anomaly likelihood"
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "task_name": art["task_name"],
            "model_name": model_name,
            "predicted_probability": round(prob, 4),
            "risk_label": risk_lbl,
            "base_value": round(base_val, 4),
            "evidence_level": ev_level,
            "plain_language_summary": f"{summary_prefix} for {art['task_name']}: {prob * 100:.1f}% ({risk_lbl}). Primary drivers: {driver_txt}.",
            "top_drivers": top_drivers,
            "promotion_decision": {"decision": "KEEP_BASELINE", "rationale": "Custom CSV model."},
        }

    def get_diagnosis_report(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art, scores, baselines = st["meta"], st["df"], st["art"], st["scores"], st["baselines"]
        feat_cols = meta["feature_columns"]
        tcol = meta.get("target_column")
        if tcol and tcol in df.columns and _coerce_binary_target(df[tcol]) is not None:
            y = _coerce_binary_target(df[tcol])
            grp_name = str(tcol)
            fault_mask = y == 1
            norm_mask = y == 0
            method = f"Cohen's d Sensor Shift ({tcol}=1 vs {tcol}=0)"
        else:
            grp_name = "anomalous_observations"
            thresh = max(float(np.percentile(scores, 85)), 2.0)
            fault_mask = scores >= thresh
            norm_mask = ~fault_mask
            method = "Unsupervised Anomaly Group Shift (High-Anomaly vs Baseline)"

        if int(fault_mask.sum()) == 0:
            fault_mask = np.zeros(len(df), dtype=bool)
            fault_mask[int(np.argmax(scores))] = True
            norm_mask = ~fault_mask

        shifts: list[FaultSignature] = []
        for col in feat_cols:
            s_num = pd.to_numeric(df[col], errors="coerce")
            g0 = s_num.loc[norm_mask].dropna().to_numpy(dtype=np.float64)
            g1 = s_num.loc[fault_mask].dropna().to_numpy(dtype=np.float64)
            if len(g0) == 0 or len(g1) == 0:
                continue
            m0, m1 = float(np.mean(g0)), float(np.mean(g1))
            sd0 = float(np.std(g0, ddof=1)) if len(g0) > 1 else 0.0
            sd1 = float(np.std(g1, ddof=1)) if len(g1) > 1 else 0.0
            pooled = math.sqrt(((max(len(g0) - 1, 1) * sd0 ** 2) + (max(len(g1) - 1, 1) * sd1 ** 2)) / max(len(g0) + len(g1) - 2, 1))
            d_val = (m1 - m0) / max(pooled, baselines[col].scale, 1e-6)
            shifts.append(
                FaultSignature(
                    channel=col,
                    label=col,
                    unit="",
                    baseline_mean=round(m0, 4),
                    fault_mean=round(m1, 4),
                    effect_size_z=round(float(d_val), 2),
                    direction="higher_in_fault" if d_val >= 0 else "lower_in_fault",
                )
            )
        shifts.sort(key=lambda x: abs(x.effect_size_z), reverse=True)

        per_metrics = []
        if art.get("metrics"):
            m = art["metrics"]
            per_metrics.append(
                {
                    "mode": grp_name,
                    "test_positives": m["confusion_matrix"]["tp"] + m["confusion_matrix"]["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )
        else:
            per_metrics.append(
                {
                    "mode": "Unsupervised Anomaly Subset",
                    "test_positives": int(fault_mask.sum()),
                    "precision": "N/A",
                    "recall": "N/A",
                    "f1": "N/A",
                }
            )

        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "summary": {
                "method": method,
                "positive_count": int(fault_mask.sum()),
                "baseline_count": int(norm_mask.sum()),
            },
            "per_fault_metrics": per_metrics,
            "fault_signatures": {grp_name: [asdict(x) for x in shifts[:10]]},
            "limitations": [
                "Statistical group shifts describe observational differences in the uploaded CSV, not proven root causes.",
            ],
        }

    def get_causal_graph(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, baselines = st["meta"], st["df"], st["baselines"]
        feat_cols = meta["feature_columns"]
        tcol = meta.get("time_column")
        is_ordered = bool(tcol or meta["quality_report"].get("is_monotonic_ordered"))

        if len(df) < 30 or len(feat_cols) < 2 or not is_ordered:
            reason = (
                "Temporal causal discovery requires at least 30 time-ordered observations and 2 non-constant numeric sensors."
                if not is_ordered
                else f"Insufficient rows/sensors (rows={len(df)}, numeric sensors={len(feat_cols)}; requires >= 30 rows and >= 2 sensors)."
            )
            return {
                "dataset_id": dataset_id,
                "data_origin_type": meta["data_origin_type"],
                "compatibility_status": "not_supported",
                "status": "not_supported",
                "method": "Skipped by Temporal Causal Compatibility Gate",
                "regime_description": "N/A",
                "sampling_interval_seconds": meta.get("sampling_interval_seconds"),
                "max_lag_steps": 0,
                "sample_count": int(len(df)),
                "evidence_level": "Not Applicable",
                "stationarity_transform": "none",
                "assumptions": [],
                "limitations": [reason],
                "nodes": [],
                "edges": [],
                "suspected_pathways": [],
            }

        # Select up to top 8 highest-spread sensors for tractable PCMCI+ runtime
        selected = feat_cols[:8]
        work_df = df[selected].apply(pd.to_numeric, errors="coerce")
        for col in selected:
            work_df[col] = work_df[col].fillna(baselines[col].baseline_median)

        arr = work_df.to_numpy(dtype=np.float64)
        # First-difference columns that fail ADF stationarity test
        diff_needed = False
        for j in range(arr.shape[1]):
            try:
                if adfuller(arr[:, j], autolag="AIC")[1] > 0.05:
                    diff_needed = True
                    break
            except Exception:
                pass
        if diff_needed and len(arr) >= 35:
            arr = np.diff(arr, axis=0)
            stat_tx = "first_difference"
        else:
            stat_tx = "level_standardized"

        arr = (arr - arr.mean(axis=0)) / np.maximum(arr.std(axis=0, ddof=0), 1e-6)
        dt = float(meta.get("sampling_interval_seconds") or 1.0)
        tau_max = 2 if len(arr) >= 40 else 1

        tg_df = pp.DataFrame(arr, var_names=selected)
        pcmci = PCMCI(dataframe=tg_df, cond_ind_test=ParCorr(), verbosity=0)
        with contextlib.redirect_stdout(io.StringIO()):
            res = pcmci.run_pcmciplus(tau_min=1, tau_max=tau_max, pc_alpha=0.05)

        graph = res["graph"]
        val_matrix = res["val_matrix"]
        p_matrix = res["p_matrix"]

        candidates: list[tuple[int, int, int, float, float]] = []
        for i in range(len(selected)):
            for j in range(len(selected)):
                if i == j:
                    continue
                for tau in range(1, tau_max + 1):
                    if graph[i, j, tau] == "-->":
                        candidates.append((i, j, tau, float(val_matrix[i, j, tau]), float(p_matrix[i, j, tau])))

        edges: list[dict[str, Any]] = []
        if candidates:
            p_vals = np.array([c[4] for c in candidates], dtype=np.float64)
            rejected, q_vals = fdrcorrection(p_vals, alpha=0.10, method="indep")
            for (i, j, tau, strength, p_val), is_sig, q_val in zip(candidates, rejected, q_vals):
                if not is_sig:
                    continue
                src, dst = selected[i], selected[j]
                g_p = None
                g_f = None
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        gr = grangercausalitytests(arr[:, [j, i]], maxlag=[tau], verbose=False)
                    g_f = round(float(gr[tau][0]["ssr_ftest"][0]), 3)
                    g_p = round(float(gr[tau][0]["ssr_ftest"][1]), 6)
                except Exception:
                    pass
                lag_sec = round(tau * dt, 2)
                lag_lbl = f"{lag_sec:g} s" if meta.get("sampling_interval_seconds") else f"lag {tau}"
                tier = "High" if (q_val < 0.01 and (g_p is not None and g_p < 0.05)) else ("Moderate" if q_val < 0.05 else "Tentative")
                edges.append(
                    {
                        "id": f"{src}__{dst}__lag{tau}",
                        "source": src,
                        "target": dst,
                        "lag_steps": tau,
                        "lag_seconds": lag_sec,
                        "lag_label": lag_lbl,
                        "effect_strength": round(strength, 4),
                        "p_value": round(p_val, 6),
                        "q_value": round(float(q_val), 6),
                        "granger_f_stat": g_f,
                        "granger_p_value": g_p,
                        "confidence_tier": tier,
                        "evidence_level": "Level 2 — Candidate Temporal Causal Relationship",
                        "explanation": (
                            f"Changes in {src} precede {dst} by {lag_lbl} in the uploaded CSV "
                            f"(ParCorr={strength:+.3f}, FDR q={float(q_val):.4g})."
                        ),
                    }
                )

        edges.sort(key=lambda e: abs(e["effect_strength"]), reverse=True)
        raw_num = df[selected].apply(pd.to_numeric, errors="coerce")
        nodes = [
            {
                "id": col,
                "label": col,
                "unit": "",
                "category": "Uploaded Sensor",
                "role": "process_sensor",
                "mean_value": round(float(raw_num[col].mean()), 3),
                "std_value": round(float(raw_num[col].std(ddof=1)) if raw_num[col].notna().sum() > 1 else 0.0, 3),
            }
            for col in selected
        ]

        scm = fit_observational_scm(
            df[selected].apply(pd.to_numeric, errors="coerce"),
            edges,
            dataset_id=dataset_id,
            context_label=f"Uploaded sequence ({len(df)} rows)",
        )
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "compatibility_status": "compatible",
            "status": "completed",
            "method": "Tigramite PCMCI+ (ParCorr) + Benjamini-Hochberg FDR + Granger Cross-Check",
            "regime_description": f"Uploaded sequence ({len(df)} rows, order='{tcol or 'row index'}')",
            "sampling_interval_seconds": meta.get("sampling_interval_seconds"),
            "max_lag_steps": tau_max,
            "sample_count": int(len(arr)),
            "evidence_level": "Level 2 — Candidate Temporal Causal Relationship",
            "stationarity_transform": stat_tx,
            "assumptions": [
                "Evaluates sequential order provided in the uploaded CSV without assuming hidden confounders are absent.",
            ],
            "limitations": [
                "Observational candidate temporal links only — requires controlled physical validation.",
            ],
            "nodes": nodes,
            "edges": edges,
            "suspected_pathways": [],
            "structural_equations": scm,
        }

    def get_decisions_gate(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta = st["meta"]
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "intervention_assessment": {
                "status": "unavailable_insufficient_evidence",
                "optimization_compatibility": "not_supported",
                "explanation": "Uploaded CSV does not include controlled before/after maintenance intervention logs or repair cost tables.",
                "missing_experimental_evidence": [
                    "Controlled maintenance work-order logs recording actions taken.",
                    "Before-and-after machine outcomes paired with untreated controls.",
                    "Verified downtime, parts, and labor cost tables.",
                ],
                "diagnostic_focus_areas": [
                    "Inspect top deviating channels in Machine Monitoring and correlation/SHAP drivers in Prediction & XAI.",
                ],
            },
            "intervention_timing": {
                "status": "not_supported",
                "timing_compatibility": "not_supported",
                "explanation": "Safe maintenance timing curves cannot be validated from an uploaded CSV alone.",
                "missing_temporal_evidence": ["Treated vs. untreated lead-time survival trajectories."],
            },
            "side_effect_analysis": {
                "status": "not_supported",
                "side_effect_compatibility": "not_supported",
                "explanation": "Downstream intervention side effects cannot be quantified without experimental trials.",
                "evaluated_dimensions": ["downstream_stability", "secondary_fault_risk"],
            },
            "safety_multi_objective_gate": {
                "status": "not_supported",
                "objectives": [
                    "Minimize failure probability",
                    "Minimize repair & downtime cost",
                    "Minimize production / energy penalty",
                ],
                "hard_safety_constraints": [
                    "Remain strictly inside empirically supported operating envelope.",
                    "Respect asset mechanical/thermal safety bounds.",
                ],
                "explanation": "Multi-objective Pareto optimization is withheld for uploaded CSVs lacking repair cost tables and controlled intervention outcome records.",
            },
        }

    def get_drift_report(self, dataset_id: str) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art = st["meta"], st["df"], st["art"]
        feat_cols = meta["feature_columns"]
        tcol = meta.get("target_column")
        is_temp = bool(meta.get("time_column") or (meta.get("quality_report") or {}).get("is_monotonic_ordered"))
        split_res = _split_custom_supervised(df, feat_cols, tcol, is_temp) if (art.get("has_supervised_target") and tcol) else None

        if split_res is not None:
            X_ref, X_cur, _, _, split_label = split_res
            pipe = art["pipeline"]
            ref_probs = pipe.predict_proba(X_ref)[:, 1]
            cur_probs = pipe.predict_proba(X_cur)[:, 1]
            ref_lbl = f"Training Split ({len(X_ref)} rows)"
            cur_lbl = f"Holdout Window ({len(X_cur)} rows, {split_label})"
        else:
            mid = max(5, len(df) // 2)
            X_ref = df.iloc[:mid][feat_cols].reset_index(drop=True)
            X_cur = df.iloc[mid:][feat_cols].reset_index(drop=True)
            if len(X_cur) < 5:
                X_cur = X_ref
            all_probs = np.array([_predict_custom_row_prob(art, df.iloc[[i]][feat_cols]) for i in range(len(df))])
            ref_probs = all_probs[:mid]
            cur_probs = all_probs[mid:] if len(all_probs[mid:]) >= 5 else all_probs[:mid]
            ref_lbl = f"Early Segment (Rows 0-{mid - 1})"
            cur_lbl = f"Recent Segment (Rows {mid}-{len(df) - 1})"

        return compute_dynamic_drift(
            dataset_id=dataset_id,
            data_origin_type=meta["data_origin_type"],
            ref_df=X_ref,
            cur_df=X_cur,
            feature_cols=feat_cols,
            reference_label=ref_lbl,
            current_label=cur_lbl,
            ref_probs=ref_probs,
            cur_probs=cur_probs,
        )

    def run_fault_injection(
        self,
        dataset_id: str,
        *,
        fault_type: str = "spike_outliers",
        severity: float = 0.5,
        target_channel: str | None = None,
    ) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art, baselines = st["meta"], st["df"], st["art"], st["baselines"]
        feat_cols = meta["feature_columns"]
        tcol = meta.get("target_column")
        is_temp = bool(meta.get("time_column") or (meta.get("quality_report") or {}).get("is_monotonic_ordered"))
        split_res = _split_custom_supervised(df, feat_cols, tcol, is_temp) if (art.get("has_supervised_target") and tcol) else None

        if split_res is not None:
            _, X_eval, _, y_eval, _ = split_res
            pipe = art["pipeline"]
            predict_fn = lambda x_df: pipe.predict_proba(x_df)[:, 1]
        else:
            X_eval = df[feat_cols].apply(pd.to_numeric, errors="coerce")
            y_eval = None
            predict_fn = lambda x_df: np.array([_predict_custom_row_prob(art, x_df.iloc[[i]]) for i in range(len(x_df))])

        return run_interactive_fault_injection(
            dataset_id=dataset_id,
            task_name=art["task_name"],
            X_eval=X_eval,
            y_eval=y_eval,
            feature_cols=feat_cols,
            baselines=baselines,
            train_stds=art["train_std"],
            predict_fn=predict_fn,
            fault_type=fault_type,
            severity=severity,
            target_channel=target_channel,
        )

    def get_whatif_controls(self, dataset_id: str, record_pos: int | None = None) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art, baselines = st["meta"], st["df"], st["art"], st["baselines"]
        pos = meta["default_record_pos"] if record_pos is None else int(record_pos)
        if not 0 <= pos < len(df):
            raise IndexError(f"record_pos {pos} out of bounds [0, {len(df) - 1}].")

        # Expose up to 10 key numeric controls
        chosen_cols = [d["feature"] for d in art["global_top_features"] if d["feature"] in meta["feature_columns"]][:10]
        if not chosen_cols:
            chosen_cols = meta["feature_columns"][:10]

        controls = []
        row = df.iloc[pos]
        for col in chosen_cols:
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            v_min, v_max = float(np.min(vals)), float(np.max(vals))
            span = max(v_max - v_min, 1e-3)
            raw_cur = row[col]
            cur_val = float(raw_cur) if pd.notna(raw_cur) else baselines[col].baseline_median
            controls.append(
                {
                    "feature": col,
                    "label": col,
                    "unit": "",
                    "min_value": math.floor(v_min * 1e4) / 1e4,
                    "max_value": math.ceil(v_max * 1e4) / 1e4,
                    "q05_value": round(float(np.percentile(vals, 5)), 4),
                    "q95_value": round(float(np.percentile(vals, 95)), 4),
                    "median_value": round(float(np.median(vals)), 4),
                    "step": max(round(span / 100.0, 4), 1e-4),
                    "current_value": round(cur_val, 4),
                }
            )
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "task_name": art["task_name"],
            "model_name": "random_forest" if art["has_supervised_target"] else "isolation_forest",
            "is_promoted_model": False,
            "record_pos": pos,
            "controls": controls,
        }

    def run_whatif_simulation(self, dataset_id: str, record_pos: int, proposed_values: dict[str, float]) -> dict[str, Any]:
        st = self._load(dataset_id)
        meta, df, art = st["meta"], st["df"], st["art"]
        if not 0 <= record_pos < len(df):
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {len(df) - 1}].")

        feat_cols = art["feature_columns"]
        ctrl_info = {c["feature"]: c for c in self.get_whatif_controls(dataset_id, record_pos)["controls"]}
        base_row = df.iloc[[record_pos]][feat_cols].apply(pd.to_numeric, errors="coerce").copy()
        # Fill NaN cleanly using training mean for distance evaluation (pipeline imputer handles NaN too)
        adj_row = base_row.copy()
        applied: dict[str, dict[str, float]] = {}

        for feat, new_val in proposed_values.items():
            if feat not in ctrl_info:
                raise ValueError(f"Feature '{feat}' is not an adjustable control for '{dataset_id}'.")
            spec = ctrl_info[feat]
            val_f = float(new_val)
            if not math.isfinite(val_f):
                raise ValueError(f"Proposed value for '{feat}' must be finite.")
            if val_f < spec["min_value"] - 1e-9 or val_f > spec["max_value"] + 1e-9:
                raise ValueError(f"Proposed value {val_f} for '{feat}' outside [{spec['min_value']}, {spec['max_value']}].")
            old_val = float(base_row[feat].iloc[0]) if pd.notna(base_row[feat].iloc[0]) else spec["median_value"]
            adj_row[feat] = val_f
            applied[feat] = {"before": round(old_val, 4), "after": round(val_f, 4), "delta": round(val_f - old_val, 4)}

        base_prob = _predict_custom_row_prob(art, base_row)
        adj_prob = _predict_custom_row_prob(art, adj_row)

        tr_mean, tr_std, tr_z = art["train_mean"], art["train_std"], art["train_z"]
        adj_vec = np.array([float(adj_row[c].iloc[0]) if pd.notna(adj_row[c].iloc[0]) else float(tr_mean[i]) for i, c in enumerate(feat_cols)])
        adj_z = (adj_vec - tr_mean) / tr_std
        diff = np.abs(tr_z - adj_z)
        dists = np.sqrt(np.mean(np.square(diff), axis=1))
        nn_idx = int(np.argmin(dists))
        nn_rms = float(dists[nn_idx])
        max_pos = int(np.argmax(diff[nn_idx]))
        max_dz = float(diff[nn_idx][max_pos])
        max_col = feat_cols[max_pos]

        # Calibrated empirical LOO caution/unreliable cutoffs
        rng = np.random.default_rng(42)
        n = len(tr_z)
        if n > 1:
            idx_sub = rng.choice(n, size=min(250, n), replace=False)
            l_rms, l_mz = [], []
            for i in idx_sub:
                d_i = np.abs(tr_z - tr_z[i])
                r_i = np.sqrt(np.mean(np.square(d_i), axis=1))
                r_i[i] = np.inf
                nn = int(np.argmin(r_i))
                l_rms.append(float(r_i[nn]))
                l_mz.append(float(np.max(d_i[nn])))
            rms_caution = round(max(float(np.percentile(l_rms, 95)), 0.25), 4)
            rms_unrel = round(max(float(np.percentile(l_rms, 99)) * 1.25, rms_caution * 2.0, 0.55), 4)
            mz_caution = round(max(float(np.percentile(l_mz, 95)), 0.50), 4)
            mz_unrel = round(max(float(np.percentile(l_mz, 99)) * 1.10, mz_caution * 1.5, 1.25), 4)
        else:
            rms_caution, rms_unrel, mz_caution, mz_unrel = 0.25, 0.75, 0.50, 2.0

        # Empirical cross-sensor co-variation notes
        phys_notes: list[str] = []
        corr_df = art["train_corr"]
        changed = [f for f, v in applied.items() if abs(v["delta"]) > 1e-6]
        for feat in changed:
            fi = feat_cols.index(feat)
            dz_f = (float(adj_vec[fi]) - (float(base_row[feat].iloc[0]) if pd.notna(base_row[feat].iloc[0]) else float(tr_mean[fi]))) / float(tr_std[fi])
            if abs(dz_f) < 0.35:
                continue
            for partner in ctrl_info:
                if partner == feat:
                    continue
                r_val = float(corr_df.loc[feat, partner])
                if abs(r_val) >= 0.78 and partner not in changed and abs(r_val * dz_f) >= 0.50:
                    phys_notes.append(f"{feat} shifted while strongly correlated {partner} (train r={r_val:+.2f}) remained fixed.")
                if len(phys_notes) >= 4:
                    break

        if nn_rms > rms_unrel or max_dz > mz_unrel:
            reliability = "unreliable_out_of_distribution"
            extrap_warn = True
            note = f"UNRELIABLE (Out-of-Distribution): Nearest training RMS = {nn_rms:.3f} (cutoff {rms_unrel:.3f}), max gap = {max_dz:.2f}σ ({max_col})."
        elif nn_rms > rms_caution or max_dz > mz_caution or bool(phys_notes):
            reliability = "caution_partial_shift"
            extrap_warn = nn_rms > rms_caution or max_dz > mz_caution
            note = (
                "In-domain model sensitivity; correlated operating variables were held constant."
                if not extrap_warn
                else f"Near Distribution Boundary: Nearest training RMS = {nn_rms:.3f}, max gap = {max_dz:.2f}σ ({max_col})."
            )
        else:
            reliability = "in_domain"
            extrap_warn = False
            note = f"In-Domain Support: Nearest training RMS = {nn_rms:.3f}, max gap = {max_dz:.2f}σ ({max_col})."

        exp_mode = "baseline_unchanged" if not changed else ("independent_single_variable" if len(changed) == 1 else "coordinated_multi_variable")
        return {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "task_name": art["task_name"],
            "model_name": "random_forest" if art["has_supervised_target"] else "isolation_forest",
            "record_index": record_pos,
            "analysis_type": "Model-Based Sensitivity Prediction (Non-Causal)",
            "evidence_level": "Level 1 — Model-Based Sensitivity Prediction",
            "baseline_probability": round(base_prob, 4),
            "adjusted_probability": round(adj_prob, 4),
            "delta_probability": round(adj_prob - base_prob, 4),
            "nearest_training_distance": round(nn_rms, 4),
            "extrapolation_warning": extrap_warn,
            "ensemble_std": None,
            "adjustments": applied,
            "uncertainty_note": note,
            "limitations": ["Model-based sensitivity only — not causal intervention validation."],
            "max_feature_z_distance": round(max_dz, 4),
            "max_feature_z_name": max_col,
            "prediction_reliability": reliability,
            "empirical_rms_caution": rms_caution,
            "empirical_rms_unreliable": rms_unrel,
            "empirical_max_z_caution": mz_caution,
            "empirical_max_z_unreliable": mz_unrel,
            "physical_consistency_warnings": phys_notes,
            "is_promoted_model": False,
            "experiment_mode": exp_mode,
        }

    def get_benchmarking_and_robustness(self, dataset_id: str) -> dict[str, Any]:
        if dataset_id in self._bench_cache:
            return self._bench_cache[dataset_id]
        st = self._load(dataset_id)
        meta, df, art, baselines = st["meta"], st["df"], st["art"], st["baselines"]
        tcol = meta.get("target_column")
        feat_cols = meta["feature_columns"]
        is_temp = bool(meta.get("time_column") or (meta.get("quality_report") or {}).get("is_monotonic_ordered"))

        if not art.get("has_supervised_target") or not tcol:
            res = {
                "dataset_id": dataset_id,
                "data_origin_type": meta["data_origin_type"],
                "task_name": art["task_name"],
                "module12_benchmark": None,
                "module13_robustness": None,
                "promotion_decision": {
                    "decision": "NOT_APPLICABLE",
                    "rationale": "Stress & noise resilience metrics (PR-AUC, false-alarm rate) require a binary target column; unsupervised anomaly monitoring and deviations remain active.",
                },
            }
            self._bench_cache[dataset_id] = res
            return res

        split_res = _split_custom_supervised(df, feat_cols, tcol, is_temp)
        if split_res is None:
            res = {
                "dataset_id": dataset_id,
                "data_origin_type": meta["data_origin_type"],
                "task_name": art["task_name"],
                "module12_benchmark": None,
                "module13_robustness": None,
                "promotion_decision": {
                    "decision": "NOT_APPLICABLE",
                    "rationale": "Uploaded CSV holdout split lacks enough positive/negative classes for stress benchmarking.",
                },
            }
            self._bench_cache[dataset_id] = res
            return res

        X_train, X_test, y_train, y_test, _ = split_res
        base_pipe = art["pipeline"]
        tr_imp = base_pipe.named_steps["imputer"].transform(X_train)
        te_imp = base_pipe.named_steps["imputer"].transform(X_test)
        tr_std = art["train_std"]

        # Train paired noise-augmented candidate strictly on X_train
        rng_aug = np.random.default_rng(42)
        aug_parts_x = [tr_imp]
        aug_parts_y = [y_train]
        for sig in (0.15, 0.35):
            noise = rng_aug.normal(0.0, sig, size=tr_imp.shape) * tr_std
            aug_parts_x.append(tr_imp + noise)
            aug_parts_y.append(y_train)
        X_aug_df = pd.DataFrame(np.vstack(aug_parts_x), columns=feat_cols)
        y_aug = np.concatenate(aug_parts_y)
        enh_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        )
        enh_pipe.fit(X_aug_df, y_aug)

        def _eval_df(pipe_obj: Pipeline, x_df: pd.DataFrame, y_true: np.ndarray) -> dict[str, float]:
            p = pipe_obj.predict_proba(x_df)[:, 1]
            pred = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
            far = float(fp / max(fp + tn, 1))
            pr = float(average_precision_score(y_true, p)) if len(np.unique(y_true)) == 2 else 0.0
            roc = float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) == 2 else 0.0
            return {
                "pr_auc": round(pr, 4),
                "roc_auc": round(roc, 4),
                "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
                "false_alarm_rate": round(far, 4),
            }

        sigmas = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
        per_sigma = []
        clean_base_pr: float | None = None
        clean_enh_pr: float | None = None
        for idx, sig in enumerate(sigmas):
            if sig == 0.0:
                x_eval = X_test
            else:
                rng_te = np.random.default_rng(100 + idx)
                x_eval = pd.DataFrame(
                    te_imp + rng_te.normal(0.0, sig, size=te_imp.shape) * tr_std,
                    columns=feat_cols,
                )
            bm = _eval_df(base_pipe, x_eval, y_test)
            em = _eval_df(enh_pipe, x_eval, y_test)
            if clean_base_pr is None:
                clean_base_pr = max(bm["pr_auc"], 1e-6)
                clean_enh_pr = max(em["pr_auc"], 1e-6)
            per_sigma.append(
                {
                    "noise_sigma": sig,
                    "baseline_metrics": bm,
                    "enhanced_metrics": em,
                    "baseline_pr_auc_retention_pct": round(100.0 * bm["pr_auc"] / clean_base_pr, 2),
                    "enhanced_pr_auc_retention_pct": round(100.0 * em["pr_auc"] / clean_enh_pr, 2),
                    "pr_auc_improvement": round(em["pr_auc"] - bm["pr_auc"], 4),
                }
            )

        # Sensor dropout fragility across up to 8 channels
        base_clean = per_sigma[0]["baseline_metrics"]
        dropouts = []
        for col in feat_cols[:8]:
            x_drop = X_test.copy()
            x_drop[col] = baselines[col].baseline_median
            dm = _eval_df(base_pipe, x_drop, y_test)
            dropouts.append(
                {
                    "dropped_group": col,
                    "pr_auc_drop": round(max(0.0, base_clean["pr_auc"] - dm["pr_auc"]), 4),
                }
            )
        dropouts.sort(key=lambda d: d["pr_auc_drop"], reverse=True)

        # Holdout subgroup robustness
        mid = len(X_test) // 2
        subgroups = []
        for s_name, sl in (
            ("Full Holdout Split", slice(0, len(X_test))),
            ("Holdout First Half", slice(0, mid)),
            ("Holdout Second Half", slice(mid, len(X_test))),
        ):
            y_sub = y_test[sl]
            x_sub = X_test.iloc[sl]
            if len(x_sub) == 0:
                continue
            p_sub = base_pipe.predict_proba(x_sub)[:, 1]
            pred_sub = (p_sub >= 0.5).astype(int)
            has_both = len(np.unique(y_sub)) == 2
            subgroups.append(
                {
                    "subgroup_name": s_name,
                    "sample_count": int(len(x_sub)),
                    "positive_count": int((y_sub == 1).sum()),
                    "roc_auc": round(float(roc_auc_score(y_sub, p_sub)), 4) if has_both else None,
                    "pr_auc": round(float(average_precision_score(y_sub, p_sub)), 4) if has_both else None,
                    "f1": round(float(f1_score(y_sub, pred_sub, zero_division=0)), 4),
                }
            )

        # Non-Gaussian fault scenarios
        s025 = next(r for r in per_sigma if r["noise_sigma"] == 0.25)
        s050 = next(r for r in per_sigma if r["noise_sigma"] == 0.5)
        top_feat = dropouts[0]["dropped_group"] if dropouts else feat_cols[0]

        x_frozen = X_test.copy()
        x_frozen[top_feat] = baselines[top_feat].baseline_median
        rng_sp = np.random.default_rng(77)
        sp_mask = rng_sp.random(te_imp.shape) < 0.08
        x_spike = pd.DataFrame(
            te_imp + sp_mask * rng_sp.normal(0.0, 3.0, size=te_imp.shape) * tr_std,
            columns=feat_cols,
        )
        x_drift = pd.DataFrame(te_imp + 0.75 * tr_std, columns=feat_cols)

        fault_scenarios = []
        for sc_name, sc_desc, x_sc in (
            ("Frozen Primary Sensor", f"Holdout '{top_feat}' fixed at healthy baseline median.", x_frozen),
            ("Impulsive Telemetry Spikes", "8% sensor cells perturbed by 3*std outlier spikes.", x_spike),
            ("Calibration Drift (+0.75 sigma)", "Uniform +0.75*std calibration offset across channels.", x_drift),
        ):
            bm_sc = _eval_df(base_pipe, x_sc, y_test)
            em_sc = _eval_df(enh_pipe, x_sc, y_test)
            fault_scenarios.append(
                {
                    "scenario_name": sc_name,
                    "description": sc_desc,
                    "status": "evaluated",
                    "baseline_pr_auc": bm_sc["pr_auc"],
                    "enhanced_pr_auc": em_sc["pr_auc"],
                    "pr_auc_delta": round(em_sc["pr_auc"] - bm_sc["pr_auc"], 4),
                }
            )

        prep_exp = [
            {
                "variant_name": "Clean RandomForest (Baseline)",
                "status": "evaluated",
                "clean_pr_auc": per_sigma[0]["baseline_metrics"]["pr_auc"],
                "noisy_025_pr_auc": s025["baseline_metrics"]["pr_auc"],
                "noisy_050_pr_auc": s050["baseline_metrics"]["pr_auc"],
            },
            {
                "variant_name": "Noise-Augmented RF (0.15 + 0.35 sigma)",
                "status": "evaluated",
                "clean_pr_auc": per_sigma[0]["enhanced_metrics"]["pr_auc"],
                "noisy_025_pr_auc": s025["enhanced_metrics"]["pr_auc"],
                "noisy_050_pr_auc": s050["enhanced_metrics"]["pr_auc"],
            },
        ]

        # Honest promotion check
        b0 = per_sigma[0]["baseline_metrics"]
        e0 = per_sigma[0]["enhanced_metrics"]
        delta_50 = s050["pr_auc_improvement"]
        if e0["pr_auc"] >= b0["pr_auc"] - 0.02 and e0["false_alarm_rate"] <= b0["false_alarm_rate"] + 0.03 and delta_50 > 0.015:
            promo = {
                "decision": "PROMOTE_ENHANCED_CANDIDATE",
                "rationale": f"Noise-augmented RandomForest preserves clean PR-AUC ({b0['pr_auc']:.4f} -> {e0['pr_auc']:.4f}) and improves sigma=0.50 PR-AUC by {delta_50:+.4f}.",
            }
        else:
            promo = {
                "decision": "KEEP_BASELINE",
                "rationale": f"Clean RandomForest retains clean PR-AUC {b0['pr_auc']:.4f} (sigma=0.50 delta={delta_50:+.4f}; noisy retention {s050['baseline_pr_auc_retention_pct']:.1f}%).",
            }

        res = {
            "dataset_id": dataset_id,
            "data_origin_type": meta["data_origin_type"],
            "task_name": art["task_name"],
            "module12_benchmark": {
                "subgroup_robustness": subgroups,
                "sensor_dropout_stress": dropouts,
            },
            "module13_robustness": {
                "baseline_summary": {
                    "model_name": "Random Forest (Clean)",
                    "clean_pr_auc": b0["pr_auc"],
                },
                "enhanced_summary": {
                    "model_name": "Random Forest (Noise-Augmented)",
                    "clean_pr_auc": e0["pr_auc"],
                },
                "per_sigma_comparison": per_sigma,
                "preprocessing_experiment": prep_exp,
                "sensor_fault_scenarios": fault_scenarios,
            },
            "promotion_decision": promo,
        }
        self._bench_cache[dataset_id] = res
        return res
