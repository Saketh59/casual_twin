"""Module 2b: Data Inspection, Non-Fabricating Preprocessing, and Persistence.

Audits missing values, duplicates, temporal/index ordering, and variable
distributions for authentic datasets. Strictly forbids fabricating or
interpolating synthetic sensor readings; saves verified Parquet outputs and
traceable metadata under data/processed/<dataset_id>/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"


class DataIntegrityError(ValueError):
    """Raised when loaded data violates schema, ordering, or non-empty checks."""


@dataclass
class DataQualityReport:
    """Verified audit metrics for a loaded industrial dataset."""

    dataset_id: str
    row_count: int
    column_count: int
    total_missing_values: int
    missing_by_column: dict[str, int]
    duplicate_row_count: int
    order_column: str
    is_monotonic_ordered: bool
    time_column: str | None
    sampling_interval_seconds: float | None
    numeric_summary: dict[str, dict[str, float]]
    target_summary: dict[str, dict[str, int]]
    audited_at_utc: str


@dataclass
class DatasetBundle:
    """Standardized container passed from Module 2 to all analytical modules."""

    dataset_id: str
    data_origin_type: str
    df: pd.DataFrame
    feature_columns: list[str]
    target_columns: list[str]
    order_column: str
    time_column: str | None
    sampling_interval_seconds: float | None
    provenance: dict[str, Any]
    quality_report: DataQualityReport


def _check_monotonic_order(
    df: pd.DataFrame,
    order_column: str,
    group_columns: list[str] | None = None,
) -> bool:
    """Verify monotonic non-decreasing ordering overall or within each run/split."""
    if order_column not in df.columns:
        return False
    if not group_columns:
        return bool(df[order_column].is_monotonic_increasing)
    for _, group in df.groupby(group_columns, sort=False):
        if not group[order_column].is_monotonic_increasing:
            return False
    return True


def inspect_dataframe(
    df: pd.DataFrame,
    dataset_id: str,
    feature_columns: list[str],
    target_columns: list[str],
    order_column: str,
    time_column: str | None = None,
    sampling_interval_seconds: float | None = None,
    group_columns: list[str] | None = None,
) -> DataQualityReport:
    """Compute an exact, non-fabricated quality audit for a loaded DataFrame."""
    if df.empty:
        raise DataIntegrityError(f"Dataset '{dataset_id}' loaded zero rows.")

    missing_series = df.isna().sum()
    missing_by_column = {str(col): int(cnt) for col, cnt in missing_series.items()}
    total_missing = int(missing_series.sum())
    duplicate_count = int(df.duplicated().sum())
    is_ordered = _check_monotonic_order(df, order_column, group_columns=group_columns)

    numeric_summary: dict[str, dict[str, float]] = {}
    for col in feature_columns:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            if not series.empty:
                numeric_summary[col] = {
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                    "median": float(series.median()),
                }

    target_summary: dict[str, dict[str, int]] = {}
    for col in target_columns:
        if col in df.columns:
            counts = df[col].value_counts(dropna=False).to_dict()
            target_summary[col] = {str(k): int(v) for k, v in counts.items()}

    return DataQualityReport(
        dataset_id=dataset_id,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        total_missing_values=total_missing,
        missing_by_column=missing_by_column,
        duplicate_row_count=duplicate_count,
        order_column=order_column,
        is_monotonic_ordered=is_ordered,
        time_column=time_column,
        sampling_interval_seconds=sampling_interval_seconds,
        numeric_summary=numeric_summary,
        target_summary=target_summary,
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def persist_processed_bundle(
    bundle: DatasetBundle,
    processed_root: Path | None = None,
) -> Path:
    """Save processed DataFrame (Parquet) and traceable quality/provenance metadata."""
    root = Path(processed_root) if processed_root else DEFAULT_PROCESSED_ROOT
    out_dir = root / bundle.dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "data.parquet"
    bundle.df.to_parquet(parquet_path, index=False)

    metadata = {
        "dataset_id": bundle.dataset_id,
        "data_origin_type": bundle.data_origin_type,
        "feature_columns": bundle.feature_columns,
        "target_columns": bundle.target_columns,
        "order_column": bundle.order_column,
        "time_column": bundle.time_column,
        "sampling_interval_seconds": bundle.sampling_interval_seconds,
        "provenance": bundle.provenance,
        "quality_report": asdict(bundle.quality_report),
    }
    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_dir


def load_processed_bundle(
    dataset_id: str,
    processed_root: Path | None = None,
) -> DatasetBundle:
    """Load a previously verified and processed DatasetBundle from disk."""
    root = Path(processed_root) if processed_root else DEFAULT_PROCESSED_ROOT
    dataset_dir = root / dataset_id
    parquet_path = dataset_dir / "data.parquet"
    metadata_path = dataset_dir / "metadata.json"

    if not parquet_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Processed bundle not found for '{dataset_id}' at {dataset_dir}. "
            "Run Module 2 data pipeline first."
        )

    df = pd.read_parquet(parquet_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    report = DataQualityReport(**meta["quality_report"])
    return DatasetBundle(
        dataset_id=meta["dataset_id"],
        data_origin_type=meta["data_origin_type"],
        df=df,
        feature_columns=meta["feature_columns"],
        target_columns=meta["target_columns"],
        order_column=meta["order_column"],
        time_column=meta["time_column"],
        sampling_interval_seconds=meta["sampling_interval_seconds"],
        provenance=meta["provenance"],
        quality_report=report,
    )
