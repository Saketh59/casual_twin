"""Leakage-free dataset splitters and task definitions for Module 4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from causaltwin.datasets import (
    DatasetBundle,
    DatasetRegistry,
    assign_hydraulic_condition_blocks,
)


@dataclass(frozen=True)
class LeakageFreeSplit:
    """Validated train/test split with explicit anti-leakage metadata."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    target_description: str
    compatibility_status: str
    split_strategy: str
    feature_columns: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    excluded_columns: list[str]
    metadata: dict[str, Any]


HYDRAULIC_TARGETS: dict[str, tuple[str, Any]] = {
    "cooler_severe": (
        "Cooler severe / near-total failure (cooler_condition == 3)",
        lambda df: (df["cooler_condition"] == 3).astype(int).to_numpy(),
    ),
    "valve_severe": (
        "Valve near-total failure (valve_condition == 73)",
        lambda df: (df["valve_condition"] == 73).astype(int).to_numpy(),
    ),
    "pump_severe": (
        "Internal pump severe leakage (pump_leakage == 2)",
        lambda df: (df["pump_leakage"] == 2).astype(int).to_numpy(),
    ),
    "accumulator_severe": (
        "Hydraulic accumulator near-total failure (accumulator_bar == 90)",
        lambda df: (df["accumulator_bar"] == 90).astype(int).to_numpy(),
    ),
}


def list_prediction_tasks(dataset_id: str) -> list[str]:
    """Return supported prediction task names for a registered dataset."""
    if dataset_id == "uci_hydraulic_447":
        return list(HYDRAULIC_TARGETS.keys())
    if dataset_id == "ai4i_2020":
        return ["machine_failure"]
    if dataset_id == "tep_benchmark":
        return ["fault_active"]
    raise KeyError(f"No prediction tasks defined for '{dataset_id}'.")


def build_prediction_task(
    bundle: DatasetBundle,
    task_name: str | None = None,
    registry: DatasetRegistry | None = None,
) -> LeakageFreeSplit:
    """Create a strictly leakage-free train/test split for a dataset & task."""
    reg = registry or DatasetRegistry()
    compat = reg.get_compatibility(bundle.dataset_id, "failure_prediction")
    if not compat.is_available:
        raise ValueError(
            f"Failure prediction is not supported for '{bundle.dataset_id}': {compat.reason}"
        )

    df = bundle.df

    if bundle.dataset_id == "uci_hydraulic_447":
        chosen = task_name or "cooler_severe"
        if chosen not in HYDRAULIC_TARGETS:
            raise ValueError(f"Unknown hydraulic task '{chosen}'.")
        desc, target_fn = HYDRAULIC_TARGETS[chosen]
        y = target_fn(df)
        blocks = assign_hydraulic_condition_blocks(df)
        feature_cols = list(bundle.feature_columns)
        X = df[feature_cols].copy()

        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
        train_idx, test_idx = next(sgkf.split(X, y, groups=blocks))

        train_blocks = set(blocks.iloc[train_idx].tolist())
        test_blocks = set(blocks.iloc[test_idx].tolist())
        assert len(train_blocks & test_blocks) == 0, "Block leakage detected!"

        return LeakageFreeSplit(
            dataset_id=bundle.dataset_id,
            data_origin_type=bundle.data_origin_type,
            task_name=chosen,
            target_description=desc,
            compatibility_status=compat.status,
            split_strategy="StratifiedGroupKFold (4-fold, fold 0 holdout) grouped by 194 experimental condition blocks",
            feature_columns=feature_cols,
            X_train=X.iloc[train_idx].reset_index(drop=True),
            X_test=X.iloc[test_idx].reset_index(drop=True),
            y_train=y[train_idx],
            y_test=y[test_idx],
            train_indices=train_idx,
            test_indices=test_idx,
            excluded_columns=["cycle_id", *bundle.target_columns],
            metadata={
                "total_condition_blocks": int(blocks.nunique()),
                "train_blocks": len(train_blocks),
                "test_blocks": len(test_blocks),
                "overlapping_blocks": 0,
            },
        )

    if bundle.dataset_id == "ai4i_2020":
        chosen = task_name or "machine_failure"
        if chosen != "machine_failure":
            raise ValueError(f"Unknown AI4I task '{chosen}'.")
        # Strictly exclude identifiers and all failure-mode target indicators.
        feature_cols = list(bundle.feature_columns)
        X = df[feature_cols].copy()
        y = df["Machine failure"].astype(int).to_numpy()

        train_mask = df["UDI"] <= 7500
        test_mask = df["UDI"] > 7500
        train_idx = np.flatnonzero(train_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())

        return LeakageFreeSplit(
            dataset_id=bundle.dataset_id,
            data_origin_type=bundle.data_origin_type,
            task_name=chosen,
            target_description="Synthetic binary Machine failure (excluding UDI, Product ID, and mode flags)",
            compatibility_status=compat.status,
            split_strategy="Forward UDI chronological holdout (train: UDI <= 7,500; test: UDI > 7,500)",
            feature_columns=feature_cols,
            X_train=X.iloc[train_idx].reset_index(drop=True),
            X_test=X.iloc[test_idx].reset_index(drop=True),
            y_train=y[train_idx],
            y_test=y[test_idx],
            train_indices=train_idx,
            test_indices=test_idx,
            excluded_columns=["UDI", "Product ID", *bundle.target_columns],
            metadata={
                "udi_train_max": int(df.iloc[train_idx]["UDI"].max()),
                "udi_test_min": int(df.iloc[test_idx]["UDI"].min()),
            },
        )

    if bundle.dataset_id == "tep_benchmark":
        chosen = task_name or "fault_active"
        if chosen != "fault_active":
            raise ValueError(f"Unknown TEP task '{chosen}'.")
        feature_cols = list(bundle.feature_columns)
        X = df[feature_cols].copy()
        y = df["fault_active"].astype(int).to_numpy()

        train_idx = np.flatnonzero((df["split"] == "train").to_numpy())
        test_idx = np.flatnonzero((df["split"] == "test").to_numpy())

        return LeakageFreeSplit(
            dataset_id=bundle.dataset_id,
            data_origin_type=bundle.data_origin_type,
            task_name=chosen,
            target_description="Simulated process disturbance indicator (fault_active=1; Partially supported — NOT hardware RUL)",
            compatibility_status=compat.status,
            split_strategy="Official benchmark split (train: d00..d21; test: d00_te..d21_te)",
            feature_columns=feature_cols,
            X_train=X.iloc[train_idx].reset_index(drop=True),
            X_test=X.iloc[test_idx].reset_index(drop=True),
            y_train=y[train_idx],
            y_test=y[test_idx],
            train_indices=train_idx,
            test_indices=test_idx,
            excluded_columns=["split", "fault_id", "sample_idx", "elapsed_minutes", "fault_active"],
            metadata={
                "train_splits": sorted(df.iloc[train_idx]["split"].unique().tolist()),
                "test_splits": sorted(df.iloc[test_idx]["split"].unique().tolist()),
            },
        )

    raise ValueError(f"No split logic defined for '{bundle.dataset_id}'.")
