"""Module 2c: Dataset Loaders and Audit-Compliant Schema Construction.

Loads untouched raw files from data/raw/<dataset_id>/, verifies schema,
missing values, and provenance, preserves authentic ordering without inventing
timelines or composite imbalanced targets, and tags each DatasetBundle with its
verified data_origin_type.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .preprocessing import (
    DataIntegrityError,
    DatasetBundle,
    inspect_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"

AI4I_EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]
AI4I_FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
AI4I_TARGET_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]

TEP_FEATURE_COLUMNS = [f"XMEAS_{i}" for i in range(1, 42)] + [
    f"XMV_{i}" for i in range(1, 12)
]
TEP_TARGET_COLUMNS = ["fault_id", "fault_active"]

HYDRAULIC_SENSORS: dict[str, int] = {
    "PS1": 100,
    "PS2": 100,
    "PS3": 100,
    "PS4": 100,
    "PS5": 100,
    "PS6": 100,
    "EPS1": 100,
    "FS1": 10,
    "FS2": 10,
    "TS1": 1,
    "TS2": 1,
    "TS3": 1,
    "TS4": 1,
    "VS1": 1,
    "CE": 1,
    "CP": 1,
    "SE": 1,
}
HYDRAULIC_PROFILE_COLUMNS = [
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_bar",
    "stable_flag",
]
HYDRAULIC_TARGET_COLUMNS = list(HYDRAULIC_PROFILE_COLUMNS)


def _read_provenance(raw_dir: Path) -> dict[str, Any]:
    prov_path = raw_dir / "provenance.json"
    if not prov_path.exists():
        raise DataIntegrityError(
            f"Missing provenance.json in {raw_dir}. Acquire data through Module 2a first."
        )
    return json.loads(prov_path.read_text(encoding="utf-8"))


def load_ai4i_2020(raw_root: Path | None = None) -> DatasetBundle:
    """Load AI4I 2020 Predictive Maintenance Dataset (synthetic benchmark)."""
    raw_dir = (Path(raw_root) if raw_root else DEFAULT_RAW_ROOT) / "ai4i_2020"
    csv_path = raw_dir / "ai4i2020.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"AI4I 2020 raw CSV not found at {csv_path}")

    provenance = _read_provenance(raw_dir)
    df = pd.read_csv(csv_path)

    if list(df.columns) != AI4I_EXPECTED_COLUMNS:
        raise DataIntegrityError(
            f"Unexpected AI4I columns: {list(df.columns)} != {AI4I_EXPECTED_COLUMNS}"
        )

    df = df.sort_values("UDI", kind="mergesort").reset_index(drop=True)
    report = inspect_dataframe(
        df=df,
        dataset_id="ai4i_2020",
        feature_columns=AI4I_FEATURE_COLUMNS,
        target_columns=AI4I_TARGET_COLUMNS,
        order_column="UDI",
        time_column=None,
        sampling_interval_seconds=None,
    )
    if report.total_missing_values > 0:
        raise DataIntegrityError(
            f"AI4I 2020 contains unexpected missing values: {report.missing_by_column}"
        )

    return DatasetBundle(
        dataset_id="ai4i_2020",
        data_origin_type="synthetic_benchmark",
        df=df,
        feature_columns=AI4I_FEATURE_COLUMNS,
        target_columns=AI4I_TARGET_COLUMNS,
        order_column="UDI",
        time_column=None,
        sampling_interval_seconds=None,
        provenance=provenance,
        quality_report=report,
    )


def _load_tep_matrix(file_path: Path) -> np.ndarray:
    """Load a classic TEP .dat file and orient rows as time steps x 52 variables."""
    arr = np.loadtxt(file_path, dtype=np.float64)
    if arr.ndim != 2:
        raise DataIntegrityError(f"Expected 2D matrix in {file_path}, got shape {arr.shape}")
    if arr.shape[1] == 52:
        return arr
    if arr.shape[0] == 52:
        return arr.T
    raise DataIntegrityError(
        f"Unexpected TEP matrix shape {arr.shape} in {file_path}; expected 52 variables."
    )


def load_tep_classic(
    raw_root: Path | None = None,
    splits: Iterable[str] = ("train", "test"),
    fault_ids: Iterable[int] | None = None,
) -> DatasetBundle:
    """Load classic Chiang/Russell/Braatz TEP trajectories (process simulation benchmark)."""
    raw_dir = (Path(raw_root) if raw_root else DEFAULT_RAW_ROOT) / "tep_benchmark"
    provenance = _read_provenance(raw_dir)

    fault_list = sorted(set(fault_ids) if fault_ids is not None else range(0, 22))
    split_list = list(splits)
    frames: list[pd.DataFrame] = []

    for split in split_list:
        if split not in {"train", "test"}:
            raise ValueError(f"Invalid TEP split '{split}'; expected 'train' or 'test'.")
        suffix = "" if split == "train" else "_te"
        for fid in fault_list:
            file_path = raw_dir / f"d{fid:02d}{suffix}.dat"
            if not file_path.exists():
                raise FileNotFoundError(f"Missing TEP file: {file_path}")
            mat = _load_tep_matrix(file_path)
            n_samples = mat.shape[0]
            sample_idx = np.arange(1, n_samples + 1, dtype=np.int32)

            if fid == 0:
                fault_active = np.zeros(n_samples, dtype=np.int8)
            elif split == "train":
                fault_active = np.ones(n_samples, dtype=np.int8)
            else:
                fault_active = (sample_idx > 160).astype(np.int8)

            frame = pd.DataFrame(mat, columns=TEP_FEATURE_COLUMNS)
            frame.insert(0, "fault_active", fault_active)
            frame.insert(0, "elapsed_minutes", sample_idx.astype(np.float64) * 3.0)
            frame.insert(0, "sample_idx", sample_idx)
            frame.insert(0, "fault_id", np.int16(fid))
            frame.insert(0, "split", split)
            frames.append(frame)

    df = pd.concat(frames, axis=0, ignore_index=True)
    report = inspect_dataframe(
        df=df,
        dataset_id="tep_benchmark",
        feature_columns=TEP_FEATURE_COLUMNS,
        target_columns=TEP_TARGET_COLUMNS,
        order_column="sample_idx",
        time_column="elapsed_minutes",
        sampling_interval_seconds=180.0,
        group_columns=["split", "fault_id"],
    )
    if report.total_missing_values > 0:
        raise DataIntegrityError(
            f"TEP contains unexpected missing values: {report.missing_by_column}"
        )

    return DatasetBundle(
        dataset_id="tep_benchmark",
        data_origin_type="process_simulation_benchmark",
        df=df,
        feature_columns=TEP_FEATURE_COLUMNS,
        target_columns=TEP_TARGET_COLUMNS,
        order_column="sample_idx",
        time_column="elapsed_minutes",
        sampling_interval_seconds=180.0,
        provenance=provenance,
        quality_report=report,
    )


def load_hydraulic_447(raw_root: Path | None = None) -> DatasetBundle:
    """Load Condition Monitoring of Hydraulic Systems (UCI ID 447, physical telemetry).

    Computes exact per-cycle summary statistics (mean, std, min, max) across all
    17 physical/virtual sensor channels (68 features) aligned with the 5 authentic
    target columns from profile.txt (74 columns total across 2,205 cycles).
    Does NOT invent a continuous cycle-to-cycle wall-clock timeline or a skewed
    composite 'any_degradation' label.
    """
    raw_dir = (Path(raw_root) if raw_root else DEFAULT_RAW_ROOT) / "uci_hydraulic_447"
    profile_path = raw_dir / "profile.txt"
    if not profile_path.exists():
        raise FileNotFoundError(f"Hydraulic profile.txt not found at {profile_path}")

    provenance = _read_provenance(raw_dir)
    profile_df = pd.read_csv(
        profile_path,
        sep=r"\s+",
        header=None,
        names=HYDRAULIC_PROFILE_COLUMNS,
    )
    n_cycles = len(profile_df)
    if n_cycles != 2205:
        raise DataIntegrityError(f"Expected 2205 hydraulic cycles in profile.txt, got {n_cycles}")
    if int(profile_df.isna().sum().sum()) > 0:
        raise DataIntegrityError("profile.txt contains unexpected missing values.")

    feature_data: dict[str, np.ndarray] = {}
    feature_columns: list[str] = []

    for sensor_name, rate_hz in HYDRAULIC_SENSORS.items():
        sensor_path = raw_dir / f"{sensor_name}.txt"
        if not sensor_path.exists():
            raise FileNotFoundError(f"Missing hydraulic sensor file: {sensor_path}")
        arr = np.loadtxt(sensor_path, dtype=np.float64)
        expected_cols = rate_hz * 60
        if arr.shape != (n_cycles, expected_cols):
            raise DataIntegrityError(
                f"{sensor_name}.txt shape {arr.shape} != expected {(n_cycles, expected_cols)}"
            )
        if np.isnan(arr).any():
            raise DataIntegrityError(f"{sensor_name}.txt contains NaN values.")

        for stat_name, values in (
            ("mean", arr.mean(axis=1)),
            ("std", arr.std(axis=1, ddof=1)),
            ("min", arr.min(axis=1)),
            ("max", arr.max(axis=1)),
        ):
            col_name = f"{sensor_name}_{stat_name}"
            feature_data[col_name] = values
            feature_columns.append(col_name)

    cycle_ids = np.arange(1, n_cycles + 1, dtype=np.int32)
    summary_df = pd.DataFrame({"cycle_id": cycle_ids, **feature_data})

    for col in HYDRAULIC_PROFILE_COLUMNS:
        summary_df[col] = profile_df[col].to_numpy()

    report = inspect_dataframe(
        df=summary_df,
        dataset_id="uci_hydraulic_447",
        feature_columns=feature_columns,
        target_columns=HYDRAULIC_TARGET_COLUMNS,
        order_column="cycle_id",
        time_column=None,
        sampling_interval_seconds=None,
    )

    return DatasetBundle(
        dataset_id="uci_hydraulic_447",
        data_origin_type="real_physical_sensor_telemetry",
        df=summary_df,
        feature_columns=feature_columns,
        target_columns=HYDRAULIC_TARGET_COLUMNS,
        order_column="cycle_id",
        time_column=None,
        sampling_interval_seconds=None,
        provenance=provenance,
        quality_report=report,
    )


def assign_hydraulic_condition_blocks(df: pd.DataFrame) -> pd.Series:
    """Identify contiguous experimental condition blocks (194 blocks in UCI 447).

    Useful in downstream modeling to group adjacent cycles sharing the exact
    same test-rig fault state and prevent block-repetition train/test leakage.
    """
    changed = df[HYDRAULIC_PROFILE_COLUMNS].ne(df[HYDRAULIC_PROFILE_COLUMNS].shift()).any(axis=1)
    return changed.cumsum()


def load_hydraulic_cycle_1hz(
    cycle_id: int,
    raw_root: Path | None = None,
    sensors: Iterable[str] = ("TS1", "VS1", "PS1", "CE", "EPS1", "FS1"),
) -> pd.DataFrame:
    """Extract genuine 1 Hz within-cycle 60-second trajectory for one cycle (1..2205).

    Higher-rate sensors (100 Hz / 10 Hz) are block-averaged per 1-second bin
    (60 bins) rather than interpolated, preserving exact physical seconds (0..59 s).
    """
    if not 1 <= cycle_id <= 2205:
        raise ValueError(f"cycle_id must be in [1, 2205], got {cycle_id}")

    raw_dir = (Path(raw_root) if raw_root else DEFAULT_RAW_ROOT) / "uci_hydraulic_447"
    row_idx = cycle_id - 1
    out: dict[str, np.ndarray] = {"second_in_cycle": np.arange(0, 60, dtype=np.int32)}

    for sensor in sensors:
        if sensor not in HYDRAULIC_SENSORS:
            raise ValueError(f"Unknown hydraulic sensor: {sensor}")
        sensor_path = raw_dir / f"{sensor}.txt"
        with sensor_path.open("r", encoding="utf-8") as handle:
            line = ""
            for idx, content in enumerate(handle):
                if idx == row_idx:
                    line = content
                    break
        if not line:
            raise DataIntegrityError(f"Cycle {cycle_id} missing from {sensor_path}")
        vals = np.fromstring(line, sep="\t", dtype=np.float64)
        rate_hz = HYDRAULIC_SENSORS[sensor]
        if rate_hz > 1:
            vals = vals.reshape(60, rate_hz).mean(axis=1)
        out[sensor] = vals

    return pd.DataFrame(out)
