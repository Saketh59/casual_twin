"""Module 3: Exploratory Data Analysis & Industrial Machine Monitoring Engine.

Monitors authentic process/machine variables against documented healthy
baselines, classifies operating status into four transparent tiers
(Healthy, Attention Required, High Risk, Critical), and extracts genuine
measurement series without fabricating timestamps or sensor values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.datasets import DatasetBundle, load_hydraulic_cycle_1hz
from .sensor_catalog import SensorMeta, get_sensor_catalog


STATUS_LEVELS = ("Healthy", "Attention Required", "High Risk", "Critical")


@dataclass(frozen=True)
class SensorBaseline:
    """Calibrated normal-operating reference statistics for one sensor channel."""

    channel: str
    label: str
    unit: str
    category: str
    baseline_median: float
    baseline_mean: float
    baseline_std: float
    scale: float
    global_min: float
    global_max: float
    global_q05: float
    global_q95: float


@dataclass(frozen=True)
class SensorDeviation:
    """Measured deviation of one sensor channel from its healthy baseline."""

    channel: str
    label: str
    unit: str
    category: str
    actual_value: float
    baseline_median: float
    z_score: float
    severity: str


@dataclass(frozen=True)
class MonitoringAssessment:
    """Complete monitoring evaluation for one cycle, step, or snapshot."""

    dataset_id: str
    data_origin_type: str
    record_id: str
    status: str
    anomaly_index: float
    baseline_description: str
    abnormal_sensors: list[SensorDeviation]
    primary_readings: dict[str, dict[str, Any]]
    limitations: str


def _select_baseline_mask(bundle: DatasetBundle) -> tuple[pd.Series, str]:
    """Identify the authentic healthy/normal baseline rows for each dataset."""
    df = bundle.df
    if bundle.dataset_id == "uci_hydraulic_447":
        mask = (
            (df["cooler_condition"] == 100)
            & (df["valve_condition"] == 100)
            & (df["pump_leakage"] == 0)
            & (df["accumulator_bar"] == 130)
            & (df["stable_flag"] == 0)
        )
        desc = (
            "10 steady-state optimal cycles (cooler=100%, valve=100%, "
            "pump_leakage=0, accumulator=130 bar, stable_flag=0)"
        )
        return mask, desc

    if bundle.dataset_id == "tep_benchmark":
        mask = (df["split"] == "train") & (df["fault_id"] == 0)
        desc = "500 fault-free training simulation steps (d00.dat, fault_id=0)"
        return mask, desc

    if bundle.dataset_id == "ai4i_2020":
        mask = df["Machine failure"] == 0
        desc = "9,661 non-failure operating snapshots (Machine failure=0)"
        return mask, desc

    raise ValueError(f"Unsupported dataset_id for monitoring baseline: {bundle.dataset_id}")


def _classify_status(anomaly_index: float) -> str:
    """Map calibrated multivariate deviation index to Section 11 status labels."""
    if anomaly_index < 2.0:
        return "Healthy"
    if anomaly_index < 4.5:
        return "Attention Required"
    if anomaly_index < 8.0:
        return "High Risk"
    return "Critical"


def _classify_sensor_severity(abs_z: float) -> str:
    if abs_z < 2.0:
        return "Normal"
    if abs_z < 4.5:
        return "Attention Required"
    if abs_z < 8.0:
        return "High Risk"
    return "Critical"


class MonitoringEngine:
    """Dataset-aware monitoring and anomaly-scoring engine grounded in real data."""

    def __init__(self, bundle: DatasetBundle) -> None:
        self.bundle = bundle
        self.catalog = get_sensor_catalog(bundle.dataset_id)
        self.monitored_channels = self._select_monitored_channels()
        self.baseline_mask, self.baseline_description = _select_baseline_mask(bundle)
        self.baselines = self._fit_baselines()

    def _select_monitored_channels(self) -> list[str]:
        if self.bundle.dataset_id == "uci_hydraulic_447":
            # Primary 17 cycle-mean physical channels from catalog.
            return [c for c in self.catalog if c in self.bundle.df.columns]
        return [
            c
            for c in self.bundle.feature_columns
            if c in self.bundle.df.columns
            and pd.api.types.is_numeric_dtype(self.bundle.df[c])
        ]

    def _fit_baselines(self) -> dict[str, SensorBaseline]:
        df = self.bundle.df
        base_df = df.loc[self.baseline_mask]
        if base_df.empty:
            raise ValueError(f"Baseline selection for {self.bundle.dataset_id} yielded 0 rows.")

        baselines: dict[str, SensorBaseline] = {}
        for col in self.monitored_channels:
            meta: SensorMeta = self.catalog.get(
                col, SensorMeta(col, col, "", "Sensor")
            )
            base_vals = base_df[col].to_numpy(dtype=np.float64)
            all_vals = df[col].to_numpy(dtype=np.float64)

            base_med = float(np.median(base_vals))
            base_mean = float(np.mean(base_vals))
            base_std = float(np.std(base_vals, ddof=1)) if len(base_vals) > 1 else 0.0
            global_q75, global_q25 = np.percentile(all_vals, [75, 25])
            global_iqr = float(global_q75 - global_q25)

            # Scale floor prevents single-block micro-variance (e.g. 0.01 bar in 10 cycles)
            # from inflating z-scores while remaining anchored to real physical spread.
            scale = max(base_std, 0.15 * (global_iqr / 1.349), 1e-6)

            baselines[col] = SensorBaseline(
                channel=col,
                label=meta.label,
                unit=meta.unit,
                category=meta.category,
                baseline_median=base_med,
                baseline_mean=base_mean,
                baseline_std=base_std,
                scale=float(scale),
                global_min=float(np.min(all_vals)),
                global_max=float(np.max(all_vals)),
                global_q05=float(np.percentile(all_vals, 5)),
                global_q95=float(np.percentile(all_vals, 95)),
            )
        return baselines

    def compute_anomaly_scores(self, df_subset: pd.DataFrame | None = None) -> np.ndarray:
        """Compute multivariate RMS top-5 z-score anomaly index for rows."""
        target_df = self.bundle.df if df_subset is None else df_subset
        z_cols = []
        for col, base in self.baselines.items():
            vals = target_df[col].to_numpy(dtype=np.float64)
            z_cols.append(np.abs(vals - base.baseline_median) / base.scale)

        z_mat = np.column_stack(z_cols)
        top_k = min(5, z_mat.shape[1])
        sorted_z = np.sort(z_mat, axis=1)[:, -top_k:]
        return np.sqrt(np.mean(np.square(sorted_z), axis=1))

    def assess_row(self, row_pos: int) -> MonitoringAssessment:
        """Assess machine/process condition for a single positional row index."""
        row = self.bundle.df.iloc[row_pos]
        record_id = self._format_record_id(row)

        deviations: list[SensorDeviation] = []
        primary_readings: dict[str, dict[str, Any]] = {}

        for col, base in self.baselines.items():
            val = float(row[col])
            z = float((val - base.baseline_median) / base.scale)
            abs_z = abs(z)
            sev = _classify_sensor_severity(abs_z)

            if col in self.catalog and (
                self.bundle.dataset_id != "tep_benchmark"
                or col in {"XMEAS_7", "XMEAS_9", "XMEAS_11", "XMEAS_20", "XMEAS_21", "XMV_10"}
            ):
                primary_readings[col] = {
                    "label": base.label,
                    "unit": base.unit,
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
                    unit=base.unit,
                    category=base.category,
                    actual_value=round(val, 4),
                    baseline_median=round(base.baseline_median, 4),
                    z_score=round(z, 2),
                    severity=sev,
                )
            )

        deviations.sort(key=lambda d: abs(d.z_score), reverse=True)
        top_k = min(5, len(deviations))
        anomaly_index = float(
            np.sqrt(np.mean([d.z_score ** 2 for d in deviations[:top_k]]))
        )
        abnormal = [d for d in deviations if abs(d.z_score) >= 2.0]

        return MonitoringAssessment(
            dataset_id=self.bundle.dataset_id,
            data_origin_type=self.bundle.data_origin_type,
            record_id=record_id,
            status=_classify_status(anomaly_index),
            anomaly_index=round(anomaly_index, 3),
            baseline_description=self.baseline_description,
            abnormal_sensors=abnormal[:10],
            primary_readings=primary_readings,
            limitations=self._origin_limitation_note(),
        )

    def _format_record_id(self, row: pd.Series) -> str:
        if self.bundle.dataset_id == "uci_hydraulic_447":
            return f"cycle_{int(row['cycle_id'])}"
        if self.bundle.dataset_id == "tep_benchmark":
            return f"{row['split']}_fault_{int(row['fault_id'])}_step_{int(row['sample_idx'])}"
        return f"UDI_{int(row['UDI'])}"

    def _origin_limitation_note(self) -> str:
        if self.bundle.data_origin_type == "real_physical_sensor_telemetry":
            return (
                "Authentic physical test-rig telemetry (ZeMA UCI 447). Status reflects statistical "
                "distance from steady-state optimal cycles, not a remaining-useful-life guarantee."
            )
        if self.bundle.data_origin_type == "process_simulation_benchmark":
            return (
                "Process simulation benchmark (TEP). Values reflect simulated plant responses "
                "relative to fault-free d00.dat baseline, not real factory logs."
            )
        return (
            "Synthetic tabular benchmark (AI4I 2020). Status reflects statistical distance "
            "from non-failure benchmark rows, not real factory equipment."
        )

    def extract_trend_series(
        self,
        channels: list[str] | None = None,
        *,
        hydraulic_cycle_id: int | None = None,
        tep_split: str = "test",
        tep_fault_id: int = 1,
        ai4i_limit: int = 500,
    ) -> dict[str, Any]:
        """Extract genuine ordered sensor trends without inventing timestamps."""
        if self.bundle.dataset_id == "uci_hydraulic_447":
            if hydraulic_cycle_id is not None:
                raw_sensors = tuple(
                    c.replace("_mean", "") for c in (channels or ["TS1_mean", "VS1_mean", "PS1_mean", "CE_mean", "EPS1_mean", "FS1_mean"])
                )
                cyc_df = load_hydraulic_cycle_1hz(cycle_id=hydraulic_cycle_id, sensors=raw_sensors)
                return {
                    "dataset_id": "uci_hydraulic_447",
                    "data_origin_type": self.bundle.data_origin_type,
                    "x_axis_name": "second_in_cycle",
                    "x_axis_label": f"Time Within Cycle #{hydraulic_cycle_id} (s, 1 Hz)",
                    "is_continuous_wall_clock": False,
                    "x": cyc_df["second_in_cycle"].tolist(),
                    "series": {s: cyc_df[s].round(4).tolist() for s in raw_sensors},
                }

            selected = channels or ["TS1_mean", "VS1_mean", "PS1_mean", "CE_mean", "EPS1_mean"]
            scores = self.compute_anomaly_scores()
            return {
                "dataset_id": "uci_hydraulic_447",
                "data_origin_type": self.bundle.data_origin_type,
                "x_axis_name": "cycle_id",
                "x_axis_label": "Experimental Cycle Index (194 factorial blocks; NOT wall-clock time)",
                "is_continuous_wall_clock": False,
                "x": self.bundle.df["cycle_id"].tolist(),
                "series": {c: self.bundle.df[c].round(4).tolist() for c in selected},
                "anomaly_index": np.round(scores, 3).tolist(),
            }

        if self.bundle.dataset_id == "tep_benchmark":
            sub = self.bundle.df[
                (self.bundle.df["split"] == tep_split) & (self.bundle.df["fault_id"] == tep_fault_id)
            ]
            if sub.empty:
                raise ValueError(f"No TEP rows for split={tep_split}, fault_id={tep_fault_id}")
            selected = channels or ["XMEAS_9", "XMEAS_7", "XMEAS_11", "XMEAS_21", "XMEAS_20", "XMV_10"]
            scores = self.compute_anomaly_scores(sub)
            return {
                "dataset_id": "tep_benchmark",
                "data_origin_type": self.bundle.data_origin_type,
                "x_axis_name": "elapsed_minutes",
                "x_axis_label": f"Elapsed Simulation Time (min, fault_id={tep_fault_id}, {tep_split})",
                "is_continuous_wall_clock": False,
                "x": sub["elapsed_minutes"].tolist(),
                "fault_active": sub["fault_active"].tolist(),
                "series": {c: sub[c].round(4).tolist() for c in selected},
                "anomaly_index": np.round(scores, 3).tolist(),
            }

        # ai4i_2020
        sub = self.bundle.df.iloc[: max(1, min(ai4i_limit, len(self.bundle.df)))]
        selected = channels or ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        scores = self.compute_anomaly_scores(sub)
        return {
            "dataset_id": "ai4i_2020",
            "data_origin_type": self.bundle.data_origin_type,
            "x_axis_name": "UDI",
            "x_axis_label": "Snapshot Index (UDI — no timestamps)",
            "is_continuous_wall_clock": False,
            "x": sub["UDI"].tolist(),
            "machine_failure": sub["Machine failure"].tolist(),
            "series": {c: sub[c].round(4).tolist() for c in selected},
            "anomaly_index": np.round(scores, 3).tolist(),
        }


def summarize_dataset_monitoring(bundle: DatasetBundle) -> dict[str, Any]:
    """Produce a complete exploratory & monitoring audit report for a dataset."""
    engine = MonitoringEngine(bundle)
    scores = engine.compute_anomaly_scores()
    statuses = pd.Series([_classify_status(float(s)) for s in scores])
    status_counts = {lvl: int((statuses == lvl).sum()) for lvl in STATUS_LEVELS}

    baseline_scores = scores[engine.baseline_mask.to_numpy()]
    if bundle.dataset_id == "uci_hydraulic_447":
        severe_mask = (
            (bundle.df["cooler_condition"] == 3)
            | (bundle.df["valve_condition"] == 73)
            | (bundle.df["pump_leakage"] == 2)
            | (bundle.df["accumulator_bar"] == 90)
        ).to_numpy()
        fault_label = "Severe component condition (cooler=3 or valve=73 or leakage=2 or accum=90)"
    elif bundle.dataset_id == "tep_benchmark":
        severe_mask = (bundle.df["fault_active"] == 1).to_numpy()
        fault_label = "Active fault samples (fault_active=1)"
    else:
        severe_mask = (bundle.df["Machine failure"] == 1).to_numpy()
        fault_label = "Machine failure=1 snapshots"

    fault_scores = scores[severe_mask]

    return {
        "dataset_id": bundle.dataset_id,
        "data_origin_type": bundle.data_origin_type,
        "row_count": int(len(bundle.df)),
        "monitored_channel_count": len(engine.monitored_channels),
        "baseline_description": engine.baseline_description,
        "baseline_row_count": int(engine.baseline_mask.sum()),
        "status_distribution": status_counts,
        "separation_check": {
            "baseline_mean_anomaly_index": round(float(np.mean(baseline_scores)), 3),
            "baseline_p95_anomaly_index": round(float(np.percentile(baseline_scores, 95)), 3),
            "fault_subset_label": fault_label,
            "fault_row_count": int(severe_mask.sum()),
            "fault_mean_anomaly_index": round(float(np.mean(fault_scores)), 3),
            "fault_p95_anomaly_index": round(float(np.percentile(fault_scores, 95)), 3),
        },
        "sensor_baselines": {k: asdict(v) for k, v in engine.baselines.items()},
    }
