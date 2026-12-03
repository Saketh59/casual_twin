"""Verification tests for Module 3: Exploratory Analysis & Monitoring Engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import load_processed_bundle
from causaltwin.monitoring import MonitoringEngine, summarize_dataset_monitoring
from causaltwin.monitoring.engine import STATUS_LEVELS


class TestMonitoringEngine(unittest.TestCase):
    """Validate non-fabricated monitoring assessments, trends, and status separation."""

    def test_hydraulic_447_monitoring_and_1hz_within_cycle_trend(self) -> None:
        bundle = load_processed_bundle("uci_hydraulic_447")
        summary = summarize_dataset_monitoring(bundle)
        self.assertEqual(summary["data_origin_type"], "real_physical_sensor_telemetry")
        self.assertEqual(sum(summary["status_distribution"].values()), 2205)

        sep = summary["separation_check"]
        self.assertGreater(sep["fault_mean_anomaly_index"], sep["baseline_mean_anomaly_index"])

        engine = MonitoringEngine(bundle)
        # Check cycle 1 (cooler=3 near-total failure) is flagged above Healthy
        c1 = engine.assess_row(0)
        self.assertEqual(c1.record_id, "cycle_1")
        self.assertIn(c1.status, STATUS_LEVELS)
        self.assertNotEqual(c1.status, "Healthy")
        self.assertIn("TS1_mean", c1.primary_readings)

        # Within-cycle 1 Hz trend must return 60 genuine seconds (0..59)
        trend_1hz = engine.extract_trend_series(hydraulic_cycle_id=1)
        self.assertEqual(len(trend_1hz["x"]), 60)
        self.assertEqual(trend_1hz["x"][0], 0)
        self.assertEqual(trend_1hz["x"][-1], 59)
        self.assertFalse(trend_1hz["is_continuous_wall_clock"])

    def test_tep_monitoring_detects_active_faults_and_preserves_elapsed_minutes(self) -> None:
        bundle = load_processed_bundle("tep_benchmark")
        summary = summarize_dataset_monitoring(bundle)
        self.assertEqual(summary["data_origin_type"], "process_simulation_benchmark")
        sep = summary["separation_check"]
        self.assertGreater(sep["fault_mean_anomaly_index"], sep["baseline_mean_anomaly_index"])

        engine = MonitoringEngine(bundle)
        trend = engine.extract_trend_series(tep_split="test", tep_fault_id=1)
        self.assertEqual(len(trend["x"]), 960)
        self.assertEqual(trend["x"][0], 3.0)
        self.assertEqual(trend["x"][-1], 2880.0)
        # Fault 1 test activates after sample 160 -> mean anomaly after 160 > before 160
        pre_fault_mean = sum(trend["anomaly_index"][:160]) / 160
        post_fault_mean = sum(trend["anomaly_index"][160:]) / 800
        self.assertGreater(post_fault_mean, pre_fault_mean)

    def test_ai4i_monitoring_separates_failure_rows_and_preserves_origin(self) -> None:
        bundle = load_processed_bundle("ai4i_2020")
        summary = summarize_dataset_monitoring(bundle)
        self.assertEqual(summary["data_origin_type"], "synthetic_benchmark")
        sep = summary["separation_check"]
        self.assertGreater(sep["fault_mean_anomaly_index"], sep["baseline_mean_anomaly_index"])

        engine = MonitoringEngine(bundle)
        trend = engine.extract_trend_series(ai4i_limit=200)
        self.assertEqual(len(trend["x"]), 200)
        self.assertEqual(trend["x_axis_name"], "UDI")


if __name__ == "__main__":
    unittest.main(verbosity=2)
