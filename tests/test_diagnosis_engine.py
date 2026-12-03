"""Verification tests for Module 5: Fault Detection and Diagnosis Engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import load_processed_bundle
from causaltwin.diagnosis import (
    diagnose_ai4i_modes,
    diagnose_hydraulic_subsystems,
    diagnose_tep_faults,
)


class TestDiagnosisEngine(unittest.TestCase):
    """Verify multi-subsystem diagnosis, TEP PCA detection, and AI4I mode analysis."""

    def test_hydraulic_subsystem_diagnosis_and_physical_signatures(self) -> None:
        report = diagnose_hydraulic_subsystems(
            load_processed_bundle("uci_hydraulic_447"), persist=False
        )
        self.assertEqual(report.data_origin_type, "real_physical_sensor_telemetry")
        self.assertGreater(report.summary["mean_balanced_accuracy"], 0.85)
        self.assertEqual(report.summary["overlapping_blocks"], 0)

        cooler_top_channels = {s.channel for s in report.fault_signatures["cooler_condition"][:4]}
        self.assertTrue(
            any(
                ch.startswith(("CE_", "CP_", "TS1_", "TS4_", "PS5_", "PS6_"))
                for ch in cooler_top_channels
            )
        )

    def test_tep_pca_detector_and_diagnosis(self) -> None:
        report = diagnose_tep_faults(load_processed_bundle("tep_benchmark"), persist=False)
        self.assertEqual(report.data_origin_type, "process_simulation_benchmark")
        self.assertLess(report.summary["d00_te_false_alarm_rate_spe"], 0.15)
        self.assertEqual(len(report.per_fault_metrics), 21)

        # Major step/loss faults (Fault 1, 2, 6) should have high detection rates.
        by_id = {m["fault_id"]: m for m in report.per_fault_metrics}
        self.assertGreater(by_id[1]["pca_spe_detection_rate"], 0.90)
        self.assertGreater(by_id[6]["pca_spe_detection_rate"], 0.95)

    def test_ai4i_mode_diagnosis_documents_audit_caveats(self) -> None:
        report = diagnose_ai4i_modes(load_processed_bundle("ai4i_2020"))
        self.assertEqual(report.data_origin_type, "synthetic_benchmark")
        self.assertEqual(report.summary["untagged_machine_failures"], 9)
        self.assertEqual(report.summary["rnf_rows_with_machine_failure_zero"], 18)
        self.assertEqual(len(report.per_fault_metrics), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
