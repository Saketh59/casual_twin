"""Verification tests for Module 2: Authentic Data Integrity & Audit Compliance."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import (
    DataIntegrityError,
    assign_hydraulic_condition_blocks,
    load_ai4i_2020,
    load_hydraulic_447,
    load_hydraulic_cycle_1hz,
    load_processed_bundle,
    load_tep_classic,
)
from causaltwin.datasets.acquisition import compute_sha256


class TestDataPipeline(unittest.TestCase):
    """Verify raw SHA-256 preservation, processed bundles, and audit fixes."""

    def test_raw_files_match_sha256_provenance_untouched(self) -> None:
        for dataset_id in ("ai4i_2020", "tep_benchmark", "uci_hydraulic_447"):
            raw_dir = ROOT_DIR / "data" / "raw" / dataset_id
            prov_path = raw_dir / "provenance.json"
            self.assertTrue(prov_path.exists(), f"Missing provenance for {dataset_id}")
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            self.assertEqual(prov["dataset_id"], dataset_id)
            self.assertGreater(prov["file_count"], 0)
            for item in prov["files"]:
                file_path = raw_dir / item["relative_path"]
                self.assertTrue(file_path.exists(), f"Missing raw file {file_path}")
                self.assertEqual(file_path.stat().st_size, item["size_bytes"])
                self.assertEqual(compute_sha256(file_path), item["sha256"])

    def test_ai4i_2020_loaded_with_synthetic_origin_tag(self) -> None:
        bundle = load_ai4i_2020()
        self.assertEqual(bundle.data_origin_type, "synthetic_benchmark")
        self.assertEqual(bundle.df.shape, (10000, 14))
        self.assertEqual(bundle.quality_report.total_missing_values, 0)
        self.assertTrue(bundle.quality_report.is_monotonic_ordered)
        self.assertIsNone(bundle.time_column)
        self.assertEqual(int(bundle.df["Machine failure"].sum()), 339)

    def test_tep_classic_loaded_with_simulation_origin_tag(self) -> None:
        bundle = load_tep_classic()
        self.assertEqual(bundle.data_origin_type, "process_simulation_benchmark")
        self.assertEqual(bundle.df.shape, (31700, 57))
        self.assertEqual(bundle.quality_report.total_missing_values, 0)
        self.assertTrue(bundle.quality_report.is_monotonic_ordered)
        self.assertEqual(bundle.sampling_interval_seconds, 180.0)
        fault1_test = bundle.df[(bundle.df["split"] == "test") & (bundle.df["fault_id"] == 1)]
        self.assertEqual(int(fault1_test[fault1_test["sample_idx"] <= 160]["fault_active"].sum()), 0)
        self.assertEqual(int(fault1_test[fault1_test["sample_idx"] > 160]["fault_active"].sum()), 800)

    def test_hydraulic_447_audit_fixes_no_fake_timeline_or_imbalanced_composite(self) -> None:
        bundle = load_hydraulic_447()
        self.assertEqual(bundle.data_origin_type, "real_physical_sensor_telemetry")
        # 1 (cycle_id) + 68 (17 sensors * 4 stats) + 5 (profile.txt targets) = 74 columns
        self.assertEqual(bundle.df.shape, (2205, 74))
        self.assertNotIn("elapsed_minutes", bundle.df.columns)
        self.assertNotIn("any_degradation", bundle.df.columns)
        self.assertNotIn("any_severe_fault", bundle.df.columns)
        self.assertIsNone(bundle.time_column)
        self.assertIsNone(bundle.sampling_interval_seconds)
        self.assertEqual(bundle.quality_report.total_missing_values, 0)
        self.assertTrue(bundle.quality_report.is_monotonic_ordered)

        blocks = assign_hydraulic_condition_blocks(bundle.df)
        self.assertEqual(int(blocks.max()), 194)

        cycle_1 = load_hydraulic_cycle_1hz(cycle_id=1)
        self.assertEqual(cycle_1.shape, (60, 7))
        self.assertEqual(int(cycle_1.isna().sum().sum()), 0)

    def test_processed_parquet_roundtrip(self) -> None:
        expected_origins = {
            "ai4i_2020": "synthetic_benchmark",
            "tep_benchmark": "process_simulation_benchmark",
            "uci_hydraulic_447": "real_physical_sensor_telemetry",
        }
        for dataset_id, origin in expected_origins.items():
            bundle = load_processed_bundle(dataset_id)
            self.assertEqual(bundle.data_origin_type, origin)
            self.assertGreater(len(bundle.df), 0)
            self.assertEqual(bundle.quality_report.total_missing_values, 0)

    def test_missing_provenance_raises_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_ai4i = Path(tmpdir) / "ai4i_2020"
            raw_ai4i.mkdir(parents=True)
            (raw_ai4i / "ai4i2020.csv").write_text("UDI\n1\n", encoding="utf-8")
            with self.assertRaises(DataIntegrityError):
                load_ai4i_2020(raw_root=Path(tmpdir))


if __name__ == "__main__":
    unittest.main(verbosity=2)
