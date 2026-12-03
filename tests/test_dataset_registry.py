"""Verification tests for Module 1: Audited Dataset Registry & Compatibility Matrix."""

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

from causaltwin.datasets.registry import DatasetRegistry, DatasetValidationError


class TestDatasetRegistry(unittest.TestCase):
    """Validate audited verification fields, origin types, and compatibility rules."""

    def setUp(self) -> None:
        self.registry = DatasetRegistry()

    def test_expected_datasets_and_origin_types(self) -> None:
        ids = self.registry.list_dataset_ids()
        self.assertEqual(ids, ["ai4i_2020", "tep_benchmark", "uci_hydraulic_447"])
        self.assertEqual(self.registry.get_origin_type("ai4i_2020"), "synthetic_benchmark")
        self.assertEqual(self.registry.get_origin_type("tep_benchmark"), "process_simulation_benchmark")
        self.assertEqual(
            self.registry.get_origin_type("uci_hydraulic_447"),
            "real_physical_sensor_telemetry",
        )
        self.assertFalse(self.registry.is_real_physical_data("ai4i_2020"))
        self.assertFalse(self.registry.is_real_physical_data("tep_benchmark"))
        self.assertTrue(self.registry.is_real_physical_data("uci_hydraulic_447"))

    def test_all_15_verification_fields_populated(self) -> None:
        with self.registry.registry_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        required_fields = raw["required_verification_fields"]
        self.assertEqual(len(required_fields), 15)

        for dataset_id in self.registry.list_dataset_ids():
            verification = self.registry.get_dataset(dataset_id)["verification"]
            for field in required_fields:
                self.assertIn(field, verification)
                self.assertTrue(bool(verification[field]), f"Empty {field} in {dataset_id}")

    def test_scientific_guardrails_after_audit(self) -> None:
        # AI4I 2020: synthetic tabular benchmark -> no temporal or real causal graph discovery.
        self.assertEqual(
            self.registry.get_compatibility("ai4i_2020", "temporal_causal_discovery").status,
            "Not supported",
        )
        self.assertEqual(
            self.registry.get_compatibility("ai4i_2020", "candidate_causal_graph_construction").status,
            "Not supported",
        )

        # TEP: closed-loop simulation -> causal discovery is Partially supported, timing/side-effects Not supported.
        self.assertEqual(
            self.registry.get_compatibility("tep_benchmark", "temporal_causal_discovery").status,
            "Partially supported",
        )
        self.assertEqual(
            self.registry.get_compatibility("tep_benchmark", "intervention_timing").status,
            "Not supported",
        )

        # None of the datasets support intervention optimization, timing, or side-effect analysis.
        for dataset_id in self.registry.list_dataset_ids():
            self.assertEqual(
                self.registry.get_compatibility(
                    dataset_id, "intervention_effectiveness_assessment"
                ).status,
                "Requires additional experimental evidence",
            )
            for unsupported in (
                "intervention_optimization",
                "intervention_timing",
                "side_effect_analysis",
            ):
                self.assertEqual(
                    self.registry.get_compatibility(dataset_id, unsupported).status,
                    "Not supported",
                )

    def test_missing_verification_field_raises_validation_error(self) -> None:
        with self.registry.registry_path.open("r", encoding="utf-8") as handle:
            corrupted = json.load(handle)
        del corrupted["datasets"]["ai4i_2020"]["verification"]["license_and_usage_permissions"]

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_registry.json"
            bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                DatasetRegistry(registry_path=bad_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
