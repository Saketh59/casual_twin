"""Verification tests for Module 1: Dataset Research & Compatibility Matrix."""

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
    """Validate mandatory dataset verification and scientific compatibility rules."""

    def setUp(self) -> None:
        self.registry = DatasetRegistry()

    def test_expected_datasets_present(self) -> None:
        ids = self.registry.list_dataset_ids()
        self.assertEqual(ids, ["ai4i_2020", "tep_benchmark", "uci_hydraulic_447"])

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

    def test_scientific_guardrails_for_unsupported_features(self) -> None:
        # AI4I 2020 has no real timestamps, so temporal causal discovery must be Not supported.
        ai4i_temporal = self.registry.get_compatibility("ai4i_2020", "temporal_causal_discovery")
        self.assertEqual(ai4i_temporal.status, "Not supported")
        self.assertFalse(ai4i_temporal.is_available)

        # None of the datasets have real-world maintenance intervention outcome histories.
        for dataset_id in self.registry.list_dataset_ids():
            eff = self.registry.get_compatibility(
                dataset_id, "intervention_effectiveness_assessment"
            )
            self.assertEqual(eff.status, "Requires additional experimental evidence")
            opt = self.registry.get_compatibility(dataset_id, "intervention_optimization")
            self.assertEqual(opt.status, "Not supported")

    def test_tep_supports_temporal_causal_discovery(self) -> None:
        tep_causal = self.registry.get_compatibility("tep_benchmark", "temporal_causal_discovery")
        self.assertEqual(tep_causal.status, "Supported")
        self.assertTrue(tep_causal.is_available)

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
