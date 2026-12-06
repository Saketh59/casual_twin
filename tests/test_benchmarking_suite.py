"""Verification tests for Module 12: Stress Testing & Reproducible Benchmarking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.benchmarking import run_benchmark_experiment
from causaltwin.datasets import load_processed_bundle


class TestBenchmarkingSuite(unittest.TestCase):
    """Verify deterministic reproducibility, stress curves, and subgroup integrity."""

    def test_reproducibility_with_fixed_seed_and_subgroup_counts(self) -> None:
        bundle = load_processed_bundle("uci_hydraulic_447")
        r1 = run_benchmark_experiment(bundle, task_name="pump_severe", seed=42)
        r2 = run_benchmark_experiment(bundle, task_name="pump_severe", seed=42)

        self.assertEqual(r1.best_model_name, r2.best_model_name)
        self.assertEqual(r1.noise_stress_curve, r2.noise_stress_curve)
        self.assertEqual(r1.sensor_dropout_stress, r2.sensor_dropout_stress)

        # Total subgroup counts must sum strictly to test_rows (551)
        total_sub = sum(row.sample_count for row in r1.subgroup_robustness)
        self.assertEqual(total_sub, r1.experiment_config["test_rows"])

        # Sigma=0.0 baseline retention must equal 100.0%
        self.assertEqual(r1.noise_stress_curve[0].noise_sigma, 0.0)
        self.assertEqual(r1.noise_stress_curve[0].pr_auc_retention_pct, 100.0)

    def test_ai4i_noise_and_subgroup_evaluation(self) -> None:
        bundle = load_processed_bundle("ai4i_2020")
        report = run_benchmark_experiment(bundle, task_name="machine_failure", seed=42)
        self.assertEqual(report.data_origin_type, "synthetic_benchmark")
        self.assertEqual(len(report.model_comparison), 3)
        self.assertEqual(len(report.noise_stress_curve), 5)
        self.assertEqual(sum(s.sample_count for s in report.subgroup_robustness), 2500)
        self.assertGreater(len(report.sensor_dropout_stress), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
