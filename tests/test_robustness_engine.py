"""Verification tests for Module 13: Noise Resilience & Robustness Enhancement."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import assign_hydraulic_condition_blocks, load_processed_bundle
from causaltwin.prediction import build_prediction_task
from causaltwin.robustness import (
    NoiseAugmentationConfig,
    augment_training_data,
    build_train_validation_split,
    compute_training_feature_stds,
    run_robustness_experiment,
)
from causaltwin.robustness.stress_scenarios import (
    compute_classification_metrics,
    evaluate_preprocessing_variants,
)


class TestRobustnessEngine(unittest.TestCase):
    """Verify noise augmentation invariants, leakage guards, and Module 13 outputs."""

    def test_augmentation_does_not_mutate_original_and_scales_by_train_std(self) -> None:
        X = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0], "b": [1.0, 2.0, 3.0, 4.0]})
        y = np.array([0, 1, 0, 1])
        X_snapshot = X.copy(deep=True)
        y_snapshot = y.copy()

        cfg = NoiseAugmentationConfig(
            strategy_name="test_multi",
            sigmas=(0.25, 0.50),
            copies_per_sigma=1,
            random_seed=42,
        )
        X_aug, y_aug, stds = augment_training_data(X, y, cfg, numeric_columns=["a", "b"])
        X_aug2, y_aug2, _ = augment_training_data(X, y, cfg, numeric_columns=["a", "b"])

        # Original inputs untouched
        pd.testing.assert_frame_equal(X, X_snapshot)
        np.testing.assert_array_equal(y, y_snapshot)

        # Deterministic reproducibility
        pd.testing.assert_frame_equal(X_aug, X_aug2)
        np.testing.assert_array_equal(y_aug, y_aug2)

        # Correct row expansion (1 clean + 2 noisy = 3x) and unchanged labels
        self.assertEqual(len(X_aug), 12)
        np.testing.assert_array_equal(y_aug[:4], y)
        np.testing.assert_array_equal(y_aug[4:8], y)
        np.testing.assert_array_equal(y_aug[8:12], y)

        expected_stds = compute_training_feature_stds(X, ["a", "b"])
        np.testing.assert_allclose(stds, expected_stds)

    def test_inner_validation_splits_preserve_leakage_safeguards(self) -> None:
        # Hydraulic: zero block overlap across train_inner, val_inner, and X_test
        hyd = load_processed_bundle("uci_hydraulic_447")
        hyd_split = build_prediction_task(hyd, task_name="valve_severe")
        hyd_inner = build_train_validation_split(hyd, hyd_split)
        self.assertEqual(
            len(hyd_inner.X_train_inner) + len(hyd_inner.X_val_inner),
            len(hyd_split.X_train),
        )
        blocks_all = assign_hydraulic_condition_blocks(hyd.df)
        self.assertEqual(
            len(
                set(blocks_all.iloc[hyd_split.train_indices])
                & set(blocks_all.iloc[hyd_split.test_indices])
            ),
            0,
        )

        # AI4I: strictly chronological UDI <= 5625 (train_inner) < 5626..7500 (val) < >7500 (test)
        ai4i = load_processed_bundle("ai4i_2020")
        ai4i_split = build_prediction_task(ai4i, task_name="machine_failure")
        ai4i_inner = build_train_validation_split(ai4i, ai4i_split)
        self.assertEqual(len(ai4i_inner.X_train_inner), 5625)
        self.assertEqual(len(ai4i_inner.X_val_inner), 1875)
        self.assertEqual(len(ai4i_split.X_test), 2500)

    def test_unsupported_temporal_filtering_on_ai4i_and_hydraulic(self) -> None:
        for did, task in (("ai4i_2020", "machine_failure"), ("uci_hydraulic_447", "cooler_severe")):
            bundle = load_processed_bundle(did)
            split = build_prediction_task(bundle, task_name=task)
            prep_rows = evaluate_preprocessing_variants(split, model_name="random_forest", seed=42)
            ema_rows = [r for r in prep_rows if "ema" in r.variant_name]
            self.assertEqual(len(ema_rows), 1)
            self.assertEqual(ema_rows[0].status, "not_supported")
            self.assertIsNone(ema_rows[0].clean_pr_auc)

    def test_classification_metrics_exactness(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        probs = np.array([0.1, 0.8, 0.4, 0.9])  # preds@0.5: [0, 1, 0, 1] -> tn=1, fp=1, fn=1, tp=1
        m = compute_classification_metrics(y_true, probs, threshold=0.5)
        self.assertEqual(m["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(m["false_alarm_rate"], 0.5)
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(m["precision"], 0.5)

    def test_end_to_end_reproducible_experiment_and_persistence(self) -> None:
        bundle = load_processed_bundle("ai4i_2020")
        fast_cfgs = [
            NoiseAugmentationConfig("clean_only", (), 0, 0.0, True, False, 42),
            NoiseAugmentationConfig("clean_plus_moderate", (0.15, 0.25), 1, 1.0, True, False, 42),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            r1 = run_robustness_experiment(
                bundle,
                task_name="machine_failure",
                seed=42,
                persist=True,
                models_root=Path(tmpdir),
                aug_configs=fast_cfgs,
            )
            r2 = run_robustness_experiment(
                bundle,
                task_name="machine_failure",
                seed=42,
                persist=False,
                aug_configs=fast_cfgs,
            )
            self.assertEqual(r1.per_sigma_comparison, r2.per_sigma_comparison)
            self.assertTrue((Path(tmpdir) / "ai4i_2020" / "machine_failure" / "robust_predictor.joblib").exists())
            self.assertEqual(len(r1.sensor_fault_scenarios), 5)
            self.assertIn("Module 12", r1.module12_retention_audit_note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
