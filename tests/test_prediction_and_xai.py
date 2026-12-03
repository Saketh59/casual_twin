"""Verification tests for Modules 4 & 7: Failure Prediction & Explainable AI."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import assign_hydraulic_condition_blocks, load_processed_bundle
from causaltwin.explainability import build_explainer_from_split
from causaltwin.prediction import load_trained_predictor, train_and_evaluate_task


class TestPredictionAndXAI(unittest.TestCase):
    """Verify leakage-free splits, real model performance, and SHAP XAI."""

    def test_hydraulic_cooler_block_grouped_prediction_and_shap(self) -> None:
        bundle = load_processed_bundle("uci_hydraulic_447")
        predictor, split = train_and_evaluate_task(bundle, task_name="cooler_severe", persist=False)

        # Verify zero overlapping experimental condition blocks between train and test.
        blocks = assign_hydraulic_condition_blocks(bundle.df)
        train_blocks = set(blocks.iloc[split.train_indices].tolist())
        test_blocks = set(blocks.iloc[split.test_indices].tolist())
        self.assertEqual(len(train_blocks & test_blocks), 0)
        self.assertEqual(split.metadata["overlapping_blocks"], 0)

        best_m = next(m for m in predictor.comparison.models if m.model_name == predictor.best_model_name)
        self.assertGreater(best_m.roc_auc, 0.90)
        self.assertGreater(best_m.pr_auc, 0.85)

        explainer = build_explainer_from_split(predictor, split)
        g = explainer.global_importance(split.X_test, max_samples=100, top_k=5)
        self.assertEqual(len(g.top_features), 5)
        self.assertIn("Level 1", g.evidence_level)

        local = explainer.explain_instance(split.X_test.iloc[[0]], top_k=4)
        self.assertGreaterEqual(local.predicted_probability, 0.0)
        self.assertLessEqual(local.predicted_probability, 1.0)
        self.assertEqual(len(local.top_drivers), 4)

    def test_ai4i_zero_target_leakage_and_chronological_udi_split(self) -> None:
        bundle = load_processed_bundle("ai4i_2020")
        predictor, split = train_and_evaluate_task(bundle, task_name="machine_failure", persist=False)

        # Ensure identifiers and failure-mode labels are strictly excluded from features.
        for forbidden in ("UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"):
            self.assertNotIn(forbidden, split.feature_columns)
            self.assertIn(forbidden, split.excluded_columns)

        self.assertLessEqual(split.metadata["udi_train_max"], 7500)
        self.assertGreater(split.metadata["udi_test_min"], 7500)

        best_m = next(m for m in predictor.comparison.models if m.model_name == predictor.best_model_name)
        self.assertGreater(best_m.roc_auc, 0.85)
        self.assertGreater(best_m.pr_auc, 0.45)

        explainer = build_explainer_from_split(predictor, split)
        local = explainer.explain_instance(split.X_test.iloc[[0]], top_k=3)
        self.assertEqual(local.data_origin_type, "synthetic_benchmark")

    def test_persisted_models_exist_and_predict_valid_probabilities(self) -> None:
        # Verify trained artifacts created by run_module4_7_pipeline load cleanly.
        for dataset_id, task_name in (
            ("uci_hydraulic_447", "cooler_severe"),
            ("uci_hydraulic_447", "valve_severe"),
            ("ai4i_2020", "machine_failure"),
            ("tep_benchmark", "fault_active"),
        ):
            predictor = load_trained_predictor(dataset_id, task_name)
            bundle = load_processed_bundle(dataset_id)
            sample = bundle.df[predictor.feature_columns].iloc[:5]
            probs = predictor.pipeline.predict_proba(sample)[:, 1]
            self.assertEqual(len(probs), 5)
            self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
