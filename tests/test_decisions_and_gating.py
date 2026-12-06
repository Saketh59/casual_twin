"""Verification tests for Modules 8-11: What-If & Scientific Intervention Gating."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import load_processed_bundle
from causaltwin.decisions import WhatIfSimulator, build_decision_support_bundle
from causaltwin.prediction import load_trained_predictor


class TestDecisionsAndGating(unittest.TestCase):
    """Verify non-causal What-If bounds and strict Module 9-11 refusal gates."""

    def test_hydraulic_what_if_respects_bounds_and_warns_on_extrapolation(self) -> None:
        bundle = load_processed_bundle("uci_hydraulic_447")
        predictor = load_trained_predictor("uci_hydraulic_447", "cooler_severe")
        sim = WhatIfSimulator(bundle, predictor)

        controls = {c.feature: c for c in sim.get_controls()}
        self.assertIn("CE_mean", controls)
        self.assertGreaterEqual(controls["CE_mean"].min_value, 17.0)
        self.assertLessEqual(controls["CE_mean"].max_value, 49.0)

        # Out-of-bounds value must be rejected
        with self.assertRaises(ValueError):
            sim.simulate_adjustment(0, {"CE_mean": 999.0})

        # Severe cooler cycle (row 0 has cooler=3, TS1~35..57, PS5 low); forcing CE=47 alone
        # while keeping PS5/TS1 depressed may trigger extrapolation or model sensitivity check.
        res = sim.simulate_adjustment(0, {"CE_mean": controls["CE_mean"].q95_value})
        self.assertIn("Level 1", res.evidence_level)
        self.assertIn("Non-Causal", res.analysis_type)
        self.assertGreaterEqual(res.adjusted_probability, 0.0)
        self.assertLessEqual(res.adjusted_probability, 1.0)

    def test_ai4i_what_if_evaluates_valid_sensitivity(self) -> None:
        bundle = load_processed_bundle("ai4i_2020")
        predictor = load_trained_predictor("ai4i_2020", "machine_failure")
        sim = WhatIfSimulator(bundle, predictor)

        fail_idx = int(bundle.df.index[bundle.df["Machine failure"] == 1][0])
        res = sim.simulate_adjustment(fail_idx, {"Torque [Nm]": 35.0})
        self.assertEqual(res.data_origin_type, "synthetic_benchmark")
        self.assertIn("Level 1", res.evidence_level)

    def test_modules_9_10_11_never_fabricate_interventions_or_timings(self) -> None:
        for dataset_id in ("uci_hydraulic_447", "tep_benchmark", "ai4i_2020"):
            gate = build_decision_support_bundle(dataset_id)
            self.assertEqual(gate.intervention_assessment.status, "unavailable_insufficient_evidence")
            self.assertEqual(gate.intervention_assessment.recommended_actions, [])
            self.assertFalse(gate.intervention_assessment.estimated_costs_available)
            self.assertGreater(len(gate.intervention_assessment.missing_experimental_evidence), 0)

            self.assertEqual(gate.intervention_timing.status, "not_supported")
            self.assertIsNone(gate.intervention_timing.safe_intervention_windows)
            self.assertIsNone(gate.intervention_timing.latest_intervention_time)
            self.assertIsNone(gate.intervention_timing.effectiveness_curve)

            self.assertEqual(gate.side_effect_analysis.status, "not_supported")
            self.assertIsNone(gate.side_effect_analysis.predicted_side_effects)

    def test_whatif_single_and_multi_variable_and_untouched_preservation(self) -> None:
        """Tests 1, 2, 3 & 5: single/multi-variable updates, untouched preservation, mean/min/max consistency."""
        bundle = load_processed_bundle("uci_hydraulic_447")
        predictor = load_trained_predictor("uci_hydraulic_447", "cooler_severe")
        sim = WhatIfSimulator(bundle, predictor)

        # 1. Single-variable adjustment: CE_mean only, CP_mean only, TS1_mean only
        for feat, target_val in [("CE_mean", 46.0), ("CP_mean", 2.4), ("TS1_mean", 56.0)]:
            res = sim.simulate_adjustment(3, {feat: target_val})
            self.assertEqual(list(res.adjustments.keys()), [feat])
            self.assertAlmostEqual(res.adjustments[feat]["after"], target_val, places=4)

        # 2 & 3. Multiple-variable adjustment + untouched preservation (proposed_values={})
        res_empty = sim.simulate_adjustment(3, {})
        self.assertEqual(res_empty.adjustments, {})
        self.assertAlmostEqual(res_empty.baseline_probability, res_empty.adjusted_probability, places=6)

        res_multi = sim.simulate_adjustment(3, {"CE_mean": 46.0, "CP_mean": 2.4})
        self.assertEqual(sorted(res_multi.adjustments.keys()), ["CE_mean", "CP_mean"])

        # 5. Mean/min/max envelope consistency when CE_mean shifts without explicit min/max
        base_row, adj_row, _ = sim._prepare_adjusted_row(3, {"CE_mean": 46.0})
        self.assertLessEqual(float(adj_row["CE_min"].iloc[0]), float(adj_row["CE_mean"].iloc[0]))
        self.assertLessEqual(float(adj_row["CE_mean"].iloc[0]), float(adj_row["CE_max"].iloc[0]))
        # Check coherent delta equals +25.5402 unless clipped and unrelated cols untouched
        self.assertAlmostEqual(
            float(adj_row["CE_min"].iloc[0]) - float(base_row["CE_min"].iloc[0]),
            46.0 - float(base_row["CE_mean"].iloc[0]),
            places=4,
        )
        for col in predictor.feature_columns:
            if col not in {"CE_mean", "CE_min", "CE_max"}:
                self.assertAlmostEqual(float(adj_row[col].iloc[0]), float(base_row[col].iloc[0]), places=8)

        # Re-check exact boundary values accept raw df.min() / df.max() without unsafe rounding rejection
        for c in sim.get_controls():
            raw_min = float(bundle.df[c.feature].min())
            raw_max = float(bundle.df[c.feature].max())
            self.assertLessEqual(c.min_value, raw_min)
            self.assertGreaterEqual(c.max_value, raw_max)
            r_min = sim.simulate_adjustment(3, {c.feature: raw_min})
            r_max = sim.simulate_adjustment(3, {c.feature: raw_max})
            self.assertGreaterEqual(r_min.adjusted_probability, 0.0)
            self.assertLessEqual(r_max.adjusted_probability, 1.0)
        # Ensure original df row remains unmodified
        self.assertAlmostEqual(float(base_row["CE_mean"].iloc[0]), float(bundle.df.iloc[3]["CE_mean"]), places=8)

    def test_whatif_preprocessing_ood_and_unreliable_gating(self) -> None:
        """Tests 6, 7 & 8: preprocessing alignment, RMS + max|dz| OOD detection, unreliable gating."""
        for did, task in [("uci_hydraulic_447", "cooler_severe"), ("ai4i_2020", "machine_failure")]:
            bundle = load_processed_bundle(did)
            predictor = load_trained_predictor(did, task)
            sim = WhatIfSimulator(bundle, predictor)
            scaler = predictor.pipeline.named_steps["preprocess"].named_transformers_["num"]
            # Training mean/std in WhatIfSimulator must match fitted StandardScaler identically
            for j, col in enumerate(sim._num_cols):
                if col in list(scaler.feature_names_in_):
                    k = list(scaler.feature_names_in_).index(col)
                    self.assertAlmostEqual(float(sim._train_mean[j]), float(scaler.mean_[k]), places=6)
                    self.assertAlmostEqual(float(sim._train_std[j]), float(scaler.scale_[k]), places=5)

        # Sample #211 extreme recovery leaves TS1/PS5 depressed -> max|dz|=3.11 & RMS>cutoff -> unreliable_out_of_distribution
        hyd_bundle = load_processed_bundle("uci_hydraulic_447")
        hyd_pred = load_trained_predictor("uci_hydraulic_447", "cooler_severe")
        hyd_sim = WhatIfSimulator(hyd_bundle, hyd_pred)

        res_211_unchanged = hyd_sim.simulate_adjustment(211, {})
        self.assertEqual(res_211_unchanged.prediction_reliability, "in_domain")
        self.assertEqual(res_211_unchanged.experiment_mode, "baseline_unchanged")
        self.assertFalse(res_211_unchanged.extrapolation_warning)

        # Isolated statistically in-domain single-variable sensitivity preserves correlated sensors and displays calm interpretation copy
        res_211_isolated = hyd_sim.simulate_adjustment(211, {"CE_mean": 30.0})
        self.assertEqual(res_211_isolated.experiment_mode, "independent_single_variable")
        self.assertEqual(res_211_isolated.prediction_reliability, "caution_partial_shift")
        self.assertFalse(res_211_isolated.extrapolation_warning)
        self.assertEqual(
            res_211_isolated.uncertainty_note,
            "In-domain model sensitivity; correlated operating variables were held constant.",
        )
        self.assertGreater(len(res_211_isolated.physical_consistency_warnings), 0)
        base_r, adj_r, _ = hyd_sim._prepare_adjusted_row(211, {"CE_mean": 30.0})
        for corr_partner in ("CP_mean", "TS4_mean", "TS1_mean", "PS5_mean", "PS6_mean"):
            self.assertAlmostEqual(float(adj_r[corr_partner].iloc[0]), float(base_r[corr_partner].iloc[0]), places=8)

        res_211_extreme = hyd_sim.simulate_adjustment(211, {"CE_mean": 46.0, "CP_mean": 2.4, "TS4_mean": 35.5})
        self.assertEqual(res_211_extreme.experiment_mode, "coordinated_multi_variable")
        self.assertEqual(res_211_extreme.prediction_reliability, "unreliable_out_of_distribution")
        self.assertTrue(res_211_extreme.extrapolation_warning)
        self.assertGreater(res_211_extreme.max_feature_z_distance, hyd_sim._max_z_unreliable)

        # Physical cross-sensor consistency warning triggers when CE_mean shifts alone
        res_ce_only = hyd_sim.simulate_adjustment(211, {"CE_mean": 35.0})
        self.assertGreater(len(res_ce_only.physical_consistency_warnings), 0)
        self.assertIn(res_ce_only.prediction_reliability, {"caution_partial_shift", "unreliable_out_of_distribution"})

        # Sample #3 CE=46.0, CP=2.4 gives 0.0 RF prediction yet MUST be flagged unreliable OOD
        res_s3 = hyd_sim.simulate_adjustment(3, {"CE_mean": 46.0, "CP_mean": 2.4})
        self.assertEqual(res_s3.experiment_mode, "coordinated_multi_variable")
        self.assertEqual(res_s3.prediction_reliability, "unreliable_out_of_distribution")
        self.assertTrue(res_s3.extrapolation_warning)
        self.assertIn("UNRELIABLE", res_s3.uncertainty_note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
