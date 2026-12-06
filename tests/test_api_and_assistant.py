"""Verification tests for Section 10: Backend REST API & Grounded AI Assistant."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app


class TestApiAndAssistant(unittest.TestCase):
    """Verify REST endpoints, scientific gating, and grounded AI assistant responses."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=ROOT_DIR)
        cls.client = TestClient(cls.app)

    def test_health_and_datasets_endpoints(self) -> None:
        res_h = self.client.get("/api/health")
        self.assertEqual(res_h.status_code, 200)
        h = res_h.json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(
            sorted(h["loaded_datasets"]),
            ["ai4i_2020", "tep_benchmark", "uci_hydraulic_447"],
        )
        self.assertEqual(
            h["promotion_policy"]["uci_hydraulic_447/pump_severe"]["decision"],
            "PROMOTE_ENHANCED_CANDIDATE",
        )

        res_d = self.client.get("/api/datasets")
        self.assertEqual(res_d.status_code, 200)
        ds = {d["dataset_id"]: d for d in res_d.json()["datasets"]}
        self.assertEqual(ds["uci_hydraulic_447"]["data_origin_type"], "real_physical_sensor_telemetry")
        self.assertEqual(ds["ai4i_2020"]["data_origin_type"], "synthetic_benchmark")
        self.assertEqual(ds["tep_benchmark"]["data_origin_type"], "process_simulation_benchmark")

    def test_overview_monitoring_prediction_diagnosis_and_decisions(self) -> None:
        for did in ("uci_hydraulic_447", "ai4i_2020", "tep_benchmark"):
            ov = self.client.get(f"/api/overview/{did}")
            self.assertEqual(ov.status_code, 200)
            ov_data = ov.json()
            self.assertIn("machine_health", ov_data)
            self.assertIn("failure_risk", ov_data)
            self.assertEqual(ov_data["recommended_action"]["status"], "unavailable_insufficient_evidence")

            pred = self.client.get(f"/api/prediction/{did}")
            self.assertEqual(pred.status_code, 200)
            self.assertIn("global_xai", pred.json())

            diag = self.client.get(f"/api/diagnosis/{did}")
            self.assertEqual(diag.status_code, 200)
            self.assertIn("fault_signatures", diag.json())

            dec = self.client.get(f"/api/decisions/{did}")
            self.assertEqual(dec.status_code, 200)
            self.assertEqual(dec.json()["intervention_timing"]["status"], "not_supported")
            self.assertEqual(dec.json()["side_effect_analysis"]["status"], "not_supported")

    def test_causal_endpoint_and_whatif_validation(self) -> None:
        # AI4I causal must return not_supported with 0 edges
        c_ai4i = self.client.get("/api/causal/ai4i_2020").json()
        self.assertEqual(c_ai4i["status"], "not_supported")
        self.assertEqual(c_ai4i["edges"], [])

        # Hydraulic causal must return completed Level 2 edges
        c_hyd = self.client.get("/api/causal/uci_hydraulic_447?regime=cooler_degraded").json()
        self.assertEqual(c_hyd["status"], "completed")
        self.assertGreater(len(c_hyd["edges"]), 0)

        # What-If exact sample initialization (Tests 4, 9, 10)
        ctrls_s3 = self.client.get(
            "/api/whatif/uci_hydraulic_447/controls?task_name=cooler_severe&record_pos=3"
        ).json()
        self.assertEqual(ctrls_s3["record_pos"], 3)
        ce = next(c for c in ctrls_s3["controls"] if c["feature"] == "CE_mean")
        self.assertAlmostEqual(ce["current_value"], 20.4598, places=4)
        cp = next(c for c in ctrls_s3["controls"] if c["feature"] == "CP_mean")
        self.assertAlmostEqual(cp["current_value"], 1.0622, places=4)
        # Raw extrema (below naive 4-decimal round of CP_mean) must NOT trigger rounding ValueError
        exact_min_sim = self.client.post(
            "/api/whatif/uci_hydraulic_447/simulate",
            json={"record_pos": 3, "proposed_values": {"CP_mean": cp["min_value"]}, "task_name": "cooler_severe"},
        )
        self.assertEqual(exact_min_sim.status_code, 200)

        # Reset / zero-change preserves baseline probability identically
        reset_sim = self.client.post(
            "/api/whatif/uci_hydraulic_447/simulate",
            json={"record_pos": 3, "proposed_values": {}, "task_name": "cooler_severe"},
        ).json()
        self.assertAlmostEqual(reset_sim["baseline_probability"], reset_sim["adjusted_probability"], places=6)
        self.assertEqual(reset_sim["adjustments"], {})

        # Unreliable OOD response on Sample #3 CE=46, CP=2.4
        ok_sim = self.client.post(
            "/api/whatif/uci_hydraulic_447/simulate",
            json={"record_pos": 3, "proposed_values": {"CE_mean": 46.0, "CP_mean": 2.4}, "task_name": "cooler_severe"},
        )
        self.assertEqual(ok_sim.status_code, 200)
        ok_payload = ok_sim.json()
        self.assertIn("Level 1", ok_payload["evidence_level"])
        self.assertEqual(ok_payload["prediction_reliability"], "unreliable_out_of_distribution")
        self.assertTrue(ok_payload["extrapolation_warning"])

        # Promoted model consistency for pump_severe (Module 13 PROMOTE_ENHANCED_CANDIDATE -> random_forest)
        pump_ctrls = self.client.get(
            "/api/whatif/uci_hydraulic_447/controls?task_name=pump_severe&record_pos=211"
        ).json()
        self.assertTrue(pump_ctrls["is_promoted_model"])
        self.assertEqual(pump_ctrls["model_name"], "random_forest")
        pump_sim = self.client.post(
            "/api/whatif/uci_hydraulic_447/simulate",
            json={"record_pos": 211, "proposed_values": {"SE_mean": 55.0}, "task_name": "pump_severe"},
        ).json()
        self.assertTrue(pump_sim["is_promoted_model"])
        self.assertEqual(pump_sim["model_name"], "random_forest")
        self.assertIsNotNone(pump_sim["ensemble_std"])

        # Frontend whatif.js serves cleanly with explanatory interpretation notes, reliability gating, step="any", and reset cleanup
        js_text = self.client.get("/static/js/views/whatif.js").text
        self.assertIn("unreliable_out_of_distribution", js_text)
        self.assertIn('step="any"', js_text)
        self.assertIn("touchedFeatures", js_text)
        self.assertIn("whatif-reset-btn", js_text)
        self.assertIn("Controls reset to actual sample values", js_text)
        self.assertIn("Independent Single-Variable Sensitivity", js_text)
        self.assertIn("Coordinated Multi-Variable Scenario", js_text)
        self.assertIn("Empirical Interpretation Note (Unadjusted Correlated Sensors)", js_text)
        self.assertIn("info-note-banner", js_text)

        bad_sim = self.client.post(
            "/api/whatif/uci_hydraulic_447/simulate",
            json={"record_pos": 0, "proposed_values": {"CE_mean": 9999.0}, "task_name": "cooler_severe"},
        )
        self.assertEqual(bad_sim.status_code, 400)

    def test_benchmarking_and_grounded_assistant(self) -> None:
        bm = self.client.get("/api/benchmarking/uci_hydraulic_447?task_name=pump_severe")
        self.assertEqual(bm.status_code, 200)
        self.assertEqual(bm.json()["promotion_decision"]["decision"], "PROMOTE_ENHANCED_CANDIDATE")

        # Assistant models endpoint
        models_resp = self.client.get("/api/assistant/models")
        self.assertEqual(models_resp.status_code, 200)
        models_info = models_resp.json()

        # Offline deterministic fallback check on pressure-specific query
        a1 = self.client.post(
            "/api/assistant/ask",
            json={
                "dataset_id": "uci_hydraulic_447",
                "question": "what is the pressure which causes failure?",
                "use_ollama": False,
            },
        )
        self.assertEqual(a1.status_code, 200)
        d1 = a1.json()
        self.assertEqual(d1["intent"], "causal_variable")
        self.assertEqual(d1["backend_used"], "deterministic_fallback")
        self.assertGreater(len(d1["graph_links"]), 0)
        self.assertTrue(any(tok in d1["answer"] for tok in ("PS1", "PS2", "PS5", "PS6")))

        # Assistant on AI4I causal question -> must refuse causal claims honestly
        a2 = self.client.post(
            "/api/assistant/ask",
            json={
                "dataset_id": "ai4i_2020",
                "question": "What is causing the temperature increase?",
                "use_ollama": False,
            },
        )
        self.assertEqual(a2.status_code, 200)
        self.assertIn("NOT supported", a2.json()["answer"])

        # Assistant on corrective action -> must cite missing controlled/experimental evidence
        a3 = self.client.post(
            "/api/assistant/ask",
            json={
                "dataset_id": "uci_hydraulic_447",
                "question": "Which corrective action can be supported?",
                "use_ollama": False,
            },
        )
        self.assertEqual(a3.status_code, 200)
        self.assertIn("Missing experimental evidence", a3.json()["answer"])

        # Assistant on robustness -> must cite audited promotion decision
        a4 = self.client.post(
            "/api/assistant/ask",
            json={
                "dataset_id": "uci_hydraulic_447",
                "task_name": "pump_severe",
                "question": "How reliable is this model under sensor noise?",
                "use_ollama": False,
            },
        )
        self.assertEqual(a4.status_code, 200)
        self.assertIn("PROMOTE_ENHANCED_CANDIDATE", a4.json()["answer"])

        # Live local Ollama verification when Ollama daemon is running
        if models_info.get("available"):
            live_resp = self.client.post(
                "/api/assistant/ask",
                json={
                    "dataset_id": "uci_hydraulic_447",
                    "question": "what is the pressure which causes failure?",
                    "use_ollama": True,
                },
            )
            self.assertEqual(live_resp.status_code, 200)
            live_data = live_resp.json()
            self.assertTrue(live_data["backend_used"].startswith("ollama:"))
            self.assertGreater(len(live_data["answer"]), 40)

    def test_error_and_unloaded_empty_state_handling(self) -> None:
        self.assertEqual(self.client.get("/api/overview/nonexistent_ds").status_code, 404)

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_app = create_app(project_root=Path(tmpdir))
            empty_client = TestClient(empty_app)
            ds_list = empty_client.get("/api/datasets").json()["datasets"]
            self.assertTrue(all(not d["is_loaded"] for d in ds_list))
            self.assertEqual(empty_client.get("/api/overview/uci_hydraulic_447").status_code, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
