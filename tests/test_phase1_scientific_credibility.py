"""Phase 1 Regression Tests: Ollama JSON Fallback, Numeric/Sensor Grounding, Synthesis Headers & SHAP vs PCMCI+."""

from __future__ import annotations

import json
import re
import sys
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app
from causaltwin.api.audit_pdf import synthesize_structured_audit_brief
from causaltwin.assistant.grounding import verify_narrative_grounding


class TestPhase1ScientificCredibility(unittest.TestCase):
    """Verify Phase 1 Ollama reliability, numeric grounding checks, headers, and SHAP vs PCMCI+."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=ROOT_DIR)
        cls.client = TestClient(cls.app)

    def test_numeric_and_sensor_grounding_detects_deliberate_hallucinations(self) -> None:
        packet = {
            "dataset_id": "uci_hydraulic_447",
            "inspected_record": {
                "record_id": "cycle_0004",
                "anomaly_index": 2.45,
                "primary_readings": {
                    "CE_mean": {"value": 20.46, "z_score": -3.12, "unit": "%"},
                    "PS1_mean": {"value": 160.25, "z_score": 0.45, "unit": "bar"},
                },
            },
            "failure_prediction_and_shap": {
                "predicted_probability": 0.819,
            },
        }

        truthful = (
            "In uci_hydraulic_447 (cycle_0004), anomaly index is 2.45 with CE_mean at 20.46% "
            "(z=-3.12) and PS1_mean at 160.25 bar. Model predicted risk score is 81.9%."
        )
        ok_res = verify_narrative_grounding(truthful, packet)
        self.assertEqual(ok_res["status"], "verified")
        self.assertEqual(ok_res["ungrounded_count"], 0)
        self.assertEqual(ok_res["unverified_sensor_count"], 0)
        self.assertGreater(ok_res["packet_matched_count"], 0)
        self.assertGreater(ok_res["derived_matched_count"], 0)

        hallucinated = (
            "Sensor PS99 spiked to 999.9 bar causing an 97.3% failure surge "
            "while CE_mean dropped to 48.2."
        )
        bad_res = verify_narrative_grounding(hallucinated, packet)
        self.assertEqual(bad_res["status"], "flagged_ungrounded")
        self.assertGreaterEqual(bad_res["ungrounded_count"], 2)
        bad_tokens = {u["token"] for u in bad_res["ungrounded_numbers"]}
        self.assertIn("999.9", bad_tokens)
        self.assertIn("97.3%", bad_tokens)
        self.assertIn("PS99", bad_res["unverified_sensors"])

        # Real full audit packet deterministic synthesis must pass with zero false-positive flags
        det_brief = synthesize_structured_audit_brief(
            self.client.get("/api/audit/uci_hydraulic_447/export?format=json").json(),
            use_llm=False,
        )
        self.assertEqual(det_brief["grounding_check"]["status"], "verified")
        self.assertEqual(det_brief["grounding_check"]["unverified_sensors"], [])

    def test_audit_ollama_strict_json_timeout_fallback_and_headers(self) -> None:
        packet = self.client.get("/api/audit/uci_hydraulic_447/export?format=json").json()
        abn_chan = packet["machine_health"]["primary_readings"]["CE_mean"]
        risk_pct = round(packet["failure_prediction"]["local_risk"]["predicted_probability"] * 100.0, 1)

        grounded_payload = json.dumps({
            "executive_overview": (
                f"Audit for uci_hydraulic_447 shows anomaly index {packet['machine_health']['anomaly_index']} "
                f"and classifier score {risk_pct}%."
            ),
            "telemetry_findings": f"CE_mean observed at {abn_chan['value']} with z-score {abn_chan['z_score']}.",
            "predictive_findings": "SHAP attributions capture statistical correlation only, not causation.",
            "causal_findings": "PCMCI+ edges are observational temporal candidates requiring physical validation.",
            "stability_and_gates": "Intervention optimization remains not_supported until maintenance trials exist.",
        })

        seen_payloads: list[dict] = []

        def fake_post(url, json=None, timeout=None):
            seen_payloads.append(json or {})
            if len(seen_payloads) == 1:
                raise requests.exceptions.Timeout("simulated cold-load timeout")

            class _Resp:
                status_code = 200

                @staticmethod
                def json():
                    return {"message": {"content": grounded_payload}}

            return _Resp()

        with (
            patch(
                "causaltwin.api.audit_pdf.list_ollama_models",
                return_value={
                    "available": True,
                    "models": ["qwen2.5:7b", "llama3.2:latest"],
                    "default_model": "qwen2.5:7b",
                },
            ),
            patch("causaltwin.api.audit_pdf.requests.post", side_effect=fake_post),
        ):
            pdf_resp = self.client.get("/api/audit/uci_hydraulic_447/export?format=pdf&use_llm=true")
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertEqual(len(seen_payloads), 2)
            # Every call must enforce Ollama strict JSON format
            self.assertTrue(all(p.get("format") == "json" for p in seen_payloads))
            self.assertIn("Local Ollama LLM", pdf_resp.headers["X-Audit-Synthesis-Mode"])
            self.assertEqual(pdf_resp.headers["X-Audit-Grounding-Status"], "verified")
            self.assertGreater(int(pdf_resp.headers["X-Audit-Grounding-Verified-Count"]), 0)

    def test_audit_grounding_guard_blocks_fabricated_llm_metrics(self) -> None:
        packet = self.client.get("/api/audit/uci_hydraulic_447/export?format=json").json()
        fake_llm = json.dumps({
            "executive_overview": "Sensor PS99 rose to 999.9 bar indicating 98.6% imminent explosion.",
            "telemetry_findings": "PS99 failed completely.",
            "predictive_findings": "Model certainty 98.6%.",
            "causal_findings": "Proven causal failure.",
            "stability_and_gates": "Repair now.",
        })

        with (
            patch(
                "causaltwin.api.audit_pdf.list_ollama_models",
                return_value={
                    "available": True,
                    "models": ["qwen2.5:7b"],
                    "default_model": "qwen2.5:7b",
                },
            ),
            patch("causaltwin.api.audit_pdf.requests.post") as mock_post,
        ):
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {"message": {"content": fake_llm}}

            brief = synthesize_structured_audit_brief(packet, use_llm=True)
            self.assertTrue(brief["grounding_guard_triggered"])
            self.assertIn("999.9", brief["rejected_claims"])
            self.assertIn("PS99", brief["rejected_claims"])
            self.assertEqual(brief["grounding_check"]["ungrounded_count"], 0)

            res = self.client.get("/api/audit/uci_hydraulic_447/export?format=pdf&use_llm=true")
            self.assertEqual(res.status_code, 200)
            self.assertIn("Grounding Guard", res.headers["X-Audit-Synthesis-Mode"])
            streams = re.findall(b"stream\n(.*?)\nendstream", res.content, re.DOTALL)
            pdf_text = b"\n".join(zlib.decompress(s) for s in streams).decode("latin-1")
            # Fabricated number must NOT appear as an accepted narrative fact
            self.assertNotIn("999.9 bar", pdf_text)
            self.assertNotIn("imminent explosion", pdf_text)

    def test_assistant_grounding_guard_blocks_fabricated_chat_metrics(self) -> None:
        fake_chat = "Sensor XMEAS_99 surged to 888.4 bar with 96.4% failure confidence."
        with (
            patch(
                "causaltwin.assistant.engine.list_ollama_models",
                return_value={
                    "available": True,
                    "models": ["llama3.2:latest"],
                    "default_model": "llama3.2:latest",
                },
            ),
            patch("causaltwin.assistant.engine.requests.post") as mock_post,
        ):
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {"message": {"content": fake_chat}}

            res = self.client.post(
                "/api/assistant/ask",
                json={
                    "dataset_id": "uci_hydraulic_447",
                    "question": "Why is this machine at risk?",
                    "use_ollama": True,
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(payload["backend_used"], "deterministic_fallback")
            self.assertTrue(payload["grounding_check"]["grounding_guard_triggered"])
            self.assertIn("888.4", payload["grounding_check"]["rejected_claims"])
            self.assertEqual(payload["grounding_check"]["status"], "verified")
            self.assertNotIn("888.4", payload["answer"])

    def test_shap_vs_pcmci_panel_and_intervention_gate_preservation(self) -> None:
        # Temporal physical dataset separates upstream candidates vs downstream/correlates
        hyd = self.client.get("/api/analysis/uci_hydraulic_447/shap-vs-causal?task_name=cooler_severe&record_pos=3")
        self.assertEqual(hyd.status_code, 200, hyd.text)
        hyd_j = hyd.json()
        self.assertEqual(hyd_j["causal_status"], "completed")
        self.assertEqual(hyd_j["intervention_gate_status"], "not_supported")
        self.assertGreater(len(hyd_j["comparisons"]), 0)

        # Pump task aligns cleanly to pump_leakage PCMCI+ graph and detects upstream candidates
        pump = self.client.get("/api/analysis/uci_hydraulic_447/shap-vs-causal?task_name=pump_severe&record_pos=211")
        self.assertEqual(pump.status_code, 200, pump.text)
        pump_j = pump.json()
        self.assertEqual(pump_j["causal_status"], "completed")
        self.assertIn("pump", pump_j["causal_regime"].lower())
        self.assertGreater(pump_j["summary_counts"]["upstream_temporal_candidate"], 0)
        self.assertEqual(pump_j["intervention_gate_status"], "not_supported")

        # Temporal simulation benchmark
        tep = self.client.get("/api/analysis/tep_benchmark/shap-vs-causal")
        self.assertEqual(tep.status_code, 200, tep.text)
        self.assertEqual(tep.json()["causal_status"], "completed")
        self.assertEqual(tep.json()["intervention_gate_status"], "not_supported")

        # Non-temporal AI4I must refuse causal promotion for SHAP features
        ai4i = self.client.get("/api/analysis/ai4i_2020/shap-vs-causal")
        self.assertEqual(ai4i.status_code, 200, ai4i.text)
        ai4i_j = ai4i.json()
        self.assertEqual(ai4i_j["causal_status"], "not_supported")
        self.assertEqual(ai4i_j["intervention_gate_status"], "not_supported")
        self.assertTrue(all(r["classification"] == "causal_disabled" for r in ai4i_j["comparisons"]))

    def test_frontend_exposes_phase1_elements(self) -> None:
        html = self.client.get("/").text
        self.assertIn("audit-synthesis-badge", html)
        self.assertRegex(html, r"/static/js/app\.js\?v=\w+")

        comp_js = self.client.get("/static/js/components.js").text
        self.assertIn("X-Audit-Synthesis-Mode", comp_js)
        self.assertIn("X-Audit-Grounding-Status", comp_js)

        pred_js = self.client.get("/static/js/views/prediction.js").text
        self.assertIn("shap-vs-pcmci-panel", pred_js)
        self.assertIn("getShapVsCausal", pred_js)

        asst_js = self.client.get("/static/js/views/assistant.js").text
        self.assertIn("Grounding Verified", asst_js)
        self.assertIn("Grounding Guard Fallback", asst_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
