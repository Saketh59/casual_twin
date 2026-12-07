"""Tests for SCM Equations (#5), Sensor Trust (#13), Audit Export (#16), Drift (#17), Transfer (#18), Fault Injection (#19), and Multi-Objective Safety Gate (#20)."""

from __future__ import annotations

import io
import math
import re
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app


def _make_csv_for_advanced(n_rows: int = 90) -> str:
    rng = np.random.default_rng(123)
    rows = []
    temp_prev = 40.0
    for i in range(n_rows):
        deg = i >= 55
        flow = 14.0 - (4.0 if deg else 0.0) + float(rng.normal(0.0, 0.25))
        temp = 40.0 + (22.0 if deg else 0.0) + 0.12 * i + float(rng.normal(0.0, 0.6))
        vib = 0.4 + 0.04 * (temp_prev - 40.0) + float(rng.normal(0.0, 0.04))
        press = 160.0 - (20.0 if deg else 0.0) + float(rng.normal(0.0, 0.9))
        temp_prev = temp
        rows.append(
            {
                "timestamp_s": i * 2,
                "cooling_flow_lpm": round(flow, 4),
                "bearing_temp_c": round(temp, 4),
                "vibration_mm_s": round(vib, 4),
                "pressure_bar": round(press, 4),
                "fault_flag": 1 if deg else 0,
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


class TestAdvancedAndResearchFeatures(unittest.TestCase):
    """End-to-end checks for SCM equations, trust, drift, transfer, fault injection, and audit export."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.core_app = create_app(project_root=ROOT_DIR)
        cls.core_client = TestClient(cls.core_app)

    def test_core_dataset_scm_trust_drift_injection_transfer_and_audit(self) -> None:
        # 1. Sensor trust (#13)
        mon = self.core_client.get("/api/monitoring/uci_hydraulic_447/summary").json()
        self.assertIn("sensor_trust", mon)
        self.assertGreater(len(mon["sensor_trust"]), 0)
        first_trust = next(iter(mon["sensor_trust"].values()))
        self.assertIn(first_trust["trust_label"], ("Trusted", "Degraded", "Low Trust"))

        # 2. Structural causal equations (#5) on temporal dataset, refused on AI4I
        cg_hyd = self.core_client.get("/api/causal/uci_hydraulic_447").json()
        self.assertEqual(cg_hyd["status"], "completed")
        self.assertIn("structural_equations", cg_hyd)
        self.assertEqual(cg_hyd["structural_equations"]["status"], "completed")
        self.assertGreater(cg_hyd["structural_equations"]["equation_count"], 0)

        cg_ai4i = self.core_client.get("/api/causal/ai4i_2020").json()
        self.assertEqual(cg_ai4i["status"], "not_supported")

        # 3. Multi-machine causal transfer (#18)
        tr = self.core_client.get("/api/causal/transfer")
        self.assertEqual(tr.status_code, 200, tr.text)
        tr_j = tr.json()
        self.assertEqual(tr_j["status"], "completed")
        self.assertGreaterEqual(tr_j["compared_machine_count"], 2)

        # 4. Dynamic drift detection (#17)
        dr = self.core_client.get("/api/drift/uci_hydraulic_447")
        self.assertEqual(dr.status_code, 200, dr.text)
        dr_j = dr.json()
        self.assertIn(dr_j["overall_status"], ("Stable", "Moderate Shift", "Significant Drift"))
        self.assertGreater(len(dr_j["channel_drifts"]), 0)
        self.assertIsNotNone(dr_j["prediction_drift"])

        # 5. Automated interactive fault injection (#19)
        fi = self.core_client.post(
            "/api/fault-injection/uci_hydraulic_447/run",
            json={"fault_type": "spike_outliers", "severity": 0.75, "target_channel": "all"},
        )
        self.assertEqual(fi.status_code, 200, fi.text)
        fi_j = fi.json()
        self.assertTrue(fi_j["supervised"])
        self.assertIn("clean_metrics", fi_j)
        self.assertIn("injected_metrics", fi_j)

        # 6. Exportable audit records (#16) in JSON & Markdown + Safety multi-objective gate (#20)
        dec = self.core_client.get("/api/decisions/uci_hydraulic_447").json()
        self.assertIn("safety_multi_objective_gate", dec)
        self.assertEqual(dec["safety_multi_objective_gate"]["status"], "not_supported")

        aud_j = self.core_client.get("/api/audit/uci_hydraulic_447/export?format=json")
        self.assertEqual(aud_j.status_code, 200)
        self.assertEqual(aud_j.json()["dataset_id"], "uci_hydraulic_447")
        self.assertIn("drift_monitoring", aud_j.json())

        aud_md = self.core_client.get("/api/audit/uci_hydraulic_447/export?format=markdown")
        self.assertEqual(aud_md.status_code, 200)
        self.assertIn("# CausalTwin Audit Record", aud_md.text)

        aud_pdf = self.core_client.get("/api/audit/uci_hydraulic_447/export?format=pdf&use_llm=false")
        self.assertEqual(aud_pdf.status_code, 200)
        self.assertEqual(aud_pdf.headers["content-type"], "application/pdf")
        self.assertTrue(aud_pdf.content.startswith(b"%PDF-1.4"))
        self.assertTrue(aud_pdf.content.rstrip().endswith(b"%%EOF"))
        streams = re.findall(b"stream\n(.*?)\nendstream", aud_pdf.content, re.DOTALL)
        decompressed = b"\n".join(zlib.decompress(s) for s in streams).decode("latin-1")
        for expected in (
            "1. Executive Synthesis",
            "2. Machine Health",
            "3. Failure Prediction",
            "4. Temporal Causal Discovery",
            "5. Dynamic Drift Monitoring",
            "6. Scientific Decision Gates",
            "uci_hydraulic_447",
        ):
            self.assertIn(expected, decompressed)

        # Verify Ollama LLM structuring integration parses grounded JSON into PDF sections
        with (
            patch("causaltwin.api.audit_pdf.list_ollama_models", return_value={"available": True, "models": ["qwen2.5:7b"], "default_model": "qwen2.5:7b"}),
            patch("causaltwin.api.audit_pdf.requests.post") as mock_post,
        ):
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"executive_overview": "LLM structured summary for uci_hydraulic_447.", '
                        '"telemetry_findings": "CE anomaly flagged.", '
                        '"predictive_findings": "Random forest risk score reported.", '
                        '"causal_findings": "Within-cycle PCMCI+ edges listed.", '
                        '"stability_and_gates": "Intervention optimization remains gated."}'
                    )
                }
            }
            aud_llm_pdf = self.core_client.get("/api/audit/uci_hydraulic_447/export?format=pdf&use_llm=true")
            self.assertEqual(aud_llm_pdf.status_code, 200)
            llm_streams = re.findall(b"stream\n(.*?)\nendstream", aud_llm_pdf.content, re.DOTALL)
            llm_text = b"\n".join(zlib.decompress(s) for s in llm_streams).decode("latin-1")
            self.assertIn("Local Ollama LLM", llm_text)
            self.assertIn("LLM structured summary for uci_hydraulic_447.", llm_text)

    def test_custom_csv_advanced_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(project_root=Path(tmp))
            client = TestClient(app)

            up = client.post(
                "/api/datasets/upload",
                json={"filename": "adv_test.csv", "csv_text": _make_csv_for_advanced(90)},
            )
            self.assertEqual(up.status_code, 200, up.text)
            did = up.json()["dataset_id"]

            mon = client.get(f"/api/monitoring/{did}/summary").json()
            self.assertIn("sensor_trust", mon)

            cg = client.get(f"/api/causal/{did}").json()
            self.assertIn("structural_equations", cg)

            dr = client.get(f"/api/drift/{did}").json()
            self.assertIn(dr["overall_status"], ("Stable", "Moderate Shift", "Significant Drift"))

            for ftype in ("gaussian_noise", "frozen_sensor", "sensor_dropout", "bias_drift"):
                fi = client.post(
                    f"/api/fault-injection/{did}/run",
                    json={"fault_type": ftype, "severity": 0.6, "target_channel": "cooling_flow_lpm"},
                )
                self.assertEqual(fi.status_code, 200, fi.text)

            aud = client.get(f"/api/audit/{did}/export?format=markdown")
            self.assertEqual(aud.status_code, 200)
            self.assertIn(did, aud.text)

            aud_pdf = client.get(f"/api/audit/{did}/export?format=pdf&use_llm=false")
            self.assertEqual(aud_pdf.status_code, 200)
            self.assertTrue(aud_pdf.content.startswith(b"%PDF-1.4"))


if __name__ == "__main__":
    unittest.main()
