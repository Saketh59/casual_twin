"""Phase 2 Regression Tests: Flagged Triage Queue, Synced What-If Presets, Observational SCM Shock & Residual Fit."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app


def _make_phase2_csv(n_rows: int = 85) -> str:
    rng = np.random.default_rng(77)
    rows = []
    flow_prev = 15.0
    for i in range(n_rows):
        deg = i >= 50
        flow = 15.0 - (4.5 if deg else 0.0) + float(rng.normal(0.0, 0.25))
        temp = 38.0 + 1.8 * (15.0 - flow_prev) + (8.0 if deg else 0.0) + float(rng.normal(0.0, 0.4))
        press = 162.0 - 1.5 * (temp - 38.0) + float(rng.normal(0.0, 0.7))
        flow_prev = flow
        rows.append(
            {
                "timestamp_s": i * 2,
                "coolant_flow_lpm": round(flow, 4),
                "housing_temp_c": round(temp, 4),
                "line_pressure_bar": round(press, 4),
                "fault_flag": 1 if deg else 0,
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


class TestPhase2OperationalIntelligence(unittest.TestCase):
    """Verify Priority Queue, Synced Numeric & Preset What-If Controls, and Level 2 SCM Shock + Residuals."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=ROOT_DIR)
        cls.client = TestClient(cls.app)

    def test_flagged_samples_queue_core_datasets(self) -> None:
        for did in ("uci_hydraulic_447", "ai4i_2020", "tep_benchmark"):
            res = self.client.get(f"/api/monitoring/{did}/queue?limit=10")
            self.assertEqual(res.status_code, 200, f"{did}: {res.text}")
            payload = res.json()
            items = payload["items"]
            self.assertGreaterEqual(len(items), 4)
            self.assertLessEqual(len(items), 10)
            self.assertIn("correlation only", payload["scientific_note"].lower())

            # Unique record positions with valid statuses & scores
            positions = [it["record_pos"] for it in items]
            self.assertEqual(len(positions), len(set(positions)))
            statuses = {it["status"] for it in items}
            self.assertTrue(statuses & {"Critical", "High Risk", "Attention Required"})
            for it in items:
                self.assertGreaterEqual(it["predicted_probability"], 0.0)
                self.assertLessEqual(it["predicted_probability"], 1.0)
                self.assertGreaterEqual(it["anomaly_index"], 0.0)

    def test_whatif_grounded_presets_and_ood_safety_gate(self) -> None:
        for did, task in [("uci_hydraulic_447", "cooler_severe"), ("ai4i_2020", "machine_failure")]:
            ctrls_res = self.client.get(f"/api/whatif/{did}/controls?task_name={task}")
            self.assertEqual(ctrls_res.status_code, 200, ctrls_res.text)
            data = ctrls_res.json()
            presets = data["presets"]
            for key in ("nominal_healthy", "boundary_stress", "ood_safety_gate"):
                self.assertIn(key, presets)
                self.assertGreater(len(presets[key]["proposed_values"]), 0)

            # Evaluate Nominal Healthy & Trigger OOD Safety Gate through frozen What-If engine
            nom_sim = self.client.post(
                f"/api/whatif/{did}/simulate",
                json={
                    "record_pos": data["record_pos"],
                    "proposed_values": presets["nominal_healthy"]["proposed_values"],
                    "task_name": task,
                },
            )
            self.assertEqual(nom_sim.status_code, 200, nom_sim.text)

            ood_sim = self.client.post(
                f"/api/whatif/{did}/simulate",
                json={
                    "record_pos": data["record_pos"],
                    "proposed_values": presets["ood_safety_gate"]["proposed_values"],
                    "task_name": task,
                },
            )
            self.assertEqual(ood_sim.status_code, 200, ood_sim.text)
            self.assertEqual(ood_sim.json()["prediction_reliability"], "unreliable_out_of_distribution")
            self.assertTrue(ood_sim.json()["extrapolation_warning"])

    def test_observational_scm_residual_fit_and_shock_propagation(self) -> None:
        cg = self.client.get("/api/causal/uci_hydraulic_447?regime=cooler_degraded").json()
        scm = cg["structural_equations"]
        self.assertEqual(scm["status"], "completed")
        self.assertIn("Level 2", scm["analysis_type"])
        self.assertIn("VAR", scm["analysis_type"])

        eq = scm["equations"][0]
        self.assertIn("explained_variance_pct", eq)
        self.assertIn("residual_variance_pct", eq)
        self.assertIn("normalized_residual_std", eq)
        self.assertGreater(len(eq["residual_points"]), 5)
        pt = eq["residual_points"][0]
        self.assertAlmostEqual(pt["actual"] - pt["predicted"], pt["residual"], places=2)

        # Valid Level 2 observational propagation
        shock = self.client.post(
            "/api/causal/uci_hydraulic_447/scm-shock",
            json={
                "shock_channel": "PS1",
                "shock_sigma": 1.75,
                "horizon_steps": 8,
                "regime": "cooler_degraded",
            },
        )
        self.assertEqual(shock.status_code, 200, shock.text)
        sh = shock.json()
        self.assertIn("Level 2", sh["analysis_type"])
        self.assertTrue(sh["requires_experimental_validation"])
        self.assertEqual(sh["steps"], list(range(9)))
        self.assertIn("PS1", sh["series"])
        self.assertAlmostEqual(sh["series"]["PS1"][0], 1.75, places=3)
        self.assertGreater(len(sh["node_impacts"]), 1)

        # TEP Fault 4 propagation check
        tep_shock = self.client.post(
            "/api/causal/tep_benchmark/scm-shock",
            json={"shock_channel": "XMEAS_9", "shock_sigma": -1.25, "horizon_steps": 6, "fault_id": 4},
        )
        self.assertEqual(tep_shock.status_code, 200, tep_shock.text)
        self.assertIn("Level 2", tep_shock.json()["analysis_type"])

        # Strict refusal checks: AI4I unsupported causal + out-of-range sigma + invalid channel
        self.assertEqual(
            self.client.post(
                "/api/causal/ai4i_2020/scm-shock",
                json={"shock_channel": "Torque [Nm]", "shock_sigma": 1.0, "horizon_steps": 6},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/causal/uci_hydraulic_447/scm-shock",
                json={"shock_channel": "NONEXISTENT_CHANNEL", "shock_sigma": 1.0, "horizon_steps": 6},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/causal/uci_hydraulic_447/scm-shock",
                json={"shock_channel": "PS1", "shock_sigma": 10.0, "horizon_steps": 6},
            ).status_code,
            422,
        )

    def test_custom_csv_queue_and_whatif_presets_end_to_end(self) -> None:
        up = self.client.post(
            "/api/datasets/upload",
            json={
                "filename": "phase2_pump.csv",
                "csv_text": _make_phase2_csv(),
                "dataset_name": "Phase 2 Test Pump",
            },
        )
        self.assertEqual(up.status_code, 200, up.text)
        did = up.json()["dataset"]["dataset_id"]
        try:
            q = self.client.get(f"/api/monitoring/{did}/queue")
            self.assertEqual(q.status_code, 200, q.text)
            self.assertGreater(len(q.json()["items"]), 0)

            ctrls = self.client.get(f"/api/whatif/{did}/controls")
            self.assertEqual(ctrls.status_code, 200, ctrls.text)
            self.assertIn("nominal_healthy", ctrls.json()["presets"])
            self.assertIn("ood_safety_gate", ctrls.json()["presets"])
        finally:
            self.client.delete(f"/api/datasets/{did}")

    def test_frontend_exposes_phase2_controls_and_preserves_phase1_guards(self) -> None:
        ov_js = self.client.get("/static/js/views/overview.js").text
        self.assertIn("flagged-queue-panel", ov_js)
        self.assertIn("data-jump-pos", ov_js)
        self.assertIn("data-jump-whatif", ov_js)

        wi_js = self.client.get("/static/js/views/whatif.js").text
        for token in (
            "whatif-num-input",
            "data-num-feature",
            "whatif-preset-btn",
            "nominal_healthy",
            "boundary_stress",
            "ood_safety_gate",
            'step="any"',
            "touchedFeatures",
            "whatif-reset-btn",
            "Controls reset to actual sample values",
            "unreliable_out_of_distribution",
        ):
            self.assertIn(token, wi_js)

        cg_js = self.client.get("/static/js/views/causal.js").text
        for token in (
            "scm-shock-explorer-card",
            "scm-residual-fit-card",
            "Level 2 Observational VAR Regression",
            "scm-shock-plot",
            "scm-r2-bar-plot",
            "scm-residual-scatter-plot",
        ):
            self.assertIn(token, cg_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
