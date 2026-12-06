"""Verification tests for arbitrary Custom CSV upload, analysis pipeline, and API/UI compatibility."""

from __future__ import annotations

import io
import math
import sys
import tempfile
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


def _make_supervised_csv_text(n_rows: int = 90) -> str:
    rng = np.random.default_rng(42)
    rows = []
    temp_prev = 40.0
    for i in range(n_rows):
        degraded = i >= 55
        pressure = 150.0 + (-18.0 if degraded else 0.0) + float(rng.normal(0.0, 1.2))
        temp = 42.0 + (22.0 if degraded else 0.0) + 0.15 * (i if degraded else 0) + float(rng.normal(0.0, 0.9))
        # Lagged effect from previous temp to vibration
        vib = 0.45 + 0.045 * (temp_prev - 40.0) + (0.6 if degraded else 0.0) + float(rng.normal(0.0, 0.05))
        flow = 10.5 + (-2.4 if degraded else 0.0) + 0.5 * math.sin(i * 0.2) + float(rng.normal(0.0, 0.25))
        temp_prev = temp
        failure_flag = 1 if degraded else 0
        rows.append(
            {
                "timestamp_s": i * 2,
                "temp_c": round(temp, 4),
                "pressure_bar": round(pressure, 4),
                "vibration_mm_s": round(vib, 4),
                "flow_lpm": round(flow, 4),
                "failure_flag": failure_flag,
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


def _make_unsupervised_csv_text(n_rows: int = 55) -> str:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n_rows):
        spike = 4.5 if i in (48, 49, 50, 51) else 0.0
        rows.append(
            {
                "spindle_temp": round(50.0 + spike * 4.0 + float(rng.normal(0.0, 0.8)), 4),
                "motor_current": round(12.0 + spike * 1.5 + float(rng.normal(0.0, 0.4)), 4),
                "vibration_rms": round(0.35 + spike * 0.4 + float(rng.normal(0.0, 0.03)), 4) if i != 10 else "",
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


class TestCustomCsvUpload(unittest.TestCase):
    """End-to-end checks for arbitrary custom CSV ingestion and full module routing."""

    def test_supervised_csv_full_pipeline_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(project_root=Path(tmp))
            client = TestClient(app)

            csv_text = _make_supervised_csv_text(90)
            up = client.post(
                "/api/datasets/upload",
                json={
                    "filename": "pump_rig_run01.csv",
                    "csv_text": csv_text,
                    "dataset_name": "Pump Rig Run 01",
                    "target_column": "failure_flag",
                    "time_column": "timestamp_s",
                    "data_origin_type": "user_uploaded_csv",
                    "baseline_mode": "auto",
                },
            )
            self.assertEqual(up.status_code, 200, up.text)
            info = up.json()
            did = info["dataset_id"]
            self.assertTrue(did.startswith("custom_"))
            self.assertTrue(info["has_supervised_target"])
            self.assertEqual(info["target_column"], "failure_flag")
            self.assertEqual(info["time_column"], "timestamp_s")
            self.assertEqual(info["row_count"], 90)
            self.assertEqual(info["feature_count"], 4)

            # Dataset appears in /api/datasets while /api/health keeps core loaded_datasets clean
            ds_list = client.get("/api/datasets").json()["datasets"]
            custom_entries = [d for d in ds_list if d["dataset_id"] == did]
            self.assertEqual(len(custom_entries), 1)
            self.assertTrue(custom_entries[0]["is_custom"])
            self.assertEqual(client.get("/api/health").json()["loaded_datasets"], [])

            pos = info["default_record_pos"]
            ov = client.get(f"/api/overview/{did}?record_pos={pos}").json()
            self.assertEqual(ov["dataset_id"], did)
            self.assertEqual(ov["row_count"], 90)
            self.assertIn("anomaly_index", ov["machine_health"])

            mon = client.get(f"/api/monitoring/{did}/summary").json()
            self.assertEqual(mon["row_count"], 90)
            rec = client.get(f"/api/monitoring/{did}/record/{pos}").json()
            self.assertIn("primary_readings", rec)
            tr = client.get(f"/api/monitoring/{did}/trends").json()
            self.assertIn("series", tr)

            pred = client.get(f"/api/prediction/{did}").json()
            self.assertEqual(pred["compatibility_status"], "compatible")
            self.assertGreater(len(pred["global_xai"]["top_features"]), 0)
            exp = client.get(f"/api/prediction/{did}/explain/{pos}").json()
            self.assertGreater(len(exp["top_drivers"]), 0)

            diag = client.get(f"/api/diagnosis/{did}").json()
            self.assertGreater(len(diag["fault_signatures"]), 0)

            causal = client.get(f"/api/causal/{did}").json()
            self.assertIn(causal["status"], ("completed", "unavailable"))

            gate = client.get(f"/api/decisions/{did}").json()
            self.assertEqual(gate["intervention_assessment"]["optimization_compatibility"], "not_supported")

            bench = client.get(f"/api/benchmarking/{did}").json()
            self.assertIsNotNone(bench["module12_benchmark"])
            self.assertIsNotNone(bench["module13_robustness"])
            self.assertGreater(len(bench["module13_robustness"]["per_sigma_comparison"]), 0)
            self.assertGreater(len(bench["module12_benchmark"]["sensor_dropout_stress"]), 0)
            self.assertIn(bench["promotion_decision"]["decision"], ("KEEP_BASELINE", "PROMOTE_ENHANCED_CANDIDATE"))

            ctrl = client.get(f"/api/whatif/{did}/controls?record_pos={pos}").json()
            self.assertEqual(len(ctrl["controls"]), 4)
            first_ctrl = ctrl["controls"][0]
            sim = client.post(
                f"/api/whatif/{did}/simulate",
                json={
                    "record_pos": pos,
                    "proposed_values": {first_ctrl["feature"]: first_ctrl["min_value"]},
                },
            ).json()
            self.assertIn(
                sim["prediction_reliability"],
                ("in_domain", "caution_partial_shift", "unreliable_out_of_distribution"),
            )
            self.assertIn("nearest_training_distance", sim)

            ans = client.post(
                "/api/assistant/ask",
                json={
                    "dataset_id": did,
                    "question": "Why is this machine flagged at risk?",
                    "record_pos": pos,
                    "use_ollama": False,
                },
            )
            self.assertEqual(ans.status_code, 200, ans.text)
            self.assertTrue(len(ans.json()["answer"]) > 20)

            # Delete uploaded CSV
            del_res = client.delete(f"/api/datasets/{did}")
            self.assertEqual(del_res.status_code, 200)
            ds_after = client.get("/api/datasets").json()["datasets"]
            self.assertFalse(any(d["dataset_id"] == did for d in ds_after))

    def test_unsupervised_csv_with_missing_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(project_root=Path(tmp))
            client = TestClient(app)

            csv_text = _make_unsupervised_csv_text(55)
            up = client.post(
                "/api/datasets/upload",
                json={
                    "filename": "spindle_no_labels.csv",
                    "csv_text": csv_text,
                    "target_column": "__none__",
                    "time_column": "__none__",
                },
            )
            self.assertEqual(up.status_code, 200, up.text)
            info = up.json()
            did = info["dataset_id"]
            self.assertFalse(info["has_supervised_target"])
            self.assertEqual(info["default_task"], "anomaly_detection")

            pos = info["default_record_pos"]
            self.assertEqual(client.get(f"/api/overview/{did}?record_pos={pos}").status_code, 200)
            self.assertEqual(client.get(f"/api/prediction/{did}").status_code, 200)
            self.assertEqual(client.get(f"/api/prediction/{did}/explain/{pos}").status_code, 200)
            self.assertEqual(client.get(f"/api/diagnosis/{did}").status_code, 200)
            bench_unsup = client.get(f"/api/benchmarking/{did}").json()
            self.assertIsNone(bench_unsup["module12_benchmark"])
            self.assertIsNone(bench_unsup["module13_robustness"])
            ctrl = client.get(f"/api/whatif/{did}/controls?record_pos={pos}").json()
            self.assertGreater(len(ctrl["controls"]), 0)
            first_ctrl = ctrl["controls"][0]
            sim = client.post(
                f"/api/whatif/{did}/simulate",
                json={"record_pos": pos, "proposed_values": {first_ctrl["feature"]: first_ctrl["median_value"]}},
            )
            self.assertEqual(sim.status_code, 200, sim.text)

    def test_upload_validation_and_core_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(project_root=Path(tmp))
            client = TestClient(app)

            too_short = "a,b\n1,2\n3,4\n"
            r1 = client.post("/api/datasets/upload", json={"filename": "short.csv", "csv_text": too_short})
            self.assertEqual(r1.status_code, 400)

            no_numeric = "\n".join(["col_a,col_b"] + ["foo,bar" for _ in range(15)])
            r2 = client.post("/api/datasets/upload", json={"filename": "text.csv", "csv_text": no_numeric})
            self.assertEqual(r2.status_code, 400)

            r_del = client.delete("/api/datasets/uci_hydraulic_447")
            self.assertEqual(r_del.status_code, 400)


if __name__ == "__main__":
    unittest.main()
