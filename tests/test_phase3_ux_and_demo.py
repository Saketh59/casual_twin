"""Phase 3 Regression Tests: Streamed Assistant + Grounding, Markdown, Unified Cache-Busting, Tour, Sample CSV & URL Hash."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app


class TestPhase3UxAndDemo(unittest.TestCase):
    """Verify streamed AI chat, numeric grounding guard in stream, unified cache-busting, sample CSV, tour & hash routing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=ROOT_DIR)
        cls.client = TestClient(cls.app)

    def _parse_ndjson(self, body_text: str) -> list[dict]:
        return [json.loads(line) for line in body_text.splitlines() if line.strip()]

    def test_streamed_assistant_deterministic_and_grounded_ollama_fallback(self) -> None:
        # 1. Offline / deterministic streaming path emits meta -> tokens -> verified final
        res_det = self.client.post(
            "/api/assistant/ask/stream",
            json={
                "dataset_id": "uci_hydraulic_447",
                "question": "Why is this machine at risk?",
                "record_pos": 211,
                "use_ollama": False,
            },
        )
        self.assertEqual(res_det.status_code, 200)
        evts = self._parse_ndjson(res_det.text)
        self.assertEqual(evts[0]["type"], "meta")
        self.assertTrue(any(e["type"] == "token" for e in evts))
        self.assertEqual(evts[-1]["type"], "final")
        self.assertEqual(evts[-1]["backend_used"], "deterministic_fallback")
        self.assertEqual(evts[-1]["grounding_check"]["status"], "verified")

        # 2. Live Ollama streaming timeout on 1st model + success on fallback model
        pkt_resp = self.client.get("/api/overview/uci_hydraulic_447?record_pos=211").json()
        anom = pkt_resp["machine_health"]["anomaly_index"]
        stream_calls: list[str] = []

        class _FakeStreamResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self, decode_unicode=True):
                chunks = [
                    json.dumps({"message": {"content": "Observed "}, "done": False}),
                    json.dumps({"message": {"content": f"anomaly index {anom} "}, "done": False}),
                    json.dumps({"message": {"content": "in sample telemetry."}, "done": True}),
                ]
                for c in chunks:
                    yield c

        def fake_stream_post(url, json=None, stream=False, timeout=None):
            stream_calls.append((json or {}).get("model"))
            if len(stream_calls) == 1:
                raise requests.exceptions.Timeout("simulated first-model stream timeout")
            return _FakeStreamResp()

        with (
            patch(
                "causaltwin.assistant.engine.list_ollama_models",
                return_value={
                    "available": True,
                    "models": ["qwen2.5:7b", "llama3.2:latest"],
                    "default_model": "qwen2.5:7b",
                },
            ),
            patch("causaltwin.assistant.engine.requests.post", side_effect=fake_stream_post),
        ):
            res_ok = self.client.post(
                "/api/assistant/ask/stream",
                json={
                    "dataset_id": "uci_hydraulic_447",
                    "question": "Why is this machine at risk?",
                    "record_pos": 211,
                    "use_ollama": True,
                },
            )
            self.assertEqual(res_ok.status_code, 200)
            evts_ok = self._parse_ndjson(res_ok.text)
            self.assertEqual(len(stream_calls), 2)
            self.assertEqual(evts_ok[-1]["type"], "final")
            self.assertFalse(evts_ok[-1]["replace_answer"])
            self.assertTrue(evts_ok[-1]["backend_used"].startswith("ollama:"))
            self.assertEqual(evts_ok[-1]["grounding_check"]["status"], "verified")

    def test_streamed_assistant_grounding_guard_replaces_hallucinated_stream(self) -> None:
        class _FakeHallucinatingStream:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"message": {"content": "Sensor PS99 spiked to 999.9 bar (98.4%)."}, "done": True})

        with (
            patch(
                "causaltwin.assistant.engine.list_ollama_models",
                return_value={"available": True, "models": ["llama3.2:latest"], "default_model": "llama3.2:latest"},
            ),
            patch("causaltwin.assistant.engine.requests.post", return_value=_FakeHallucinatingStream()),
        ):
            res = self.client.post(
                "/api/assistant/ask/stream",
                json={
                    "dataset_id": "uci_hydraulic_447",
                    "question": "Why is this machine at risk?",
                    "record_pos": 211,
                    "use_ollama": True,
                },
            )
            self.assertEqual(res.status_code, 200)
            evts = self._parse_ndjson(res.text)
            final = evts[-1]
            self.assertEqual(final["type"], "final")
            self.assertTrue(final["replace_answer"])
            self.assertEqual(final["backend_used"], "deterministic_fallback")
            self.assertTrue(final["grounding_check"]["grounding_guard_triggered"])
            self.assertIn("999.9", final["grounding_check"]["rejected_claims"])
            self.assertNotIn("999.9", final["answer"])

    def test_sample_csv_download_and_ingest_end_to_end(self) -> None:
        csv_res = self.client.get("/api/datasets/sample-csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res.headers["content-type"])
        lines = [l for l in csv_res.text.splitlines() if l.strip()]
        self.assertEqual(len(lines), 91)  # 1 header + 90 observations

        up = self.client.post(
            "/api/datasets/upload",
            json={
                "filename": "sample_pump_telemetry.csv",
                "csv_text": csv_res.text,
                "dataset_name": "Sample Pump Phase 3 Check",
            },
        )
        self.assertEqual(up.status_code, 200, up.text)
        did = up.json()["dataset"]["dataset_id"]
        try:
            self.assertEqual(up.json()["row_count"], 90)
            cg = self.client.get(f"/api/causal/{did}").json()
            self.assertEqual(cg["status"], "completed")
        finally:
            self.client.delete(f"/api/datasets/{did}")

    def test_unified_cache_busting_and_phase3_frontend_features(self) -> None:
        html = self.client.get("/").text
        versions_found = set(re.findall(r"/static/[^\s\"']+\?v=([A-Za-z0-9]+)", html))
        self.assertEqual(len(versions_found), 1, f"Multiple or missing static versions in HTML: {versions_found}")
        expected_v = next(iter(versions_found))

        app_js = self.client.get("/static/js/app.js").text
        view_paths = [
            "/static/js/views/overview.js",
            "/static/js/views/monitoring.js",
            "/static/js/views/causal.js",
            "/static/js/views/prediction.js",
            "/static/js/views/whatif.js",
            "/static/js/views/decisions.js",
            "/static/js/views/benchmarking.js",
            "/static/js/views/assistant.js",
        ]
        for js_path in ["/static/js/app.js", *view_paths]:
            txt = app_js if js_path == "/static/js/app.js" else self.client.get(js_path).text
            imported_vs = set(re.findall(r"""from\s+["'][^"']+\?v=([A-Za-z0-9]+)["']""", txt))
            self.assertEqual(imported_vs, {expected_v}, f"Version mismatch in {js_path}: {imported_vs} vs {expected_v}")

        # Verify Guided Demo Tour startup invite notification, Sample CSV Loader, URL Hash Routing, Streaming & Markdown
        self.assertIn("demo-tour-invite", html)
        self.assertIn("start-demo-tour-btn", html)
        self.assertIn("dismiss-demo-tour-btn", html)
        self.assertIn("demo-tour-panel", html)
        self.assertIn("load-sample-csv-btn", html)
        for tok in ("DEMO_TOUR_STEPS", "writeStateToHash", "applyHashToState", "hashchange", "getSampleCsvText", 'setActiveView("overview")'):
            self.assertIn(tok, app_js)

        asst_js = self.client.get("/static/js/views/assistant.js").text
        for tok in ("askAssistantStream", "chat-md-h", "chat-md-list", "chat-md-code", "chat-sensor-token", "streaming-chat-body"):
            self.assertIn(tok, asst_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
