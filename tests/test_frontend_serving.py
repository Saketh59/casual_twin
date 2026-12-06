"""Verification tests for Section 11: Frontend Foundation & Static Serving."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.api import create_app


class TestFrontendFoundation(unittest.TestCase):
    """Verify FastAPI static frontend delivery and allowed-tech constraints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=ROOT_DIR)
        cls.client = TestClient(cls.app)

    def test_index_html_and_static_assets_serve_cleanly(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.text
        self.assertIn("CausalTwin", html)
        self.assertIn("plotly", html.lower())
        self.assertIn("cytoscape", html.lower())

        # Verify strict allowed-tech policy (no React/Angular/Vue/TypeScript)
        lowered = html.lower()
        for banned in ("react", "angular", "vue", ".tsx", ".ts\""):
            self.assertNotIn(banned, lowered)

        for asset in (
            "/static/css/styles.css",
            "/static/js/api.js",
            "/static/js/components.js",
            "/static/js/views/overview.js",
            "/static/js/views/monitoring.js",
            "/static/js/views/causal.js",
            "/static/js/views/prediction.js",
            "/static/js/views/whatif.js",
            "/static/js/views/decisions.js",
            "/static/js/views/benchmarking.js",
            "/static/js/views/assistant.js",
            "/static/js/app.js",
        ):
            r = self.client.get(asset)
            self.assertEqual(r.status_code, 200, f"Failed serving {asset}")
            self.assertGreater(len(r.text), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
