"""Verification tests for Module 6: Temporal Causal Discovery Engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.causal import discover_causal_graph
from causaltwin.causal.discovery import LEVEL_2_LABEL
from causaltwin.datasets import load_processed_bundle


class TestCausalDiscovery(unittest.TestCase):
    """Verify scientific gating, Level 2 labeling, and real PCMCI+ discoveries."""

    def test_ai4i_is_strictly_refused_by_compatibility_gate(self) -> None:
        res = discover_causal_graph(load_processed_bundle("ai4i_2020"))
        self.assertEqual(res.status, "not_supported")
        self.assertEqual(res.compatibility_status, "Not supported")
        self.assertEqual(res.nodes, [])
        self.assertEqual(res.edges, [])

    def test_hydraulic_447_discovers_within_cycle_deseasonalized_links(self) -> None:
        res = discover_causal_graph(
            load_processed_bundle("uci_hydraulic_447"),
            regime="cooler_degraded",
            max_cycles=16,
            tau_max=3,
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.compatibility_status, "Partially supported")
        self.assertEqual(res.sampling_interval_seconds, 1.0)
        self.assertEqual(res.evidence_level, LEVEL_2_LABEL)
        self.assertGreater(len(res.edges), 0)
        self.assertTrue(any(e.granger_p_value is not None for e in res.edges))
        for edge in res.edges:
            self.assertNotEqual(edge.source, edge.target)
            self.assertLessEqual(edge.q_value, 0.05)
            self.assertEqual(edge.evidence_level, LEVEL_2_LABEL)
            self.assertGreaterEqual(edge.lag_seconds, 1.0)

    def test_tep_discovers_candidate_links_with_closed_loop_disclosure(self) -> None:
        res = discover_causal_graph(
            load_processed_bundle("tep_benchmark"),
            fault_id=4,
            split="test",
            tau_max=3,
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.compatibility_status, "Partially supported")
        self.assertEqual(res.sampling_interval_seconds, 180.0)
        self.assertGreater(len(res.edges), 0)
        self.assertTrue(any("closed-loop" in lim.lower() for lim in res.limitations))
        for edge in res.edges:
            self.assertLessEqual(edge.q_value, 0.05)
            self.assertEqual(edge.evidence_level, LEVEL_2_LABEL)
            self.assertIn(edge.lag_steps, (1, 2, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
