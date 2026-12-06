"""CLI runner for Module 6: Temporal Causal Discovery Engine."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.causal import discover_causal_graph
from causaltwin.datasets import load_processed_bundle


def main() -> None:
    out_dir = ROOT_DIR / "reports" / "module6"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Module 6: Temporal Causal Discovery ===\n")

    # 1. AI4I 2020 -> Must be gated as Not supported
    ai4i_res = discover_causal_graph(load_processed_bundle("ai4i_2020"))
    (out_dir / "ai4i_2020_causal.json").write_text(
        json.dumps(asdict(ai4i_res), indent=2), encoding="utf-8"
    )
    print(
        f"[ai4i_2020 | origin={ai4i_res.data_origin_type}] status={ai4i_res.status} "
        f"(compat={ai4i_res.compatibility_status}) -> {ai4i_res.limitations[0]}\n"
    )

    # 2. UCI Hydraulic 447 -> Within-cycle 1 Hz de-seasonalized residuals across key regimes
    hyd_bundle = load_processed_bundle("uci_hydraulic_447")
    for regime in ("cooler_degraded", "pump_leakage", "accumulator_degraded"):
        res = discover_causal_graph(hyd_bundle, regime=regime, max_cycles=24, tau_max=3)
        (out_dir / f"uci_hydraulic_447_{regime}_causal.json").write_text(
            json.dumps(asdict(res), indent=2), encoding="utf-8"
        )
        print(
            f"[uci_hydraulic_447 | regime={regime} | compat={res.compatibility_status}] "
            f"nodes={len(res.nodes)}, edges={len(res.edges)}, samples={res.sample_count}"
        )
        for edge in res.edges[:5]:
            print(
                f"   - {edge.source} -> {edge.target} (lag={edge.lag_label}, "
                f"r={edge.effect_strength:+.3f}, q={edge.q_value:.4g}, "
                f"granger_p={edge.granger_p_value}, tier={edge.confidence_tier})"
            )
        print()

    # 3. TEP -> 3-min multivariate runs (Normal d00_te + Faults 1, 4, 6)
    tep_bundle = load_processed_bundle("tep_benchmark")
    for fid in (0, 1, 4, 6):
        res = discover_causal_graph(tep_bundle, fault_id=fid, split="test", tau_max=3)
        (out_dir / f"tep_benchmark_fault{fid}_causal.json").write_text(
            json.dumps(asdict(res), indent=2), encoding="utf-8"
        )
        print(
            f"[tep_benchmark | fault_id={fid} | transform={res.stationarity_transform} | "
            f"compat={res.compatibility_status}] nodes={len(res.nodes)}, edges={len(res.edges)}"
        )
        for edge in res.edges[:5]:
            print(
                f"   - {edge.source} -> {edge.target} (lag={edge.lag_label}, "
                f"r={edge.effect_strength:+.3f}, q={edge.q_value:.4g}, "
                f"granger_p={edge.granger_p_value}, tier={edge.confidence_tier})"
            )
        print()


if __name__ == "__main__":
    main()
