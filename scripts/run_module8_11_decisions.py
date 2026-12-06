"""CLI runner for Modules 8-11: What-If Explorer & Gated Intervention Support."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import load_processed_bundle
from causaltwin.decisions import WhatIfSimulator, build_decision_support_bundle
from causaltwin.prediction import load_trained_predictor


def main() -> None:
    out_dir = ROOT_DIR / "reports" / "module8_11"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Modules 8-11: What-If Sensitivity & Intervention Gating ===\n")

    # 1. Module 8 What-If demonstrations on real records
    hyd_bundle = load_processed_bundle("uci_hydraulic_447")
    hyd_pred = load_trained_predictor("uci_hydraulic_447", "cooler_severe")
    hyd_sim = WhatIfSimulator(hyd_bundle, hyd_pred)
    # Pick a severe cooler failure cycle (cycle_id=1, row 0) and inspect sensitivity to raising CE_mean
    hyd_res = hyd_sim.simulate_adjustment(record_pos=0, proposed_values={"CE_mean": 47.0})
    print(
        f"[uci_hydraulic_447 | cooler_severe What-If] baseline={hyd_res.baseline_probability:.3f} -> "
        f"adjusted(CE_mean=47.0%)={hyd_res.adjusted_probability:.3f} "
        f"(delta={hyd_res.delta_probability:+.3f}, nn_dist={hyd_res.nearest_training_distance:.3f}, "
        f"extrap={hyd_res.extrapolation_warning})"
    )
    print(f"  Tag: {hyd_res.evidence_level}\n")

    ai4i_bundle = load_processed_bundle("ai4i_2020")
    ai4i_pred = load_trained_predictor("ai4i_2020", "machine_failure")
    ai4i_sim = WhatIfSimulator(ai4i_bundle, ai4i_pred)
    fail_rows = ai4i_bundle.df.index[ai4i_bundle.df["Machine failure"] == 1].tolist()
    ai4i_res = ai4i_sim.simulate_adjustment(
        record_pos=int(fail_rows[0]),
        proposed_values={"Torque [Nm]": 35.0},
    )
    print(
        f"[ai4i_2020 | machine_failure What-If] baseline={ai4i_res.baseline_probability:.3f} -> "
        f"adjusted(Torque=35 Nm)={ai4i_res.adjusted_probability:.3f} "
        f"(delta={ai4i_res.delta_probability:+.3f}, nn_dist={ai4i_res.nearest_training_distance:.3f}, "
        f"extrap={ai4i_res.extrapolation_warning})"
    )
    print(f"  Tag: {ai4i_res.evidence_level}\n")

    # 2. Modules 9-11 strict scientific gating reports across all 3 datasets
    for dataset_id in ("uci_hydraulic_447", "tep_benchmark", "ai4i_2020"):
        gate_bundle = build_decision_support_bundle(dataset_id)
        (out_dir / f"{dataset_id}_decisions_gate.json").write_text(
            json.dumps(asdict(gate_bundle), indent=2),
            encoding="utf-8",
        )
        print(
            f"[{dataset_id} | origin={gate_bundle.data_origin_type}] "
            f"M9={gate_bundle.intervention_assessment.status} | "
            f"M10={gate_bundle.intervention_timing.status} | "
            f"M11={gate_bundle.side_effect_analysis.status}"
        )

    (out_dir / "sample_what_if_results.json").write_text(
        json.dumps(
            {
                "uci_hydraulic_447_cooler": asdict(hyd_res),
                "ai4i_2020_failure": asdict(ai4i_res),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
