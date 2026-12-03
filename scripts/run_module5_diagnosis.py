"""CLI runner for Module 5: Fault Detection and Diagnosis Engine."""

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
from causaltwin.diagnosis import (
    diagnose_ai4i_modes,
    diagnose_hydraulic_subsystems,
    diagnose_tep_faults,
)


def main() -> None:
    report_dir = ROOT_DIR / "reports" / "module5"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Module 5: Fault Detection & Diagnosis ===\n")

    hyd_report = diagnose_hydraulic_subsystems(load_processed_bundle("uci_hydraulic_447"), persist=True)
    (report_dir / "uci_hydraulic_447_diagnosis.json").write_text(
        json.dumps(asdict(hyd_report), indent=2), encoding="utf-8"
    )
    print(f"[uci_hydraulic_447 | origin={hyd_report.data_origin_type}]")
    print(f"  Summary: {hyd_report.summary}")
    for row in hyd_report.per_fault_metrics:
        top_sig = hyd_report.fault_signatures[row["subsystem"]][0]
        print(
            f"   - {row['subsystem']:<18} BalAcc={row['balanced_accuracy']:.4f} | "
            f"Macro-F1={row['macro_f1']:.4f} | Top sensor: {top_sig.channel} (z={top_sig.effect_size_z})"
        )
    print()

    tep_report = diagnose_tep_faults(load_processed_bundle("tep_benchmark"), persist=True)
    (report_dir / "tep_benchmark_diagnosis.json").write_text(
        json.dumps(asdict(tep_report), indent=2), encoding="utf-8"
    )
    print(f"[tep_benchmark | origin={tep_report.data_origin_type}]")
    print(f"  Summary: {tep_report.summary}")
    for row in tep_report.per_fault_metrics[:8]:
        print(
            f"   - Fault {row['fault_id']:02d}: SPE_det={row['pca_spe_detection_rate']:.3f} | "
            f"T2_det={row['pca_t2_detection_rate']:.3f} | delay={row['detection_delay_minutes']} min | "
            f"diag_recall={row['diagnosis_recall']:.3f} | top={row['top_spe_contributor']}"
        )
    print("   ... (all 21 faults saved in reports/module5/tep_benchmark_diagnosis.json)\n")

    ai4i_report = diagnose_ai4i_modes(load_processed_bundle("ai4i_2020"))
    (report_dir / "ai4i_2020_diagnosis.json").write_text(
        json.dumps(asdict(ai4i_report), indent=2), encoding="utf-8"
    )
    print(f"[ai4i_2020 | origin={ai4i_report.data_origin_type}]")
    print(f"  Summary: {ai4i_report.summary}")
    for row in ai4i_report.per_fault_metrics:
        top_sig = ai4i_report.fault_signatures[row["mode"]][0]
        print(
            f"   - Mode {row['mode']:<4} test_pos={row['test_positives']:<2} | "
            f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} | "
            f"Top shift: {top_sig.channel} (z={top_sig.effect_size_z})"
        )
    print()


if __name__ == "__main__":
    main()
