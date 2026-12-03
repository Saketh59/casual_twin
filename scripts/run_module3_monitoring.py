"""CLI runner for Module 3: Exploratory Analysis & Industrial Machine Monitoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import load_processed_bundle
from causaltwin.monitoring import MonitoringEngine, summarize_dataset_monitoring


def main() -> None:
    report_dir = ROOT_DIR / "reports" / "module3"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Module 3: Exploratory Analysis & Machine Monitoring ===\n")
    for dataset_id in ("uci_hydraulic_447", "tep_benchmark", "ai4i_2020"):
        bundle = load_processed_bundle(dataset_id)
        summary = summarize_dataset_monitoring(bundle)
        engine = MonitoringEngine(bundle)

        out_path = report_dir / f"{dataset_id}_monitoring_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        sep = summary["separation_check"]
        print(f"[{dataset_id} | origin={summary['data_origin_type']}]")
        print(f"  Baseline: {summary['baseline_description']}")
        print(f"  Status counts: {summary['status_distribution']}")
        print(
            f"  Anomaly index separation -> baseline mean={sep['baseline_mean_anomaly_index']} "
            f"(p95={sep['baseline_p95_anomaly_index']}) vs fault mean={sep['fault_mean_anomaly_index']} "
            f"(p95={sep['fault_p95_anomaly_index']})"
        )

        # Sample one abnormal row for transparent inspection
        scores = engine.compute_anomaly_scores()
        worst_idx = int(scores.argmax())
        worst_assessment = engine.assess_row(worst_idx)
        top3 = [(d.channel, d.z_score, d.actual_value, d.unit) for d in worst_assessment.abnormal_sensors[:3]]
        print(
            f"  Peak deviation record: {worst_assessment.record_id} -> "
            f"status={worst_assessment.status}, anomaly_index={worst_assessment.anomaly_index}, "
            f"top3={top3}"
        )
        print(f"  Saved summary -> {out_path}\n")


if __name__ == "__main__":
    main()
