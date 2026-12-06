"""CLI runner for Module 12: Reproducible Stress Testing & Benchmarking Suite."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.benchmarking import run_benchmark_experiment
from causaltwin.datasets import load_processed_bundle
from causaltwin.prediction import list_prediction_tasks


def main() -> None:
    out_dir = ROOT_DIR / "reports" / "module12"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Module 12: Stress Testing & Reproducible Benchmarking ===\n")
    for dataset_id in ("uci_hydraulic_447", "ai4i_2020", "tep_benchmark"):
        bundle = load_processed_bundle(dataset_id)
        for task_name in list_prediction_tasks(dataset_id):
            report = run_benchmark_experiment(bundle, task_name=task_name, seed=42)
            out_path = out_dir / f"{dataset_id}_{task_name}_benchmark.json"
            out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

            print(
                f"[{dataset_id} | origin={report.data_origin_type} | task={task_name} | "
                f"best={report.best_model_name} | retention={report.robustness_retention_pct:.2f}%]"
            )
            for m in report.model_comparison:
                print(
                    f"   Model {m.model_name:<24} ROC={m.roc_auc:.4f} PR={m.pr_auc:.4f} "
                    f"F1={m.f1:.4f} fit={m.fit_seconds:.2f}s"
                )
            noise_summary = ", ".join(
                f"sigma={p.noise_sigma}->PR={p.pr_auc:.3f}({p.pr_auc_retention_pct:.1f}%)"
                for p in report.noise_stress_curve
            )
            print(f"   Noise stress: {noise_summary}")
            if report.sensor_dropout_stress:
                top_drop = report.sensor_dropout_stress[0]
                print(
                    f"   Critical sensor group: {top_drop.dropped_group} "
                    f"(PR drop={top_drop.pr_auc_drop:+.4f})"
                )
            print(f"   Saved -> {out_path}\n")


if __name__ == "__main__":
    main()
