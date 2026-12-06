"""CLI runner for Module 13: Noise Resilience and Model Robustness Enhancement."""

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
from causaltwin.prediction import list_prediction_tasks
from causaltwin.robustness import run_robustness_experiment


def main() -> None:
    out_dir = ROOT_DIR / "reports" / "module13"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Module 13: Noise Resilience & Robustness Enhancement ===\n")
    summary_rows: list[dict] = []

    for dataset_id in ("uci_hydraulic_447", "ai4i_2020", "tep_benchmark"):
        bundle = load_processed_bundle(dataset_id)
        for task_name in list_prediction_tasks(dataset_id):
            report = run_robustness_experiment(
                bundle=bundle,
                task_name=task_name,
                noise_levels=(0.0, 0.1, 0.25, 0.5, 1.0),
                seed=42,
                persist=True,
            )
            out_path = out_dir / f"{dataset_id}_{task_name}_robustness.json"
            out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

            b = report.baseline_summary
            e = report.enhanced_summary
            print(
                f"[{dataset_id} | origin={report.data_origin_type} | task={task_name}] "
                f"benefited={report.benefited_from_augmentation}"
            )
            print(
                f"  Baseline ({b.model_name}, clean_only, {b.preprocessing_strategy}): "
                f"Clean PR={b.clean_metrics['pr_auc']:.4f} | "
                f"sigma=0.25 PR={b.noisy_sigma_0_25_metrics['pr_auc']:.4f} | "
                f"sigma=0.5 PR={b.noisy_sigma_0_50_metrics['pr_auc']:.4f} | "
                f"sigma=1.0 PR={b.noisy_sigma_1_00_metrics['pr_auc']:.4f} | "
                f"Ret(0.1..0.5)={b.mean_retention_moderate_pct:.1f}%, Ret(0.1..1.0)={b.mean_retention_all_positive_pct:.1f}%"
            )
            print(
                f"  Enhanced ({e.model_name}, {e.augmentation_strategy}, {e.preprocessing_strategy}): "
                f"Clean PR={e.clean_metrics['pr_auc']:.4f} | "
                f"sigma=0.25 PR={e.noisy_sigma_0_25_metrics['pr_auc']:.4f} | "
                f"sigma=0.5 PR={e.noisy_sigma_0_50_metrics['pr_auc']:.4f} | "
                f"sigma=1.0 PR={e.noisy_sigma_1_00_metrics['pr_auc']:.4f} | "
                f"Ret(0.1..0.5)={e.mean_retention_moderate_pct:.1f}%, Ret(0.1..1.0)={e.mean_retention_all_positive_pct:.1f}%"
            )
            print(f"  Verdict: {report.summary_verdict}")
            print(f"  Saved -> {out_path}\n")

            summary_rows.append(
                {
                    "dataset_id": dataset_id,
                    "data_origin_type": report.data_origin_type,
                    "task_name": task_name,
                    "benefited": report.benefited_from_augmentation,
                    "baseline_model": b.model_name,
                    "enhanced_model": e.model_name,
                    "enhanced_strategy": e.augmentation_strategy,
                    "enhanced_prep": e.preprocessing_strategy,
                    "baseline_clean_pr": b.clean_metrics["pr_auc"],
                    "enhanced_clean_pr": e.clean_metrics["pr_auc"],
                    "baseline_050_pr": b.noisy_sigma_0_50_metrics["pr_auc"],
                    "enhanced_050_pr": e.noisy_sigma_0_50_metrics["pr_auc"],
                    "baseline_100_pr": b.noisy_sigma_1_00_metrics["pr_auc"],
                    "enhanced_100_pr": e.noisy_sigma_1_00_metrics["pr_auc"],
                    "baseline_ret_all": b.mean_retention_all_positive_pct,
                    "enhanced_ret_all": e.mean_retention_all_positive_pct,
                }
            )

    (out_dir / "module13_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
