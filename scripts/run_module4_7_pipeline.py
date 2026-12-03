"""CLI runner for Modules 4 & 7: Failure Prediction and Explainable AI."""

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
from causaltwin.explainability import build_explainer_from_split
from causaltwin.prediction import list_prediction_tasks, train_and_evaluate_task


def main() -> None:
    xai_dir = ROOT_DIR / "reports" / "module7"
    xai_dir.mkdir(parents=True, exist_ok=True)

    print("=== CausalTwin Modules 4 & 7: Failure Prediction & Explainable AI ===\n")
    for dataset_id in ("uci_hydraulic_447", "ai4i_2020", "tep_benchmark"):
        bundle = load_processed_bundle(dataset_id)
        for task_name in list_prediction_tasks(dataset_id):
            predictor, split = train_and_evaluate_task(bundle, task_name=task_name, persist=True)
            comp = predictor.comparison
            best_m = next(m for m in comp.models if m.model_name == comp.best_model_name)

            print(
                f"[{dataset_id} | origin={comp.data_origin_type} | task={task_name} | "
                f"compat={comp.compatibility_status}]"
            )
            print(f"  Split: {comp.split_strategy} (train={comp.train_size:,}, test={comp.test_size:,})")
            print(f"  Positive rate: train={comp.train_positive_rate:.2%}, test={comp.test_positive_rate:.2%}")
            for m in comp.models:
                marker = "*" if m.model_name == comp.best_model_name else " "
                print(
                    f"   {marker} {m.model_name:<24} ROC-AUC={m.roc_auc:.4f} | "
                    f"PR-AUC={m.pr_auc:.4f} | F1={m.f1:.4f} | BalAcc={m.balanced_accuracy:.4f} | "
                    f"Brier={m.brier_score:.4f}"
                )

            explainer = build_explainer_from_split(predictor, split)
            global_xai = explainer.global_importance(split.X_test, max_samples=250, top_k=8)
            pos_indices = [i for i, val in enumerate(split.y_test) if val == 1]
            sample_idx = pos_indices[0] if pos_indices else 0
            local_xai = explainer.explain_instance(split.X_test.iloc[[sample_idx]], top_k=5)

            top3_global = [(f.display_name, f.attribution) for f in global_xai.top_features[:3]]
            print(f"  Global SHAP top 3: {top3_global}")
            print(f"  Sample local XAI (test row {sample_idx}): {local_xai.plain_language_summary}")
            print(f"  Evidence note: {local_xai.evidence_level}\n")

            xai_payload = {
                "global_importance": asdict(global_xai),
                "sample_local_explanation": asdict(local_xai),
                "best_model_metrics": asdict(best_m),
            }
            (xai_dir / f"{dataset_id}_{task_name}_xai.json").write_text(
                json.dumps(xai_payload, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
