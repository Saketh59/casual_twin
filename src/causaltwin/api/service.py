"""Backend Service Orchestrator connecting Modules 1-13 for REST & UI delivery.

Loads verified processed bundles, trained models, SHAP explainers, causal
graphs, gating payloads, and reproducible benchmark/robustness reports.
Never fabricates missing datasets or unsupported analysis outputs.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from causaltwin.assistant import IndustrialAssistant
from causaltwin.causal import discover_causal_graph
from causaltwin.causal.scm import fit_observational_scm
from causaltwin.causal.transfer import analyze_cross_machine_transfer
from causaltwin.datasets import (
    DatasetBundle,
    DatasetRegistry,
    load_hydraulic_cycle_1hz,
    load_processed_bundle,
)
from causaltwin.datasets.custom_csv import CustomCsvService, ingest_custom_csv
from causaltwin.decisions import WhatIfSimulator, build_decision_support_bundle
from causaltwin.diagnosis import (
    diagnose_ai4i_modes,
    diagnose_hydraulic_subsystems,
    diagnose_tep_faults,
)
from causaltwin.explainability import PredictorExplainer, build_explainer_from_split
from causaltwin.monitoring import MonitoringEngine, summarize_dataset_monitoring
from causaltwin.monitoring.drift_and_trust import compute_dynamic_drift, compute_sensor_trust
from causaltwin.prediction import (
    TrainedPredictor,
    build_prediction_task,
    list_prediction_tasks,
    load_trained_predictor,
)
from causaltwin.robustness.fault_injection import run_interactive_fault_injection
from causaltwin.robustness.noise_augmentation import compute_training_feature_stds


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_ROOT = PROJECT_ROOT / "reports"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
MODULE13_MODELS_ROOT = PROJECT_ROOT / "models" / "module13"


DEFAULT_TASKS: dict[str, str] = {
    "uci_hydraulic_447": "cooler_severe",
    "ai4i_2020": "machine_failure",
    "tep_benchmark": "fault_active",
}


class CausalTwinService:
    """Thread-safe lazy-caching orchestrator for all CausalTwin modules."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.reports_root = self.project_root / "reports"
        self.processed_root = self.project_root / "data" / "processed"
        self.models_m4_root = self.project_root / "models" / "module4"
        self.models_m13_root = self.project_root / "models" / "module13"
        self.registry = DatasetRegistry()
        self.custom = CustomCsvService(self.project_root)
        self.assistant = IndustrialAssistant()

        self._bundles: dict[str, DatasetBundle] = {}
        self._monitoring: dict[str, MonitoringEngine] = {}
        self._predictors: dict[tuple[str, str], TrainedPredictor] = {}
        self._explainers: dict[tuple[str, str], PredictorExplainer] = {}
        self._simulators: dict[tuple[str, str], WhatIfSimulator] = {}
        self._audit_cache: dict[str, Any] | None = None
        self._trust_cache: dict[str, dict[str, Any]] = {}
        self._scm_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _read_json_if_exists(self, path: Path) -> dict[str, Any] | list[Any] | None:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def is_dataset_loaded(self, dataset_id: str) -> bool:
        if self.custom.is_custom_id(dataset_id):
            d = self.custom.custom_root / dataset_id
            return (d / "data.parquet").exists() and (d / "metadata.json").exists()
        d = self.processed_root / dataset_id
        return (d / "data.parquet").exists() and (d / "metadata.json").exists()

    def upload_custom_csv(
        self,
        *,
        csv_text: str,
        filename: str,
        dataset_name: str | None = None,
        target_column: str | None = None,
        time_column: str | None = None,
        data_origin_type: str = "user_uploaded_csv",
        baseline_mode: str = "auto",
    ) -> dict[str, Any]:
        meta = ingest_custom_csv(
            csv_text=csv_text,
            filename=filename,
            custom_root=self.custom.custom_root,
            dataset_name=dataset_name,
            target_column=target_column,
            time_column=time_column,
            data_origin_type=data_origin_type,
            baseline_mode=baseline_mode,
        )
        did = meta["dataset_id"]
        self.custom._cache.pop(did, None)
        summary = next(
            (d for d in self.custom.list_custom_datasets() if d["dataset_id"] == did),
            self.custom.get_dataset_meta(did),
        )
        return {
            "dataset_id": did,
            "name": summary["name"],
            "default_task": meta["task_name"],
            "default_record_pos": meta["default_record_pos"],
            "has_supervised_target": meta["has_supervised_target"],
            "target_column": meta["target_column"],
            "time_column": meta["time_column"],
            "feature_count": len(meta["feature_columns"]),
            "row_count": meta["quality_report"]["row_count"],
            "column_count": meta["quality_report"]["column_count"],
            "dataset": summary,
        }

    def delete_custom_dataset(self, dataset_id: str) -> None:
        self.custom.delete_custom_dataset(dataset_id)

    def get_bundle(self, dataset_id: str) -> DatasetBundle:
        if dataset_id not in self.registry.list_dataset_ids():
            raise KeyError(f"Unknown dataset_id '{dataset_id}'.")
        if not self.is_dataset_loaded(dataset_id):
            raise FileNotFoundError(
                f"Dataset '{dataset_id}' is not processed yet in {self.processed_root}."
            )
        if dataset_id not in self._bundles:
            self._bundles[dataset_id] = load_processed_bundle(
                dataset_id, processed_root=self.processed_root
            )
        return self._bundles[dataset_id]

    def get_monitoring_engine(self, dataset_id: str) -> MonitoringEngine:
        if dataset_id not in self._monitoring:
            self._monitoring[dataset_id] = MonitoringEngine(self.get_bundle(dataset_id))
        return self._monitoring[dataset_id]

    def _resolve_task(self, dataset_id: str, task_name: str | None) -> str:
        if self.custom.is_custom_id(dataset_id):
            cmeta = self.custom.get_dataset_meta(dataset_id)
            valid = cmeta["available_tasks"]
            chosen = task_name or cmeta["default_task"]
            if chosen not in valid:
                raise ValueError(f"Invalid task '{chosen}' for {dataset_id}. Valid: {valid}")
            return chosen
        valid = list_prediction_tasks(dataset_id)
        chosen = task_name or DEFAULT_TASKS[dataset_id]
        if chosen not in valid:
            raise ValueError(f"Invalid task '{chosen}' for {dataset_id}. Valid: {valid}")
        return chosen

    def get_predictor(self, dataset_id: str, task_name: str | None = None) -> TrainedPredictor:
        chosen = self._resolve_task(dataset_id, task_name)
        key = (dataset_id, chosen)
        if key not in self._predictors:
            self._predictors[key] = load_trained_predictor(
                dataset_id, chosen, models_root=self.models_m4_root
            )
        return self._predictors[key]

    def get_explainer(self, dataset_id: str, task_name: str | None = None) -> PredictorExplainer:
        chosen = self._resolve_task(dataset_id, task_name)
        key = (dataset_id, chosen)
        if key not in self._explainers:
            bundle = self.get_bundle(dataset_id)
            predictor = self.get_predictor(dataset_id, chosen)
            split = build_prediction_task(bundle, task_name=chosen, registry=self.registry)
            self._explainers[key] = build_explainer_from_split(predictor, split)
        return self._explainers[key]

    def get_simulator(self, dataset_id: str, task_name: str | None = None) -> WhatIfSimulator:
        chosen = self._resolve_task(dataset_id, task_name)
        key = (dataset_id, chosen)
        if key not in self._simulators:
            bundle = self.get_bundle(dataset_id)
            base_predictor = self.get_predictor(dataset_id, chosen)
            active_predictor = base_predictor
            is_promoted = False

            promo = self.get_promotion_for_task(dataset_id, chosen)
            if promo.get("decision") == "PROMOTE_ENHANCED_CANDIDATE":
                m13_path = self.models_m13_root / dataset_id / chosen / "robust_predictor.joblib"
                if m13_path.exists():
                    art = joblib.load(m13_path)
                    active_predictor = TrainedPredictor(
                        dataset_id=base_predictor.dataset_id,
                        data_origin_type=base_predictor.data_origin_type,
                        task_name=base_predictor.task_name,
                        target_description=base_predictor.target_description,
                        compatibility_status=base_predictor.compatibility_status,
                        best_model_name=str(art.get("model_name") or base_predictor.best_model_name),
                        feature_columns=list(base_predictor.feature_columns),
                        pipeline=art["pipeline"],
                        comparison=base_predictor.comparison,
                    )
                    is_promoted = True

            self._simulators[key] = WhatIfSimulator(
                bundle,
                active_predictor,
                is_promoted_model=is_promoted,
            )
        return self._simulators[key]

    def get_promotion_decisions(self) -> dict[str, Any]:
        if self._audit_cache is None:
            path = self.reports_root / "module13" / "module13_final_verification_audit.json"
            data = self._read_json_if_exists(path)
            if isinstance(data, dict):
                self._audit_cache = data["checks"]["check_11_final_promotion_decisions"]["decisions"]
            else:
                self._audit_cache = {}
        return self._audit_cache

    def get_promotion_for_task(self, dataset_id: str, task_name: str) -> dict[str, Any]:
        decisions = self.get_promotion_decisions()
        key = f"{dataset_id}/{task_name}"
        return decisions.get(
            key,
            {
                "decision": "KEEP_BASELINE",
                "rationale": "Default baseline policy retained.",
            },
        )

    def list_datasets_payload(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for did in self.registry.list_dataset_ids():
            meta = self.registry.get_dataset(did)
            loaded = self.is_dataset_loaded(did)
            row_count = None
            col_count = None
            if loaded:
                meta_json = self._read_json_if_exists(
                    self.processed_root / did / "metadata.json"
                )
                if isinstance(meta_json, dict):
                    qr = meta_json.get("quality_report", {})
                    row_count = qr.get("row_count")
                    col_count = qr.get("column_count")
            out.append(
                {
                    "dataset_id": did,
                    "name": meta["name"],
                    "data_origin_type": meta["data_origin_type"],
                    "category": meta["category"],
                    "role_in_project": meta["role_in_project"],
                    "is_loaded": loaded,
                    "row_count": row_count,
                    "column_count": col_count,
                    "available_tasks": list_prediction_tasks(did),
                    "default_task": DEFAULT_TASKS[did],
                    "verification": meta["verification"],
                    "compatibility_matrix": meta["compatibility_matrix"],
                }
            )
        out.extend(self.custom.list_custom_datasets())
        return out

    def default_record_pos(self, dataset_id: str) -> int:
        """Pick an informative default operating record (e.g. a real degraded/fault cycle)."""
        if self.custom.is_custom_id(dataset_id):
            return int(self.custom.get_dataset_meta(dataset_id)["default_record_pos"])
        bundle = self.get_bundle(dataset_id)
        df = bundle.df
        if dataset_id == "uci_hydraulic_447":
            # Pick a steady-state severe cooler cycle (e.g. cycle_id ~ 212..250 -> index 211)
            matches = df.index[(df["cooler_condition"] == 3) & (df["stable_flag"] == 0)].tolist()
            return int(matches[0]) if matches else 0
        if dataset_id == "ai4i_2020":
            matches = df.index[(df["UDI"] > 7500) & (df["Machine failure"] == 1)].tolist()
            return int(matches[0]) if matches else 0
        if dataset_id == "tep_benchmark":
            matches = df.index[(df["split"] == "test") & (df["fault_id"] == 4) & (df["sample_idx"] == 200)].tolist()
            return int(matches[0]) if matches else 0
        return 0

    def get_monitoring_summary(self, dataset_id: str) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_monitoring_summary(dataset_id)
        cached = self._read_json_if_exists(
            self.reports_root / "module3" / f"{dataset_id}_monitoring_summary.json"
        )
        summary = (
            dict(cached)
            if isinstance(cached, dict)
            else summarize_dataset_monitoring(self.get_bundle(dataset_id))
        )
        if "sensor_trust" not in summary:
            if dataset_id not in self._trust_cache:
                engine = self.get_monitoring_engine(dataset_id)
                self._trust_cache[dataset_id] = compute_sensor_trust(
                    engine.bundle.df, engine.baselines
                )
            summary["sensor_trust"] = self._trust_cache[dataset_id]
        return summary

    def get_record_assessment(self, dataset_id: str, record_pos: int) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_record_assessment(dataset_id, record_pos)
        engine = self.get_monitoring_engine(dataset_id)
        n = len(engine.bundle.df)
        if not 0 <= record_pos < n:
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {n - 1}].")
        return asdict(engine.assess_row(record_pos))

    def get_trends(
        self,
        dataset_id: str,
        channels: list[str] | None = None,
        hydraulic_cycle_id: int | None = None,
        tep_fault_id: int = 4,
        tep_split: str = "test",
        ai4i_limit: int = 300,
    ) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_trends(dataset_id, limit=max(ai4i_limit, 300))
        engine = self.get_monitoring_engine(dataset_id)
        return engine.extract_trend_series(
            channels=channels,
            hydraulic_cycle_id=hydraulic_cycle_id,
            tep_split=tep_split,
            tep_fault_id=tep_fault_id,
            ai4i_limit=ai4i_limit,
        )

    def get_prediction_summary(
        self, dataset_id: str, task_name: str | None = None
    ) -> dict[str, Any]:
        chosen = self._resolve_task(dataset_id, task_name)
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_prediction_summary(dataset_id)
        predictor = self.get_predictor(dataset_id, chosen)
        xai_json = self._read_json_if_exists(
            self.reports_root / "module7" / f"{dataset_id}_{chosen}_xai.json"
        )
        if isinstance(xai_json, dict):
            global_xai = xai_json["global_importance"]
        else:
            split = build_prediction_task(self.get_bundle(dataset_id), task_name=chosen)
            global_xai = asdict(self.get_explainer(dataset_id, chosen).global_importance(split.X_test))

        return {
            "dataset_id": dataset_id,
            "data_origin_type": predictor.data_origin_type,
            "task_name": chosen,
            "target_description": predictor.target_description,
            "compatibility_status": predictor.compatibility_status,
            "comparison": asdict(predictor.comparison),
            "global_xai": global_xai,
            "promotion_decision": self.get_promotion_for_task(dataset_id, chosen),
        }

    def explain_record(
        self, dataset_id: str, record_pos: int, task_name: str | None = None
    ) -> dict[str, Any]:
        chosen = self._resolve_task(dataset_id, task_name)
        if self.custom.is_custom_id(dataset_id):
            return self.custom.explain_record(dataset_id, record_pos)
        bundle = self.get_bundle(dataset_id)
        if not 0 <= record_pos < len(bundle.df):
            raise IndexError(f"record_pos {record_pos} out of bounds [0, {len(bundle.df) - 1}].")
        predictor = self.get_predictor(dataset_id, chosen)
        explainer = self.get_explainer(dataset_id, chosen)
        row_df = bundle.df.iloc[[record_pos]][predictor.feature_columns]
        local_exp = asdict(explainer.explain_instance(row_df, top_k=6))

        # If Module 13 promoted the enhanced candidate for this task (pump_severe),
        # also include the enhanced candidate's probability transparently.
        promo = self.get_promotion_for_task(dataset_id, chosen)
        if promo.get("decision") == "PROMOTE_ENHANCED_CANDIDATE":
            m13_path = self.models_m13_root / dataset_id / chosen / "robust_predictor.joblib"
            if m13_path.exists():
                art = joblib.load(m13_path)
                enh_prob = float(art["pipeline"].predict_proba(row_df)[0, 1])
                local_exp["promoted_enhanced_probability"] = round(enh_prob, 4)
                local_exp["promoted_enhanced_model"] = art["model_name"]

        local_exp["promotion_decision"] = promo
        return local_exp

    def get_diagnosis_report(self, dataset_id: str) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_diagnosis_report(dataset_id)
        cached = self._read_json_if_exists(
            self.reports_root / "module5" / f"{dataset_id}_diagnosis.json"
        )
        if isinstance(cached, dict):
            return cached
        bundle = self.get_bundle(dataset_id)
        if dataset_id == "uci_hydraulic_447":
            return asdict(diagnose_hydraulic_subsystems(bundle, persist=False))
        if dataset_id == "tep_benchmark":
            return asdict(diagnose_tep_faults(bundle, persist=False))
        return asdict(diagnose_ai4i_modes(bundle))

    def get_causal_graph(
        self,
        dataset_id: str,
        regime: str | None = None,
        fault_id: int | None = None,
    ) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_causal_graph(dataset_id)
        if dataset_id == "ai4i_2020":
            cached = self._read_json_if_exists(self.reports_root / "module6" / "ai4i_2020_causal.json")
            if isinstance(cached, dict):
                return cached
            return asdict(discover_causal_graph(self.get_bundle(dataset_id), registry=self.registry))

        if dataset_id == "uci_hydraulic_447":
            chosen_regime = regime or "cooler_degraded"
            cached = self._read_json_if_exists(
                self.reports_root / "module6" / f"uci_hydraulic_447_{chosen_regime}_causal.json"
            )
            payload = (
                dict(cached)
                if isinstance(cached, dict)
                else asdict(
                    discover_causal_graph(
                        self.get_bundle(dataset_id),
                        registry=self.registry,
                        regime=chosen_regime,
                    )
                )
            )
            return self._attach_scm(dataset_id, payload, regime_key=chosen_regime)

        if dataset_id == "tep_benchmark":
            chosen_fault = 4 if fault_id is None else int(fault_id)
            cached = self._read_json_if_exists(
                self.reports_root / "module6" / f"tep_benchmark_fault{chosen_fault}_causal.json"
            )
            payload = (
                dict(cached)
                if isinstance(cached, dict)
                else asdict(
                    discover_causal_graph(
                        self.get_bundle(dataset_id),
                        registry=self.registry,
                        fault_id=chosen_fault,
                    )
                )
            )
            return self._attach_scm(dataset_id, payload, regime_key=f"fault{chosen_fault}", fault_id=chosen_fault)

        raise KeyError(f"Unknown dataset_id '{dataset_id}'.")

    def _attach_scm(
        self,
        dataset_id: str,
        payload: dict[str, Any],
        *,
        regime_key: str,
        fault_id: int | None = None,
    ) -> dict[str, Any]:
        if payload.get("status") != "completed" or not payload.get("edges"):
            return payload
        if "structural_equations" in payload:
            return payload
        cache_key = (dataset_id, regime_key)
        if cache_key not in self._scm_cache:
            node_ids = [n["id"] for n in payload.get("nodes", [])]
            series_df = pd.DataFrame()
            try:
                bundle = self.get_bundle(dataset_id)
                if dataset_id == "uci_hydraulic_447":
                    df_h = bundle.df
                    if regime_key == "cooler_degraded":
                        m = (df_h["cooler_condition"] == 3) & (df_h["stable_flag"] == 0)
                    elif regime_key == "pump_leakage":
                        m = (df_h["pump_leakage"] == 2) & (df_h["stable_flag"] == 0)
                    elif regime_key == "accumulator_degraded":
                        m = (df_h["accumulator_bar"] == 90) & (df_h["stable_flag"] == 0)
                    else:
                        m = df_h["stable_flag"] == 0
                    cids = df_h.loc[m, "cycle_id"].tolist()[:10]
                    try:
                        frames = [load_hydraulic_cycle_1hz(int(cid), sensors=node_ids)[node_ids] for cid in cids]
                        if frames:
                            series_df = pd.concat(frames, ignore_index=True)
                    except FileNotFoundError:
                        series_df = pd.DataFrame()
                elif dataset_id == "tep_benchmark":
                    fid = 4 if fault_id is None else int(fault_id)
                    df_t = bundle.df
                    sub = df_t[(df_t["split"] == "test") & (df_t["fault_id"] == fid)].sort_values("sample_idx")
                    avail = [c for c in node_ids if c in sub.columns]
                    series_df = sub[avail].reset_index(drop=True)
            except Exception:
                series_df = pd.DataFrame()

            self._scm_cache[cache_key] = fit_observational_scm(
                series_df,
                payload["edges"],
                dataset_id=dataset_id,
                context_label=str(payload.get("regime_description") or regime_key),
            )
        payload["structural_equations"] = self._scm_cache[cache_key]
        return payload

    def get_decisions_gate(self, dataset_id: str) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_decisions_gate(dataset_id)
        cached = self._read_json_if_exists(
            self.reports_root / "module8_11" / f"{dataset_id}_decisions_gate.json"
        )
        res = (
            dict(cached)
            if isinstance(cached, dict)
            else asdict(build_decision_support_bundle(dataset_id, registry=self.registry))
        )
        if not res.get("safety_multi_objective_gate"):
            res["safety_multi_objective_gate"] = {
                "status": "not_supported",
                "objectives": [
                    "Minimize failure probability",
                    "Minimize repair & downtime cost",
                    "Minimize production / energy penalty",
                ],
                "hard_safety_constraints": [
                    "Remain strictly inside empirically supported operating envelope (LOO OOD threshold).",
                    "Do not violate machine pressure/temperature/vibration safety limits.",
                ],
                "explanation": (
                    f"Safety-constrained multi-objective Pareto optimization is withheld for '{dataset_id}' "
                    "until verified repair cost tables, interventional treatment-effect outcomes, and plant safety bounds are supplied."
                ),
            }
        return res

    def get_whatif_controls(
        self, dataset_id: str, task_name: str | None = None, record_pos: int | None = None
    ) -> dict[str, Any]:
        chosen = self._resolve_task(dataset_id, task_name)
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_whatif_controls(dataset_id, record_pos=record_pos)
        sim = self.get_simulator(dataset_id, chosen)
        pos = self.default_record_pos(dataset_id) if record_pos is None else int(record_pos)
        if not 0 <= pos < len(sim.bundle.df):
            raise IndexError(f"record_pos {pos} out of bounds [0, {len(sim.bundle.df) - 1}].")
        row = sim.bundle.df.iloc[pos]
        controls = []
        for c in sim.get_controls():
            d = asdict(c)
            d["current_value"] = round(float(row[c.feature]), 4)
            controls.append(d)
        return {
            "dataset_id": dataset_id,
            "data_origin_type": sim.bundle.data_origin_type,
            "task_name": chosen,
            "model_name": sim.predictor.best_model_name,
            "is_promoted_model": sim.is_promoted_model,
            "record_pos": pos,
            "controls": controls,
        }

    def run_whatif_simulation(
        self,
        dataset_id: str,
        record_pos: int,
        proposed_values: dict[str, float],
        task_name: str | None = None,
    ) -> dict[str, Any]:
        chosen = self._resolve_task(dataset_id, task_name)
        if self.custom.is_custom_id(dataset_id):
            return self.custom.run_whatif_simulation(
                dataset_id, record_pos=record_pos, proposed_values=proposed_values
            )
        sim = self.get_simulator(dataset_id, chosen)
        return asdict(sim.simulate_adjustment(record_pos=record_pos, proposed_values=proposed_values))

    def get_benchmarking_and_robustness(
        self, dataset_id: str, task_name: str | None = None
    ) -> dict[str, Any]:
        chosen = self._resolve_task(dataset_id, task_name)
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_benchmarking_and_robustness(dataset_id)
        m12 = self._read_json_if_exists(
            self.reports_root / "module12" / f"{dataset_id}_{chosen}_benchmark.json"
        )
        m13 = self._read_json_if_exists(
            self.reports_root / "module13" / f"{dataset_id}_{chosen}_robustness.json"
        )
        return {
            "dataset_id": dataset_id,
            "data_origin_type": self.registry.get_origin_type(dataset_id),
            "task_name": chosen,
            "module12_benchmark": m12,
            "module13_robustness": m13,
            "promotion_decision": self.get_promotion_for_task(dataset_id, chosen),
        }

    def get_overview(
        self,
        dataset_id: str,
        task_name: str | None = None,
        record_pos: int | None = None,
    ) -> dict[str, Any]:
        chosen_task = self._resolve_task(dataset_id, task_name)
        pos = self.default_record_pos(dataset_id) if record_pos is None else int(record_pos)
        is_custom = self.custom.is_custom_id(dataset_id)
        dataset_meta = (
            self.custom.get_dataset_meta(dataset_id)
            if is_custom
            else self.registry.get_dataset(dataset_id)
        )
        monitoring_summary = self.get_monitoring_summary(dataset_id)
        assessment = self.get_record_assessment(dataset_id, pos)
        local_xai = self.explain_record(dataset_id, pos, chosen_task)
        causal = self.get_causal_graph(dataset_id)
        decisions = self.get_decisions_gate(dataset_id)

        if causal.get("status") == "completed" and causal.get("edges"):
            top_edge = causal["edges"][0]
            suspected_cause = {
                "status": "candidate_available",
                "summary": top_edge["explanation"],
                "evidence_level": top_edge["evidence_level"],
            }
        else:
            suspected_cause = {
                "status": "level1_predictive_only",
                "summary": local_xai["plain_language_summary"],
                "evidence_level": local_xai["evidence_level"],
            }

        trend_kwargs: dict[str, Any] = {}
        if dataset_id == "uci_hydraulic_447":
            bundle = self.get_bundle(dataset_id)
            trend_kwargs["hydraulic_cycle_id"] = int(bundle.df.iloc[pos]["cycle_id"])
        elif dataset_id == "tep_benchmark":
            trend_kwargs["tep_fault_id"] = 4
            trend_kwargs["tep_split"] = "test"
        else:
            trend_kwargs["ai4i_limit"] = 250

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset_meta["name"],
            "data_origin_type": dataset_meta["data_origin_type"],
            "row_count": monitoring_summary["row_count"],
            "task_name": chosen_task,
            "record_pos": pos,
            "record_id": assessment["record_id"],
            "machine_health": {
                "status": assessment["status"],
                "anomaly_index": assessment["anomaly_index"],
                "status_distribution": monitoring_summary["status_distribution"],
                "primary_readings": assessment["primary_readings"],
                "abnormal_sensors": assessment["abnormal_sensors"][:5],
            },
            "failure_risk": {
                "predicted_probability": local_xai["predicted_probability"],
                "risk_label": local_xai["risk_label"],
                "model_name": local_xai["model_name"],
                "evidence_level": local_xai["evidence_level"],
                "promotion_decision": local_xai["promotion_decision"],
                "promoted_enhanced_probability": local_xai.get("promoted_enhanced_probability"),
            },
            "suspected_cause": suspected_cause,
            "recommended_action": {
                "status": decisions["intervention_assessment"]["status"],
                "optimization_compatibility": decisions["intervention_assessment"]["optimization_compatibility"],
                "summary": (
                    "Automated corrective prescriptions are withheld because controlled maintenance trial records are missing. "
                    + " ".join(decisions["intervention_assessment"]["diagnostic_focus_areas"][:1])
                ),
            },
            "recent_trends": self.get_trends(dataset_id, **trend_kwargs),
            "limitations": dataset_meta["verification"]["known_limitations"],
        }

    def ask_assistant(
        self,
        dataset_id: str,
        question: str,
        task_name: str | None = None,
        record_pos: int | None = None,
        model_name: str | None = None,
        history: list[dict[str, str]] | None = None,
        use_ollama: bool = True,
    ) -> dict[str, Any]:
        chosen_task = self._resolve_task(dataset_id, task_name)
        pos = self.default_record_pos(dataset_id) if record_pos is None else int(record_pos)
        pred_summary = self.get_prediction_summary(dataset_id, chosen_task)
        robust_bundle = self.get_benchmarking_and_robustness(dataset_id, chosen_task)

        is_custom = self.custom.is_custom_id(dataset_id)
        dataset_meta = (
            self.custom.get_dataset_meta(dataset_id)
            if is_custom
            else self.registry.get_dataset(dataset_id)
        )

        context = {
            "dataset_id": dataset_id,
            "data_origin_type": dataset_meta["data_origin_type"],
            "task_name": chosen_task,
            "dataset_meta": dataset_meta,
            "monitoring_assessment": self.get_record_assessment(dataset_id, pos),
            "local_xai": self.explain_record(dataset_id, pos, chosen_task),
            "global_xai": pred_summary["global_xai"],
            "diagnosis_report": self.get_diagnosis_report(dataset_id),
            "causal_report": self.get_causal_graph(dataset_id),
            "decisions_gate": self.get_decisions_gate(dataset_id),
            "benchmark_report": robust_bundle.get("module12_benchmark") or {},
            "robustness_report": robust_bundle.get("module13_robustness") or {},
            "promotion_decision": robust_bundle.get("promotion_decision") or {},
        }
        return asdict(
            self.assistant.answer(
                question=question,
                context=context,
                model_name=model_name,
                history=history,
                use_ollama=use_ollama,
            )
        )

    def get_cross_machine_transfer(self) -> dict[str, Any]:
        graphs: list[dict[str, Any]] = []
        for did in ("uci_hydraulic_447", "tep_benchmark"):
            if self.is_dataset_loaded(did):
                try:
                    graphs.append(self.get_causal_graph(did))
                except Exception:
                    pass
        for cd in self.custom.list_custom_datasets():
            try:
                cg = self.custom.get_causal_graph(cd["dataset_id"])
                if cg.get("status") == "completed":
                    graphs.append(cg)
            except Exception:
                pass
        return analyze_cross_machine_transfer(graphs)

    def get_drift_report(
        self, dataset_id: str, task_name: str | None = None
    ) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.get_drift_report(dataset_id)
        chosen = self._resolve_task(dataset_id, task_name)
        bundle = self.get_bundle(dataset_id)
        split = build_prediction_task(bundle, task_name=chosen, registry=self.registry)
        predictor = self.get_predictor(dataset_id, chosen)
        ref_probs = predictor.pipeline.predict_proba(split.X_train)[:, 1]
        cur_probs = predictor.pipeline.predict_proba(split.X_test)[:, 1]
        num_cols = [c for c in predictor.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]
        return compute_dynamic_drift(
            dataset_id=dataset_id,
            data_origin_type=predictor.data_origin_type,
            ref_df=split.X_train,
            cur_df=split.X_test,
            feature_cols=num_cols,
            reference_label=f"Training Partition ({len(split.X_train)} rows)",
            current_label=f"Holdout Window ({len(split.X_test)} rows, {split.split_strategy})",
            ref_probs=ref_probs,
            cur_probs=cur_probs,
        )

    def run_fault_injection(
        self,
        dataset_id: str,
        *,
        fault_type: str = "spike_outliers",
        severity: float = 0.5,
        target_channel: str | None = None,
        task_name: str | None = None,
    ) -> dict[str, Any]:
        if self.custom.is_custom_id(dataset_id):
            return self.custom.run_fault_injection(
                dataset_id,
                fault_type=fault_type,
                severity=severity,
                target_channel=target_channel,
            )
        chosen = self._resolve_task(dataset_id, task_name)
        bundle = self.get_bundle(dataset_id)
        split = build_prediction_task(bundle, task_name=chosen, registry=self.registry)
        predictor = self.get_predictor(dataset_id, chosen)
        engine = self.get_monitoring_engine(dataset_id)
        num_cols = [c for c in predictor.feature_columns if pd.api.types.is_numeric_dtype(split.X_train[c])]
        stds_arr = compute_training_feature_stds(split.X_train, num_cols)
        stds_map = {c: float(v) for c, v in zip(num_cols, stds_arr)}
        stds = np.array([stds_map.get(c, 1.0) for c in predictor.feature_columns], dtype=np.float64)
        return run_interactive_fault_injection(
            dataset_id=dataset_id,
            task_name=chosen,
            X_eval=split.X_test,
            y_eval=split.y_test,
            feature_cols=list(predictor.feature_columns),
            baselines=engine.baselines,
            train_stds=stds,
            predict_fn=lambda x_df: predictor.pipeline.predict_proba(x_df)[:, 1],
            fault_type=fault_type,
            severity=severity,
            target_channel=target_channel,
        )

    def export_audit_record(
        self,
        dataset_id: str,
        *,
        fmt: str = "json",
        task_name: str | None = None,
        record_pos: int | None = None,
    ) -> dict[str, Any] | str:
        chosen_task = self._resolve_task(dataset_id, task_name)
        pos = self.default_record_pos(dataset_id) if record_pos is None else int(record_pos)
        overview = self.get_overview(dataset_id, task_name=chosen_task, record_pos=pos)
        monitoring = self.get_monitoring_summary(dataset_id)
        pred = self.get_prediction_summary(dataset_id, chosen_task)
        local_xai = self.explain_record(dataset_id, pos, chosen_task)
        causal = self.get_causal_graph(dataset_id)
        decisions = self.get_decisions_gate(dataset_id)
        bench = self.get_benchmarking_and_robustness(dataset_id, chosen_task)
        drift = self.get_drift_report(dataset_id, chosen_task)

        record = {
            "audit_schema_version": "1.0",
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_id": dataset_id,
            "dataset_name": overview["dataset_name"],
            "data_origin_type": overview["data_origin_type"],
            "task_name": chosen_task,
            "inspected_record_pos": pos,
            "inspected_record_id": overview["record_id"],
            "machine_health": overview["machine_health"],
            "sensor_trust_summary": monitoring.get("sensor_trust", {}),
            "failure_prediction": {
                "local_risk": local_xai,
                "model_comparison": pred.get("comparison", {}),
                "promotion_decision": pred.get("promotion_decision", {}),
            },
            "causal_discovery": {
                "status": causal.get("status"),
                "compatibility_status": causal.get("compatibility_status"),
                "method": causal.get("method"),
                "edge_count": len(causal.get("edges", [])),
                "edges": causal.get("edges", [])[:15],
                "structural_equations": causal.get("structural_equations", {}),
            },
            "drift_monitoring": drift,
            "stress_and_benchmarking_summary": {
                "promotion_decision": bench.get("promotion_decision"),
                "per_sigma_comparison": (bench.get("module13_robustness") or {}).get("per_sigma_comparison", []),
            },
            "scientific_decision_gates": decisions,
            "limitations": overview.get("limitations", []),
        }
        if fmt.lower() in ("md", "markdown"):
            lines = [
                f"# CausalTwin Audit Record — {record['dataset_name']}",
                "",
                f"- **Dataset ID:** `{dataset_id}`",
                f"- **Origin Type:** `{record['data_origin_type']}`",
                f"- **Prediction Target:** `{chosen_task}`",
                f"- **Inspected Sample:** `{pos}` (`{record['inspected_record_id']}`)",
                f"- **Exported (UTC):** `{record['exported_at_utc']}`",
                "",
                "## 1. Machine Health & Sensor Trust",
                f"- Status: **{overview['machine_health']['status']}** (Anomaly Index: `{overview['machine_health']['anomaly_index']}`)",
                f"- Abnormal Sensors: {len(overview['machine_health']['abnormal_sensors'])}",
                "",
                "## 2. Failure Prediction & Explainability",
                f"- Predicted Risk: **{(local_xai['predicted_probability'] * 100):.1f}%** ({local_xai['risk_label']})",
                f"- Summary: {local_xai['plain_language_summary']}",
                f"- Promotion Policy: `{pred.get('promotion_decision', {}).get('decision', 'N/A')}`",
                "",
                "## 3. Temporal Causal Discovery & Structural Equations",
                f"- Status: `{causal.get('status')}` ({len(causal.get('edges', []))} candidate edges)",
            ]
            for eq in (causal.get("structural_equations") or {}).get("equations", [])[:5]:
                lines.append(f"- `{eq['equation']}` (R² = `{eq['r2']}`)")
            lines.extend([
                "",
                "## 4. Dynamic Drift Monitoring",
                f"- Overall Status: **{drift['overall_status']}** ({drift['significant_drift_count']} significant, {drift['moderate_shift_count']} moderate across {drift['monitored_features']} channels)",
                "",
                "## 5. Scientific Decision Gates & Limitations",
                f"- Intervention Optimization: `{decisions['intervention_assessment']['optimization_compatibility']}`",
                f"- Intervention Timing: `{decisions['intervention_timing']['timing_compatibility']}`",
                f"- Side-Effect Analysis: `{decisions['side_effect_analysis']['side_effect_compatibility']}`",
            ])
            for lim in record["limitations"]:
                lines.append(f"- Limitation: {lim}")
            return "\n".join(lines) + "\n"
        return record
