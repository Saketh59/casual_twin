"""Evidence-Grounded Industrial AI Assistant (Ollama + Deterministic Fallback).

Uses a local Ollama chat model (e.g., qwen2.5:7b or llama3.2) strictly grounded
in verified CausalTwin evidence packets from Modules 1-13. Automatically falls
back to a sensor-aware deterministic responder when Ollama is unavailable.
Never invents sensor measurements, causal links, or repair ROI.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

from .grounding import select_ollama_candidates, verify_narrative_grounding


DEFAULT_OLLAMA_URL = os.environ.get("CAUSALTWIN_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("CAUSALTWIN_OLLAMA_MODEL", "qwen2.5:7b")

SUGGESTED_QUESTIONS: list[str] = [
    "Why is this machine at risk?",
    "What is the pressure which causes failure?",
    "What is causing the temperature increase?",
    "Which variables are associated with this fault?",
    "Which corrective action can be supported by the available evidence?",
    "What happens if production load or operating conditions change?",
    "How reliable is this model under noisy sensors?",
    "What are the limitations of this analysis?",
]

SYSTEM_PROMPT = """You are the CausalTwin Industrial AI Assistant, speaking as a concise, trustworthy reliability engineer.
Answer the engineer's question clearly and directly using ONLY the verified telemetry and analysis facts provided.

Strict Scientific Rules:
1. NEVER invent numbers, sensor readings, failure thresholds, causal arrows, repair costs, or safe intervention windows not present in the provided facts.
2. NEVER mention internal system labels ("JSON", "VERIFIED_EVIDENCE", "Module", "Section", or "Level 1/2/3/4"). Speak naturally about sensors, failure risk, and physical behavior.
3. Answer the exact question directly using concrete measurements, fault-group shifts, and candidate causal links relevant to the question:
   - E.g., if asked about pressure, cite the relevant observed pressure readings (PS1, PS2, PS5, PS6 with values, units, and z-scores), pressure shifts between normal and fault states, temporal links involving pressure (with lag time and partial correlation), and pressure sensor-dropout sensitivity—while stating honestly if no single failure-causing pressure threshold is proven.
4. Keep scientific certainty clear in plain language:
   - Statistical risk drivers (SHAP, anomaly scores, fault shifts) show correlation, NOT proven root cause.
   - Temporal causal links (lagged partial correlations) are observational candidates that require physical validation, NOT proven interventions.
   - Do not recommend repair actions, costs, or timing windows when controlled maintenance records are unavailable.
5. Respect data origin ('real_physical_sensor_telemetry', 'process_simulation_benchmark', or 'synthetic_benchmark').
6. Keep answers crisp and scannable (short paragraphs or bullet points with exact values and physical units).
7. ONLY state digits/numbers directly present in the brief or exact x100 percentage conversions (never invent prose numbers like 'top 3' or invented thresholds—say 'top several'). Every number and sensor code in your answer is verified automatically."""


@dataclass(frozen=True)
class EvidenceReference:
    """Traceable source backing a statement made by the assistant."""

    module: str
    title: str
    evidence_level: str
    detail: str


@dataclass
class AssistantResponse:
    """Structured response consumed by the API and Frontend chat view."""

    dataset_id: str
    data_origin_type: str
    question: str
    intent: str
    backend_used: str
    model_name: str
    answer: str
    evidence_references: list[EvidenceReference]
    graph_links: list[dict[str, Any]]
    analysis_links: list[dict[str, Any]]
    limitations: list[str]
    suggested_questions: list[str]
    grounding_check: dict[str, Any] = field(default_factory=dict)


def list_ollama_models(ollama_url: str = DEFAULT_OLLAMA_URL) -> dict[str, Any]:
    """Query local Ollama server for available chat models."""
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
        if resp.status_code != 200:
            return {"available": False, "models": [], "default_model": None}
        raw_models = resp.json().get("models", [])
        chat_models = [
            m["name"]
            for m in raw_models
            if isinstance(m.get("name"), str) and "embed" not in m["name"].lower()
        ]
        chosen = (
            DEFAULT_OLLAMA_MODEL
            if DEFAULT_OLLAMA_MODEL in chat_models
            else (chat_models[0] if chat_models else None)
        )
        return {"available": bool(chat_models), "models": chat_models, "default_model": chosen}
    except requests.RequestException:
        return {"available": False, "models": [], "default_model": None}


def _classify_intent(question: str) -> str:
    q = question.lower().strip()
    if any(k in q for k in ("limit", "caveat", "missing", "synthetic", "simulated", "origin", "assumption")):
        return "limitations"
    if any(k in q for k in ("corrective", "action", "fix", "repair", "interven", "recommend", "cost", "timing", "when should")):
        return "interventions"
    if any(k in q for k in ("what if", "what-if", "what happens if", "if we change", "adjust", "production load", "change torque", "change flow")):
        return "what_if"
    if any(k in q for k in ("noise", "robust", "stress", "spike", "drift", "benchmark", "reliable", "accuracy")):
        return "robustness"
    if any(k in q for k in ("temperature", "temp", "heat", "ts1", "xmeas_9", "pressure", "ps1", "ps2", "ps5", "ps6", "flow", "fs1", "vibration", "vs1", "causing", "causes", "cause of")):
        return "causal_variable"
    if any(k in q for k in ("associated", "fault", "diagnos", "signature", "which variable")):
        return "fault_associations"
    if any(k in q for k in ("risk", "status", "happening", "health", "critical", "warning", "why")):
        return "risk_status"
    return "general_summary"


def _build_verified_evidence_packet(context: dict[str, Any]) -> dict[str, Any]:
    """Assemble a concise, exact JSON evidence packet across Modules 1-13."""
    assessment = context["monitoring_assessment"]
    local_xai = context.get("local_xai") or {}
    global_xai = context.get("global_xai") or {}
    diagnosis = context.get("diagnosis_report") or {}
    causal = context.get("causal_report") or {}
    decisions = context.get("decisions_gate") or {}
    robustness = context.get("robustness_report") or {}
    benchmark = context.get("benchmark_report") or {}
    promotion = context.get("promotion_decision") or {}
    dataset_meta = context.get("dataset_meta") or {}

    fault_sigs_compact = {
        k: [
            {
                "channel": s["channel"],
                "label": s["label"],
                "unit": s["unit"],
                "baseline_mean": s["baseline_mean"],
                "fault_mean": s["fault_mean"],
                "cohens_d": s["effect_size_z"],
            }
            for s in v[:5]
        ]
        for k, v in (diagnosis.get("fault_signatures") or {}).items()
    }

    causal_edges_compact = [
        {
            "source": e["source"],
            "target": e["target"],
            "lag": e["lag_label"],
            "parcorr": e["effect_strength"],
            "fdr_q": e["q_value"],
            "granger_p": e["granger_p_value"],
            "tier": e["confidence_tier"],
        }
        for e in (causal.get("edges") or [])[:15]
    ]

    return {
        "dataset_id": context["dataset_id"],
        "dataset_name": dataset_meta.get("name"),
        "data_origin_type": context["data_origin_type"],
        "active_task": context.get("task_name"),
        "inspected_record": {
            "record_id": assessment.get("record_id"),
            "status": assessment.get("status"),
            "anomaly_index": assessment.get("anomaly_index"),
            "baseline_reference": assessment.get("baseline_description"),
            "primary_readings": assessment.get("primary_readings"),
            "top_abnormal_sensors": assessment.get("abnormal_sensors", [])[:8],
        },
        "failure_prediction_and_shap": {
            "evidence_level": local_xai.get("evidence_level"),
            "model_name": local_xai.get("model_name"),
            "predicted_probability": local_xai.get("predicted_probability"),
            "risk_label": local_xai.get("risk_label"),
            "promoted_enhanced_probability": local_xai.get("promoted_enhanced_probability"),
            "local_top_drivers": local_xai.get("top_drivers", [])[:6],
            "global_top_features": (global_xai.get("top_features") or [])[:8],
        },
        "fault_diagnosis": {
            "summary": diagnosis.get("summary"),
            "per_fault_metrics": (diagnosis.get("per_fault_metrics") or [])[:8],
            "fault_signatures_by_group": fault_sigs_compact,
        },
        "temporal_causal_discovery": {
            "status": causal.get("status"),
            "compatibility_status": causal.get("compatibility_status"),
            "evidence_level": causal.get("evidence_level"),
            "regime": causal.get("regime_description"),
            "edges": causal_edges_compact,
            "suspected_pathways": causal.get("suspected_pathways", [])[:5],
            "limitations": causal.get("limitations", []),
        },
        "interventions_and_timing_gate": {
            "assessment_status": (decisions.get("intervention_assessment") or {}).get("status"),
            "optimization_compatibility": (decisions.get("intervention_assessment") or {}).get("optimization_compatibility"),
            "timing_compatibility": (decisions.get("intervention_timing") or {}).get("timing_compatibility"),
            "side_effect_compatibility": (decisions.get("side_effect_analysis") or {}).get("side_effect_compatibility"),
            "missing_experimental_evidence": (decisions.get("intervention_assessment") or {}).get("missing_experimental_evidence", []),
            "observational_focus_hints": (decisions.get("intervention_assessment") or {}).get("diagnostic_focus_areas", []),
        },
        "benchmarking_and_robustness": {
            "promotion_decision": promotion,
            "sensor_dropout_impact": (benchmark.get("sensor_dropout_stress") or [])[:5],
            "baseline_clean_pr_auc": (robustness.get("baseline_summary") or {}).get("clean_metrics", {}).get("pr_auc"),
            "baseline_sigma_050_pr_auc": (robustness.get("baseline_summary") or {}).get("noisy_sigma_0_50_metrics", {}).get("pr_auc"),
            "enhanced_clean_pr_auc": (robustness.get("enhanced_summary") or {}).get("clean_metrics", {}).get("pr_auc"),
            "enhanced_sigma_050_pr_auc": (robustness.get("enhanced_summary") or {}).get("noisy_sigma_0_50_metrics", {}).get("pr_auc"),
        },
        "known_dataset_limitations": (dataset_meta.get("verification") or {}).get("known_limitations", []),
    }


def _collect_references_and_links(
    intent: str,
    question: str,
    context: dict[str, Any],
) -> tuple[list[EvidenceReference], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    dataset_id = context["dataset_id"]
    origin = context["data_origin_type"]
    task_name = context.get("task_name", "")
    assessment = context["monitoring_assessment"]
    local_xai = context.get("local_xai") or {}
    diagnosis = context.get("diagnosis_report") or {}
    causal = context.get("causal_report") or {}
    decisions = context.get("decisions_gate") or {}
    promotion = context.get("promotion_decision") or {}

    refs: list[EvidenceReference] = []
    graph_links: list[dict[str, Any]] = []
    analysis_links: list[dict[str, Any]] = []
    limitations: list[str] = [f"Data origin: {origin}."]
    if origin != "real_physical_sensor_telemetry":
        limitations.append("Benchmark dataset (not real physical factory telemetry).")

    refs.append(
        EvidenceReference(
            module="Sensor Monitoring",
            title=f"Sample {assessment.get('record_id')}",
            evidence_level="Observed Measurement",
            detail=f"Status: {assessment.get('status')} (anomaly index {assessment.get('anomaly_index')})",
        )
    )
    if local_xai:
        refs.append(
            EvidenceReference(
                module="Failure Risk & SHAP",
                title=f"{task_name} risk estimate",
                evidence_level="Predictive Correlation (Non-Causal)",
                detail=local_xai.get("plain_language_summary", ""),
            )
        )

    if causal.get("status") == "completed" and causal.get("edges"):
        refs.append(
            EvidenceReference(
                module="Causal Graph",
                title=causal.get("regime_description", "Causal Graph"),
                evidence_level="Observational Candidate",
                detail=f"{len(causal['edges'])} temporal links identified.",
            )
        )
        graph_links.append(
            {"label": "Open Causal Graph", "view": "causal", "dataset_id": dataset_id}
        )
    elif intent == "causal_variable":
        refs.append(
            EvidenceReference(
                module="Causal Compatibility Check",
                title="Causal Discovery Unavailable",
                evidence_level="Not Applicable",
                detail=(causal.get("limitations") or ["Not supported for this dataset."])[0],
            )
        )

    if intent in {"fault_associations", "causal_variable"} and diagnosis.get("summary"):
        refs.append(
            EvidenceReference(
                module="Fault Diagnosis",
                title=diagnosis["summary"].get("method", "Fault Diagnosis"),
                evidence_level="Group Shift Signature",
                detail="Multi-subsystem and fault sensor shift signatures.",
            )
        )

    if intent == "interventions":
        assess = decisions.get("intervention_assessment") or {}
        refs.append(
            EvidenceReference(
                module="Maintenance Gate",
                title="Experimental Evidence Requirement",
                evidence_level="Controlled Validation Required",
                detail=assess.get("explanation", ""),
            )
        )

    if intent == "robustness" and promotion:
        refs.append(
            EvidenceReference(
                module="Noise & Stress Benchmarks",
                title=f"Model Policy: {promotion.get('decision')}",
                evidence_level="Stress Test Result",
                detail=promotion.get("rationale", ""),
            )
        )

    analysis_links.extend(
        [
            {"label": "Machine Monitoring", "view": "monitoring", "dataset_id": dataset_id},
            {"label": "Prediction & SHAP", "view": "prediction", "dataset_id": dataset_id},
        ]
    )
    if intent == "what_if":
        analysis_links.append({"label": "What-If Simulator", "view": "whatif", "dataset_id": dataset_id})
    elif intent == "interventions":
        analysis_links.append({"label": "Interventions Gate", "view": "decisions", "dataset_id": dataset_id})
    elif intent == "robustness":
        analysis_links.append({"label": "Stress & Benchmarks", "view": "benchmarking", "dataset_id": dataset_id})

    limitations.extend(causal.get("limitations", []))
    return refs, graph_links, analysis_links, list(dict.fromkeys(limitations))


def _deterministic_fallback_answer(
    question: str,
    intent: str,
    evidence: dict[str, Any],
) -> str:
    """Sensor-aware deterministic fallback when Ollama is offline or disabled."""
    q = question.lower()
    did = evidence["dataset_id"]
    origin = evidence["data_origin_type"]
    rec = evidence["inspected_record"]
    pred = evidence["failure_prediction_and_shap"]
    causal = evidence["temporal_causal_discovery"]
    sigs = evidence["fault_diagnosis"].get("fault_signatures_by_group", {})
    gate = evidence["interventions_and_timing_gate"]
    rob = evidence["benchmarking_and_robustness"]

    if intent == "interventions":
        missing = "; ".join(gate.get("missing_experimental_evidence", [])[:3])
        hints = " ".join(gate.get("observational_focus_hints", [])[:1])
        return (
            f"No automated corrective action, cost, or safe timing window can be validated for '{did}' without controlled maintenance trial records. "
            f"Missing experimental evidence: {missing}. Observational focus only: {hints}"
        )

    if intent == "limitations":
        lims = " | ".join((evidence.get("known_dataset_limitations") or [])[:4])
        return f"Verified limitations for '{did}' ({origin}): {lims}"

    if intent == "robustness":
        promo = rob.get("promotion_decision") or {}
        return (
            f"For '{did}/{evidence['active_task']}', baseline clean PR-AUC={rob.get('baseline_clean_pr_auc')} vs "
            f"sigma=0.50 PR-AUC={rob.get('baseline_sigma_050_pr_auc')}; enhanced candidate clean PR-AUC="
            f"{rob.get('enhanced_clean_pr_auc')} vs sigma=0.50 PR-AUC={rob.get('enhanced_sigma_050_pr_auc')}. "
            f"Policy: {promo.get('decision')} — {promo.get('rationale')}"
        )

    if intent == "what_if":
        return (
            f"The What-If Simulator lets you test bounded input adjustments on '{did}/{evidence['active_task']}' "
            "to inspect predictive sensitivity with extrapolation distance warnings. It shows statistical sensitivity, not proven physical intervention effects."
        )

    # Sensor-specific fallback (e.g., pressure, temperature, flow, vibration)
    if intent == "causal_variable":
        if causal.get("status") != "completed":
            reason = (causal.get("limitations") or ["Temporal causal discovery is not supported."])[0]
            return (
                f"Causal discovery is NOT supported for '{did}': {reason} "
                f"Only predictive correlations are available (top driver: "
                f"{(pred.get('local_top_drivers') or [{}])[0].get('display_name', 'N/A')})."
            )

        topic_tokens = []
        if "pressure" in q or "ps" in q:
            topic_tokens.extend(["ps1", "ps2", "ps3", "ps4", "ps5", "ps6", "xmeas_7", "xmeas_13", "pressure", "accumulator"])
        if "temp" in q or "heat" in q or "ts" in q:
            topic_tokens.extend(["ts1", "ts2", "ts3", "ts4", "ce", "cp", "xmeas_9", "xmeas_11", "xmeas_21", "temp"])
        if "flow" in q or "fs" in q:
            topic_tokens.extend(["fs1", "fs2", "xmeas_1", "xmeas_6", "flow"])

        matched_edges = [
            e for e in (causal.get("edges") or [])
            if any(tok in e["source"].lower() or tok in e["target"].lower() for tok in topic_tokens)
        ] or (causal.get("edges") or [])

        matched_sigs = []
        for grp, items in sigs.items():
            for item in items:
                if any(tok in item["channel"].lower() or tok in item["label"].lower() or tok in grp.lower() for tok in topic_tokens):
                    matched_sigs.append(f"{grp}: {item['label']} ({item['channel']}={item['fault_mean']} {item['unit']}, d={item['cohens_d']:+.2f})")

        matched_abn = [
            f"{a['label']}={a['actual_value']} {a['unit']} (z={a['z_score']:+.2f})"
            for a in (rec.get("top_abnormal_sensors") or [])
            if any(tok in a["channel"].lower() or tok in a["label"].lower() for tok in topic_tokens)
        ]

        edge_txt = "; ".join(
            f"{e['source']} -> {e['target']} (lag {e['lag']}, ParCorr={e['parcorr']:+.3f})"
            for e in matched_edges[:4]
        )
        parts = []
        if matched_abn:
            parts.append(f"In sample {rec.get('record_id')}, matching live readings: {', '.join(matched_abn[:3])}.")
        if matched_sigs:
            parts.append(f"Diagnostic shifts: {'; '.join(matched_sigs[:3])}.")
        if edge_txt:
            parts.append(f"Candidate temporal links: {edge_txt}.")
        parts.append("Note: Observational evidence only — requires physical validation before maintenance action.")
        return " ".join(parts)

    # Risk/status or general summary
    abn_txt = ", ".join(
        f"{s['label']}={s['actual_value']} {s['unit']} (z={s['z_score']:+.2f})"
        for s in (rec.get("top_abnormal_sensors") or [])[:3]
    )
    prob = pred.get("predicted_probability")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "N/A"
    return (
        f"Record {rec.get('record_id')} in '{did}' ({origin}) is '{rec.get('status')}' "
        f"(anomaly index={rec.get('anomaly_index')}). Top deviations: {abn_txt or 'none'}. "
        f"Predicted '{evidence['active_task']}' risk is {prob_str} (predictive correlation)."
    )


def _format_evidence_brief(ev: dict[str, Any]) -> str:
    """Render the verified evidence packet as a compact engineering brief."""
    rec = ev["inspected_record"]
    pred = ev["failure_prediction_and_shap"]
    diag = ev["fault_diagnosis"]
    causal = ev["temporal_causal_discovery"]
    gate = ev["interventions_and_timing_gate"]
    rob = ev["benchmarking_and_robustness"]
    promo = rob.get("promotion_decision") or {}

    lines: list[str] = [
        f"Dataset: {ev['dataset_id']} ({ev.get('dataset_name') or ev['dataset_id']}) | Origin: {ev['data_origin_type']} | Task: {ev.get('active_task')}",
        f"Inspected Record: {rec.get('record_id')} | Status: {rec.get('status')} | Anomaly Index: {rec.get('anomaly_index')} | Baseline: {rec.get('baseline_reference')}",
    ]

    abn = rec.get("top_abnormal_sensors") or []
    if abn:
        lines.append(
            "Observed Abnormal Sensors: "
            + "; ".join(
                f"{s.get('channel')} {s.get('label')}={s.get('actual_value')} {s.get('unit')} "
                f"(baseline_median={s.get('baseline_median', s.get('baseline_mean'))}, z={(s.get('z_score') or 0.0):+.2f})"
                for s in abn
            )
        )
    else:
        lines.append("Observed Abnormal Sensors: none outside normal baseline.")

    prim = rec.get("primary_readings") or {}
    if isinstance(prim, dict) and prim:
        lines.append(
            "Key Current Readings: "
            + "; ".join(
                f"{v.get('label') or k}={v.get('value')} {v.get('unit')} (baseline_median={v.get('baseline_median')}, z={(v.get('z_score') or 0.0):+.2f}, {v.get('severity')})"
                if isinstance(v, dict)
                else f"{k}={v}"
                for k, v in list(prim.items())[:12]
            )
        )

    prob = pred.get("predicted_probability")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "N/A"
    drivers = ", ".join(
        f"{d.get('display_name') or d.get('feature')}={d.get('raw_value')} {d.get('unit')} "
        f"(SHAP={d.get('attribution')}, {d.get('direction')})"
        for d in (pred.get("local_top_drivers") or [])[:5]
    )
    lines.append(
        f"Failure Prediction (statistical correlation only): model={pred.get('model_name')}, risk={prob_str} ({pred.get('risk_label')}), top local drivers=[{drivers}]"
    )

    sigs = diag.get("fault_signatures_by_group") or {}
    if sigs:
        lines.append("Fault Group Sensor Shifts (statistical group shifts):")
        for grp, items in list(sigs.items())[:5]:
            fmt = "; ".join(
                f"{x['channel']} ({x['label']}): baseline={x['baseline_mean']} -> fault={x['fault_mean']} {x['unit']} (d={x['cohens_d']:+.2f})"
                for x in items[:4]
            )
            lines.append(f"  - {grp}: {fmt}")

    if causal.get("status") == "completed" and causal.get("edges"):
        edges_fmt = "; ".join(
            f"{e['source']} -> {e['target']} (lag {e['lag']}, ParCorr={e['parcorr']:+.3f}, FDR q={e['fdr_q']})"
            for e in (causal.get("edges") or [])[:12]
        )
        lines.append(
            f"Candidate Temporal Causal Graph (observational candidates requiring validation): regime='{causal.get('regime')}'; edges=[{edges_fmt}]"
        )
        if causal.get("suspected_pathways"):
            lines.append("Suspected Pathways: " + " | ".join(str(p) for p in causal["suspected_pathways"][:4]))
    else:
        lim = "; ".join(causal.get("limitations") or ["Temporal causal discovery unavailable."])
        lines.append(f"Temporal Causal Discovery: blocked/unavailable ({lim})")

    lines.append(
        f"Maintenance Intervention Status: status={gate.get('assessment_status')}, "
        f"missing_controlled_records={gate.get('missing_experimental_evidence')}, observational_focus={gate.get('observational_focus_hints')}"
    )
    dropout = ", ".join(
        f"{d.get('dropped_group') or d.get('channel') or d.get('feature')}: pr_auc_drop={d.get('pr_auc_drop', d.get('delta_pr_auc'))}"
        for d in (rob.get("sensor_dropout_impact") or [])[:4]
    )
    lines.append(
        f"Noise & Sensor-Dropout Benchmarks: promotion={promo.get('decision')} ({promo.get('rationale')}); "
        f"baseline PR-AUC clean={rob.get('baseline_clean_pr_auc')} / sigma=0.50:{rob.get('baseline_sigma_050_pr_auc')}; "
        f"enhanced PR-AUC clean={rob.get('enhanced_clean_pr_auc')} / sigma=0.50:{rob.get('enhanced_sigma_050_pr_auc')}"
        + (f"; dropout=[{dropout}]" if dropout else "")
    )
    if ev.get("known_dataset_limitations"):
        lines.append("Dataset Limitations: " + "; ".join(str(x) for x in ev["known_dataset_limitations"][:4]))
    return "\n".join(lines)


class IndustrialAssistant:
    """Ollama-grounded conversational assistant with automatic deterministic fallback."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        default_model: str = DEFAULT_OLLAMA_MODEL,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.default_model = default_model

    def _build_messages(
        self,
        question: str,
        evidence_packet: dict[str, Any],
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        brief = _format_evidence_brief(evidence_packet)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "system",
                "content": "Verified Engineering Telemetry & Analysis Brief:\n" + brief,
            },
        ]
        if history:
            for turn in history[-6:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content[:1000]})
        messages.append({"role": "user", "content": question})
        return messages

    def _call_ollama(
        self,
        question: str,
        evidence_packet: dict[str, Any],
        model_name: str,
        history: list[dict[str, str]] | None = None,
    ) -> str | None:
        messages = self._build_messages(question, evidence_packet, history=history)
        try:
            resp = requests.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.15,
                        "num_predict": 460,
                    },
                },
                timeout=120,
            )
            if resp.status_code != 200:
                return None
            content = (resp.json().get("message") or {}).get("content", "").strip()
            return content or None
        except requests.RequestException:
            return None

    def stream_answer(
        self,
        question: str,
        context: dict[str, Any],
        *,
        model_name: str | None = None,
        history: list[dict[str, str]] | None = None,
        use_ollama: bool = True,
    ):
        """Yield structured meta/token/final stream events while preserving numeric grounding guards."""
        intent = _classify_intent(question)
        evidence_packet = _build_verified_evidence_packet(context)
        refs, graph_links, analysis_links, limitations = _collect_references_and_links(
            intent=intent, question=question, context=context
        )

        yield {
            "type": "meta",
            "dataset_id": context["dataset_id"],
            "data_origin_type": context["data_origin_type"],
            "question": question,
            "intent": intent,
            "evidence_references": [asdict(r) for r in refs],
            "graph_links": graph_links,
            "analysis_links": analysis_links,
            "limitations": limitations,
            "suggested_questions": list(SUGGESTED_QUESTIONS),
        }

        answer_text: str | None = None
        backend_used = "deterministic_fallback"
        used_model = "deterministic"
        grounding_res: dict[str, Any] = {}
        rejected_claims: list[str] = []
        guard_triggered = False

        if use_ollama:
            status = list_ollama_models(self.ollama_url)
            candidates = select_ollama_candidates(
                status,
                requested_model=model_name,
                default_model=self.default_model,
                prefer_fast_for_json=False,
            )
            messages = self._build_messages(question, evidence_packet, history=history)
            for chosen_model in candidates[:3]:
                chunks: list[str] = []
                stream_ok = False
                try:
                    with requests.post(
                        f"{self.ollama_url}/api/chat",
                        json={
                            "model": chosen_model,
                            "messages": messages,
                            "stream": True,
                            "options": {"temperature": 0.15, "num_predict": 460},
                        },
                        stream=True,
                        timeout=(3.0, 28.0),
                    ) as resp:
                        if resp.status_code != 200:
                            continue
                        for line in resp.iter_lines(decode_unicode=True):
                            if not line:
                                continue
                            try:
                                evt = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            delta = (evt.get("message") or {}).get("content") or ""
                            if delta:
                                chunks.append(delta)
                                yield {"type": "token", "delta": delta, "model": chosen_model}
                            if evt.get("done"):
                                stream_ok = True
                                break
                        if not stream_ok and chunks:
                            stream_ok = True
                except requests.RequestException:
                    # Retry next model if timeout occurred before streaming meaningful output
                    continue

                raw_full = "".join(chunks).strip()
                if not stream_ok or not raw_full:
                    continue
                chk = verify_narrative_grounding(raw_full, evidence_packet)
                if chk["ungrounded_count"] > 0 or chk["unverified_sensor_count"] > 0:
                    guard_triggered = True
                    rejected_claims.extend(
                        [u["token"] for u in chk.get("ungrounded_numbers", [])]
                        + list(chk.get("unverified_sensors", []))
                    )
                    continue
                answer_text = raw_full
                backend_used = f"ollama:{chosen_model}"
                used_model = chosen_model
                grounding_res = chk
                break

        replace_answer = False
        if not answer_text:
            answer_text = _deterministic_fallback_answer(
                question=question,
                intent=intent,
                evidence=evidence_packet,
            )
            grounding_res = verify_narrative_grounding(answer_text, evidence_packet)
            if guard_triggered:
                replace_answer = True
            else:
                # Stream verified fallback concisely in word chunks so live streaming UX stays uniform
                words = answer_text.split(" ")
                step_size = max(3, len(words) // 10)
                for i in range(0, len(words), step_size):
                    part = " ".join(words[i : i + step_size])
                    if i + step_size < len(words):
                        part += " "
                    yield {"type": "token", "delta": part, "model": "deterministic"}

        grounding_res["grounding_guard_triggered"] = guard_triggered
        if rejected_claims:
            grounding_res["rejected_claims"] = rejected_claims[:12]

        yield {
            "type": "final",
            "replace_answer": replace_answer,
            "dataset_id": context["dataset_id"],
            "data_origin_type": context["data_origin_type"],
            "question": question,
            "intent": intent,
            "backend_used": backend_used,
            "model_name": used_model,
            "answer": answer_text,
            "evidence_references": [asdict(r) for r in refs],
            "graph_links": graph_links,
            "analysis_links": analysis_links,
            "limitations": limitations,
            "suggested_questions": list(SUGGESTED_QUESTIONS),
            "grounding_check": grounding_res,
        }

    def answer(
        self,
        question: str,
        context: dict[str, Any],
        *,
        model_name: str | None = None,
        history: list[dict[str, str]] | None = None,
        use_ollama: bool = True,
    ) -> AssistantResponse:
        """Answer using local Ollama grounded in verified module outputs."""
        intent = _classify_intent(question)
        evidence_packet = _build_verified_evidence_packet(context)
        refs, graph_links, analysis_links, limitations = _collect_references_and_links(
            intent=intent, question=question, context=context
        )

        answer_text: str | None = None
        backend_used = "deterministic_fallback"
        used_model = "deterministic"
        grounding_res: dict[str, Any] = {}
        rejected_claims: list[str] = []
        guard_triggered = False

        if use_ollama:
            status = list_ollama_models(self.ollama_url)
            candidates = select_ollama_candidates(
                status,
                requested_model=model_name,
                default_model=self.default_model,
                prefer_fast_for_json=False,
            )
            for idx, chosen_model in enumerate(candidates[:3]):
                candidate_answer = self._call_ollama(
                    question=question,
                    evidence_packet=evidence_packet,
                    model_name=chosen_model,
                    history=history,
                )
                if not candidate_answer:
                    continue
                chk = verify_narrative_grounding(candidate_answer, evidence_packet)
                if chk["ungrounded_count"] > 0 or chk["unverified_sensor_count"] > 0:
                    guard_triggered = True
                    rejected_claims.extend(
                        [u["token"] for u in chk.get("ungrounded_numbers", [])]
                        + list(chk.get("unverified_sensors", []))
                    )
                    continue
                answer_text = candidate_answer
                backend_used = f"ollama:{chosen_model}"
                used_model = chosen_model
                grounding_res = chk
                break

        if not answer_text:
            answer_text = _deterministic_fallback_answer(
                question=question,
                intent=intent,
                evidence=evidence_packet,
            )
            grounding_res = verify_narrative_grounding(answer_text, evidence_packet)

        grounding_res["grounding_guard_triggered"] = guard_triggered
        if rejected_claims:
            grounding_res["rejected_claims"] = rejected_claims[:12]

        return AssistantResponse(
            dataset_id=context["dataset_id"],
            data_origin_type=context["data_origin_type"],
            question=question,
            intent=intent,
            backend_used=backend_used,
            model_name=used_model,
            answer=answer_text,
            evidence_references=refs,
            graph_links=graph_links,
            analysis_links=analysis_links,
            limitations=limitations,
            suggested_questions=list(SUGGESTED_QUESTIONS),
            grounding_check=grounding_res,
        )
