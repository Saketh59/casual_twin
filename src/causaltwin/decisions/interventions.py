"""Modules 9, 10, & 11: Scientifically Gated Intervention, Timing & Side-Effect Assessment.

Strictly enforces the Dataset-to-Feature Compatibility Matrix so CausalTwin
never fabricates intervention effectiveness, repair costs, safe intervention
windows, or operational side effects when experimental evidence is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from causaltwin.datasets import DatasetRegistry


@dataclass(frozen=True)
class InterventionAssessmentReport:
    """Module 9 output: honest intervention assessment & optimization gate."""

    dataset_id: str
    data_origin_type: str
    effectiveness_compatibility: str
    optimization_compatibility: str
    status: str
    recommended_actions: list[dict[str, Any]]
    estimated_costs_available: bool
    missing_experimental_evidence: list[str]
    diagnostic_focus_areas: list[str]
    explanation: str


@dataclass(frozen=True)
class InterventionTimingReport:
    """Module 10 output: honest intervention timing gate."""

    dataset_id: str
    data_origin_type: str
    timing_compatibility: str
    status: str
    safe_intervention_windows: None
    latest_intervention_time: None
    effectiveness_curve: None
    explanation: str
    missing_temporal_evidence: list[str]


@dataclass(frozen=True)
class SideEffectReport:
    """Module 11 output: honest intervention side-effect gate."""

    dataset_id: str
    data_origin_type: str
    side_effect_compatibility: str
    status: str
    predicted_side_effects: None
    evaluated_dimensions: list[str]
    explanation: str
    missing_interventional_evidence: list[str]


@dataclass(frozen=True)
class DecisionSupportBundle:
    """Combined Module 9-11 scientific gating payload for one dataset."""

    dataset_id: str
    data_origin_type: str
    intervention_assessment: InterventionAssessmentReport
    intervention_timing: InterventionTimingReport
    side_effect_analysis: SideEffectReport
    generated_at_utc: str
    safety_multi_objective_gate: dict[str, Any] | None = None


DIAGNOSTIC_FOCUS_HINTS: dict[str, list[str]] = {
    "uci_hydraulic_447": [
        "Observational diagnostics highlight Cooling Efficiency (CE) and Oil Temperature (TS1/TS4) for cooler degradation, System Efficiency (SE) and Flow (FS1) for pump leakage, and Pressure/Motor-Power variability for accumulator loss.",
        "Any maintenance action remains a hypothesis requiring physical inspection and controlled validation.",
    ],
    "tep_benchmark": [
        "Observational diagnostics link Fault 4 and Fault 6 to Reactor Temperature (XMEAS_9) and Cooling Water Valves (XMV_10 / XMV_11).",
        "Because TEP is a closed-loop process simulation without maintenance histories, real-plant corrective policies cannot be validated from this archive alone.",
    ],
    "ai4i_2020": [
        "Predictive feature importance highlights Torque, Rotational Speed, Tool Wear, and Temperature interactions in this synthetic benchmark.",
        "Synthetic benchmark: no real machine intervention outcomes exist.",
    ],
}


def build_decision_support_bundle(
    dataset_id: str,
    registry: DatasetRegistry | None = None,
) -> DecisionSupportBundle:
    """Evaluate Modules 9, 10, and 11 strictly from verified compatibility rules."""
    reg = registry or DatasetRegistry()
    origin_type = reg.get_origin_type(dataset_id)

    eff_compat = reg.get_compatibility(dataset_id, "intervention_effectiveness_assessment")
    opt_compat = reg.get_compatibility(dataset_id, "intervention_optimization")
    timing_compat = reg.get_compatibility(dataset_id, "intervention_timing")
    side_compat = reg.get_compatibility(dataset_id, "side_effect_analysis")

    missing_intervention_evidence = [
        "Historical maintenance work-order logs recording specific corrective actions taken.",
        "Before-and-after machine trajectories paired with treated vs. untreated control records.",
        "Verified operational cost tables (parts, labor, downtime cost per hour, energy tariff).",
        "Explicit safety and production throughput constraint specifications.",
    ]

    if opt_compat.is_available and eff_compat.is_available:
        raise NotImplementedError(
            f"Unexpected available optimizer for '{dataset_id}' without an implemented solver."
        )

    assessment = InterventionAssessmentReport(
        dataset_id=dataset_id,
        data_origin_type=origin_type,
        effectiveness_compatibility=eff_compat.status,
        optimization_compatibility=opt_compat.status,
        status="unavailable_insufficient_evidence",
        recommended_actions=[],
        estimated_costs_available=False,
        missing_experimental_evidence=missing_intervention_evidence,
        diagnostic_focus_areas=DIAGNOSTIC_FOCUS_HINTS.get(dataset_id, []),
        explanation=(
            f"Intervention optimization is '{opt_compat.status}' and effectiveness assessment "
            f"'{eff_compat.status}' for '{dataset_id}'. {eff_compat.reason} {opt_compat.reason} "
            "CausalTwin does not fabricate repair ROI, downtime savings, or risk-reduction guarantees."
        ),
    )

    if timing_compat.is_available:
        raise NotImplementedError(
            f"Unexpected available timing model for '{dataset_id}'."
        )

    timing = InterventionTimingReport(
        dataset_id=dataset_id,
        data_origin_type=origin_type,
        timing_compatibility=timing_compat.status,
        status="not_supported",
        safe_intervention_windows=None,
        latest_intervention_time=None,
        effectiveness_curve=None,
        explanation=(
            f"Intervention timing is '{timing_compat.status}' for '{dataset_id}'. "
            f"{timing_compat.reason} Safe intervention windows and effectiveness decay curves "
            "are intentionally omitted rather than invented."
        ),
        missing_temporal_evidence=[
            "Continuous wall-clock run-to-failure survival timelines.",
            "Time-stamped maintenance intervention logs showing early vs. late repair success rates.",
        ],
    )

    if side_compat.is_available:
        raise NotImplementedError(
            f"Unexpected available side-effect model for '{dataset_id}'."
        )

    side_effects = SideEffectReport(
        dataset_id=dataset_id,
        data_origin_type=origin_type,
        side_effect_compatibility=side_compat.status,
        status="not_supported",
        predicted_side_effects=None,
        evaluated_dimensions=[
            "failure_risk",
            "production_output",
            "energy_usage",
            "downtime",
            "operational_cost",
        ],
        explanation=(
            f"Intervention side-effect analysis is '{side_compat.status}' for '{dataset_id}'. "
            f"{side_compat.reason} Production, energy, downtime, and cost impacts of maintenance "
            "actions cannot be quantified without interventional records."
        ),
        missing_interventional_evidence=[
            "Controlled or logged intervention trials measuring downstream production & energy shifts.",
            "Verified asset downtime and safety incident logs linked to specific interventions.",
        ],
    )

    safety_gate = {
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
        "missing_evidence": missing_intervention_evidence,
    }

    return DecisionSupportBundle(
        dataset_id=dataset_id,
        data_origin_type=origin_type,
        intervention_assessment=assessment,
        intervention_timing=timing,
        side_effect_analysis=side_effects,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        safety_multi_objective_gate=safety_gate,
    )
