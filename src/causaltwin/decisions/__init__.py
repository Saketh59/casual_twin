"""Modules 8-11: Model-Based What-If Explorer & Gated Intervention Support."""

from .interventions import (
    DecisionSupportBundle,
    InterventionAssessmentReport,
    InterventionTimingReport,
    SideEffectReport,
    build_decision_support_bundle,
)
from .what_if import (
    WhatIfAdjustmentResult,
    WhatIfControlSpec,
    WhatIfSimulator,
)

__all__ = [
    "DecisionSupportBundle",
    "InterventionAssessmentReport",
    "InterventionTimingReport",
    "SideEffectReport",
    "WhatIfAdjustmentResult",
    "WhatIfControlSpec",
    "WhatIfSimulator",
    "build_decision_support_bundle",
]
