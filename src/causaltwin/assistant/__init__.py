"""Module 13 (Master Prompt): Grounded Industrial AI Assistant."""

from .engine import (
    AssistantResponse,
    EvidenceReference,
    IndustrialAssistant,
    list_ollama_models,
)
from .grounding import (
    compare_shap_and_pcmci,
    select_ollama_candidates,
    verify_narrative_grounding,
)

__all__ = [
    "AssistantResponse",
    "EvidenceReference",
    "IndustrialAssistant",
    "compare_shap_and_pcmci",
    "list_ollama_models",
    "select_ollama_candidates",
    "verify_narrative_grounding",
]
