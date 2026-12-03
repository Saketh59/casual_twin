"""Module 7: SHAP-Based Explainable AI (Global & Local Prediction Explanations).

Translates trained predictive pipelines into transparent global feature
importances and local per-record risk drivers, strictly distinguishing
Level 1 predictive model reliance from validated causal effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from causaltwin.monitoring import get_sensor_catalog
from causaltwin.prediction import LeakageFreeSplit, TrainedPredictor


EVIDENCE_LEVEL_NOTE = (
    "Level 1 — Predictive Model Attribution (shows which inputs the ML model "
    "relied on; does NOT by itself establish causal effect)."
)


@dataclass(frozen=True)
class FeatureAttribution:
    """Importance or local SHAP contribution of one feature."""

    feature: str
    display_name: str
    unit: str
    raw_value: Any
    attribution: float
    direction: str


@dataclass(frozen=True)
class GlobalImportanceSummary:
    """Global mean |SHAP| feature importance summary across holdout samples."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    model_name: str
    sample_count: int
    evidence_level: str
    top_features: list[FeatureAttribution]


@dataclass(frozen=True)
class LocalPredictionExplanation:
    """Plain-language local explanation for one predicted observation."""

    dataset_id: str
    data_origin_type: str
    task_name: str
    model_name: str
    predicted_probability: float
    risk_label: str
    base_value: float
    evidence_level: str
    plain_language_summary: str
    top_drivers: list[FeatureAttribution]


def _human_feature_meta(dataset_id: str, feature_name: str) -> tuple[str, str]:
    """Map transformed column names back to readable names and physical units."""
    clean = feature_name
    if clean.startswith("num__"):
        clean = clean[5:]
    elif clean.startswith("cat__"):
        clean = clean[5:]

    catalog = get_sensor_catalog(dataset_id)
    if clean in catalog:
        return catalog[clean].label, catalog[clean].unit

    if dataset_id == "uci_hydraulic_447" and "_" in clean:
        base, stat = clean.rsplit("_", 1)
        mean_key = f"{base}_mean"
        if mean_key in catalog:
            base_label = catalog[mean_key].label
            return f"{base_label} [{stat}]", catalog[mean_key].unit

    if clean.startswith("Type_"):
        return f"Product Quality Variant ({clean.split('_', 1)[1]})", "category"

    return clean, ""


def _risk_tier_from_prob(prob: float) -> str:
    if prob < 0.20:
        return "Healthy"
    if prob < 0.50:
        return "Attention Required"
    if prob < 0.80:
        return "High Risk"
    return "Critical"


class PredictorExplainer:
    """SHAP explainer wrapping a Module 4 TrainedPredictor."""

    def __init__(
        self,
        predictor: TrainedPredictor,
        background_X: pd.DataFrame,
        max_background: int = 250,
    ) -> None:
        self.predictor = predictor
        self.preprocessor = predictor.pipeline.named_steps["preprocess"]
        self.classifier = predictor.pipeline.named_steps["clf"]
        self.transformed_names = list(self.preprocessor.get_feature_names_out())

        bg = background_X.iloc[: min(max_background, len(background_X))]
        self.X_bg = np.asarray(self.preprocessor.transform(bg), dtype=np.float64)

        if predictor.best_model_name in {"random_forest", "hist_gradient_boosting"}:
            self._explainer = shap.TreeExplainer(self.classifier)
        elif predictor.best_model_name == "logistic_regression":
            self._explainer = shap.LinearExplainer(self.classifier, self.X_bg)
        else:
            raise ValueError(f"Unsupported model for SHAP: {predictor.best_model_name}")

    def _compute_shap_matrix(self, X_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        X_trans = np.asarray(self.preprocessor.transform(X_df), dtype=np.float64)
        raw_vals = self._explainer.shap_values(X_trans)

        if isinstance(raw_vals, list):
            # Binary classifier list output -> class 1
            shap_mat = np.asarray(raw_vals[1], dtype=np.float64)
            expected = self._explainer.expected_value
            base_val = float(expected[1] if isinstance(expected, (list, np.ndarray)) else expected)
        else:
            arr = np.asarray(raw_vals, dtype=np.float64)
            if arr.ndim == 3:
                # Shape (n_samples, n_features, n_classes) -> class 1
                shap_mat = arr[:, :, 1]
                expected = self._explainer.expected_value
                base_val = float(expected[1] if isinstance(expected, (list, np.ndarray)) else expected)
            else:
                shap_mat = arr
                expected = self._explainer.expected_value
                if isinstance(expected, (list, np.ndarray)):
                    base_val = float(np.asarray(expected).ravel()[-1])
                else:
                    base_val = float(expected)

        return shap_mat, base_val

    def global_importance(
        self,
        X_eval: pd.DataFrame,
        max_samples: int = 300,
        top_k: int = 12,
    ) -> GlobalImportanceSummary:
        """Compute mean absolute SHAP importance across evaluation samples."""
        sub = X_eval.iloc[: min(max_samples, len(X_eval))]
        shap_mat, _ = self._compute_shap_matrix(sub)
        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        order = np.argsort(mean_abs)[::-1][:top_k]

        top_features: list[FeatureAttribution] = []
        for idx in order:
            raw_name = self.transformed_names[int(idx)]
            label, unit = _human_feature_meta(self.predictor.dataset_id, raw_name)
            top_features.append(
                FeatureAttribution(
                    feature=raw_name.replace("num__", "").replace("cat__", ""),
                    display_name=label,
                    unit=unit,
                    raw_value=None,
                    attribution=round(float(mean_abs[int(idx)]), 5),
                    direction="global_magnitude",
                )
            )

        return GlobalImportanceSummary(
            dataset_id=self.predictor.dataset_id,
            data_origin_type=self.predictor.data_origin_type,
            task_name=self.predictor.task_name,
            model_name=self.predictor.best_model_name,
            sample_count=len(sub),
            evidence_level=EVIDENCE_LEVEL_NOTE,
            top_features=top_features,
        )

    def explain_instance(
        self,
        X_row: pd.DataFrame,
        top_k: int = 6,
    ) -> LocalPredictionExplanation:
        """Explain a single observation's predicted failure probability."""
        if len(X_row) != 1:
            raise ValueError(f"explain_instance expects 1 row, got {len(X_row)}")

        prob = float(self.predictor.pipeline.predict_proba(X_row)[0, 1])
        shap_mat, base_val = self._compute_shap_matrix(X_row)
        contrib = shap_mat[0]
        X_trans = np.asarray(self.preprocessor.transform(X_row), dtype=np.float64)[0]

        order = np.argsort(np.abs(contrib))[::-1][:top_k]
        drivers: list[FeatureAttribution] = []
        for idx in order:
            raw_name = self.transformed_names[int(idx)]
            clean_name = raw_name.replace("num__", "").replace("cat__", "")
            label, unit = _human_feature_meta(self.predictor.dataset_id, raw_name)
            val = (
                round(float(X_row[clean_name].iloc[0]), 4)
                if clean_name in X_row.columns
                else round(float(X_trans[int(idx)]), 4)
            )
            c_val = float(contrib[int(idx)])
            drivers.append(
                FeatureAttribution(
                    feature=clean_name,
                    display_name=label,
                    unit=unit,
                    raw_value=val,
                    attribution=round(c_val, 5),
                    direction="increases_risk" if c_val >= 0 else "decreases_risk",
                )
            )

        risk_label = _risk_tier_from_prob(prob)
        top_pos = [d for d in drivers if d.attribution > 0][:3]
        if top_pos:
            driver_phrases = ", ".join(
                f"{d.display_name} ({d.raw_value}{(' ' + d.unit) if d.unit else ''})"
                for d in top_pos
            )
            summary = (
                f"Predicted {self.predictor.task_name} risk: {prob * 100:.1f}% ({risk_label}). "
                f"Primary predictive drivers: {driver_phrases}."
            )
        else:
            summary = (
                f"Predicted {self.predictor.task_name} risk: {prob * 100:.1f}% ({risk_label}). "
                "No strong risk-increasing drivers detected."
            )

        return LocalPredictionExplanation(
            dataset_id=self.predictor.dataset_id,
            data_origin_type=self.predictor.data_origin_type,
            task_name=self.predictor.task_name,
            model_name=self.predictor.best_model_name,
            predicted_probability=round(prob, 4),
            risk_label=risk_label,
            base_value=round(base_val, 5),
            evidence_level=EVIDENCE_LEVEL_NOTE,
            plain_language_summary=summary,
            top_drivers=drivers,
        )


def build_explainer_from_split(
    predictor: TrainedPredictor,
    split: LeakageFreeSplit,
) -> PredictorExplainer:
    """Convenience constructor anchoring background distribution to training split."""
    return PredictorExplainer(predictor=predictor, background_X=split.X_train)
