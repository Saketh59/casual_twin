"""Observational Lagged Structural Causal Equations (SCM) for Temporal Causal Graphs.

Fits linear lagged autoregressive structural equations over the parents discovered
by PCMCI+ without claiming experimental do-intervention validity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def fit_observational_scm(
    df_series: pd.DataFrame,
    edges: list[dict[str, Any]],
    *,
    dataset_id: str,
    context_label: str,
) -> dict[str, Any]:
    """Fit observational linear lagged structural equations for each target node."""
    if df_series.empty or not edges:
        return {
            "dataset_id": dataset_id,
            "context_label": context_label,
            "status": "unavailable",
            "equations": [],
            "scientific_note": "No discovered temporal edges available to fit structural equations.",
        }

    parents_by_target: dict[str, list[tuple[str, int, float]]] = {}
    for e in edges:
        src = str(e["source"])
        dst = str(e["target"])
        tau = int(e.get("lag_steps", 1))
        strength = float(e.get("effect_strength", 0.0))
        if src not in df_series.columns or dst not in df_series.columns or tau < 1:
            continue
        parents_by_target.setdefault(dst, []).append((src, tau, strength))

    equations: list[dict[str, Any]] = []
    for dst, parent_specs in parents_by_target.items():
        # Deduplicate (src, tau) keeping strongest edge ordering
        seen: set[tuple[str, int]] = set()
        unique_parents: list[tuple[str, int, float]] = []
        for src, tau, strength in sorted(parent_specs, key=lambda x: abs(x[2]), reverse=True):
            if (src, tau) not in seen:
                seen.add((src, tau))
                unique_parents.append((src, tau, strength))

        max_tau = max(tau for _, tau, _ in unique_parents)
        n_rows = len(df_series)
        if n_rows <= max_tau + 5:
            continue

        y_raw = pd.to_numeric(df_series[dst], errors="coerce").to_numpy(dtype=np.float64)
        cols_raw: list[np.ndarray] = []
        term_labels: list[tuple[str, int]] = []
        for src, tau, _ in unique_parents:
            s_arr = pd.to_numeric(df_series[src], errors="coerce").to_numpy(dtype=np.float64)
            shifted = s_arr[max_tau - tau : n_rows - tau]
            cols_raw.append(shifted)
            term_labels.append((src, tau))

        y_target = y_raw[max_tau:]
        X_mat = np.column_stack(cols_raw)
        valid_mask = np.isfinite(y_target) & np.all(np.isfinite(X_mat), axis=1)
        if int(valid_mask.sum()) < max(8, len(term_labels) + 3):
            continue

        yv = y_target[valid_mask]
        Xv = X_mat[valid_mask]

        # Physical scale OLS
        reg_raw = LinearRegression().fit(Xv, yv)
        y_pred = reg_raw.predict(Xv)
        r2 = float(r2_score(yv, y_pred)) if float(np.std(yv)) > 1e-9 else 0.0
        resid_std = float(np.std(yv - y_pred, ddof=1)) if len(yv) > 1 else 0.0

        # Standardized OLS (unit-variance coefficients for cross-variable comparability)
        x_mean = Xv.mean(axis=0)
        x_std = np.where(Xv.std(axis=0, ddof=0) < 1e-9, 1.0, Xv.std(axis=0, ddof=0))
        y_std = float(np.std(yv, ddof=0))
        y_std = 1.0 if y_std < 1e-9 else y_std
        Xz = (Xv - x_mean) / x_std
        yz = (yv - float(np.mean(yv))) / y_std
        reg_z = LinearRegression(fit_intercept=False).fit(Xz, yz)

        terms = []
        eq_parts = []
        for idx, (src, tau) in enumerate(term_labels):
            coef_raw = float(reg_raw.coef_[idx])
            coef_std = float(reg_z.coef_[idx])
            terms.append(
                {
                    "parent": src,
                    "lag_steps": tau,
                    "physical_coef": round(coef_raw, 4),
                    "standardized_coef": round(coef_std, 4),
                }
            )
            sign = "+" if coef_raw >= 0 else "-"
            eq_parts.append(f"{sign} {abs(coef_raw):.3f}*{src}(t-{tau})")

        intercept = float(reg_raw.intercept_)
        equation_str = f"{dst}(t) = {intercept:.3f} " + " ".join(eq_parts) + " + eps"
        equations.append(
            {
                "target": dst,
                "parent_count": len(terms),
                "sample_count": int(valid_mask.sum()),
                "r2": round(r2, 4),
                "residual_std": round(resid_std, 4),
                "intercept": round(intercept, 4),
                "equation": equation_str,
                "terms": terms,
            }
        )

    equations.sort(key=lambda eq: eq["r2"], reverse=True)
    return {
        "dataset_id": dataset_id,
        "context_label": context_label,
        "status": "completed" if equations else "unavailable",
        "equation_count": len(equations),
        "equations": equations,
        "scientific_note": (
            "Linear lagged structural equations are fit observationally over PCMCI+ candidate parents; "
            "coefficients capture temporal association, not experimentally verified do-calculus effects."
        ),
    }
