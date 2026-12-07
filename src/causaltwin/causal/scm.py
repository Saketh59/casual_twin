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
        resid = yv - y_pred
        resid_std = float(np.std(resid, ddof=1)) if len(yv) > 1 else 0.0
        y_std_raw = float(np.std(yv, ddof=1)) if len(yv) > 1 else 1.0
        y_std_raw = 1.0 if y_std_raw < 1e-9 else y_std_raw
        norm_resid_std = resid_std / y_std_raw
        r2_clamped = max(0.0, min(1.0, r2))

        sample_idx = np.linspace(0, len(yv) - 1, num=min(36, len(yv)), dtype=int)
        residual_points = [
            {
                "actual": round(float(yv[i]), 4),
                "predicted": round(float(y_pred[i]), 4),
                "residual": round(float(resid[i]), 4),
            }
            for i in sample_idx
        ]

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
                "explained_variance_pct": round(r2_clamped * 100.0, 2),
                "residual_variance_pct": round((1.0 - r2_clamped) * 100.0, 2),
                "residual_std": round(resid_std, 4),
                "normalized_residual_std": round(norm_resid_std, 4),
                "intercept": round(intercept, 4),
                "equation": equation_str,
                "terms": terms,
                "residual_points": residual_points,
            }
        )

    equations.sort(key=lambda eq: eq["r2"], reverse=True)
    return {
        "dataset_id": dataset_id,
        "context_label": context_label,
        "status": "completed" if equations else "unavailable",
        "analysis_type": "Level 2 — Observational VAR Linear Regression (Non-Interventional)",
        "equation_count": len(equations),
        "equations": equations,
        "scientific_note": (
            "Level 2 observational VAR linear regression over PCMCI+ candidate parents; "
            "R^2 and coefficients reflect historical temporal fit, not experimentally verified do-calculus effects."
        ),
    }


def simulate_observational_scm_shock(
    scm_payload: dict[str, Any],
    *,
    shock_channel: str,
    shock_sigma: float = 1.5,
    horizon_steps: int = 8,
) -> dict[str, Any]:
    """Propagate a standardized shock impulse through fitted Level 2 observational VAR equations."""
    if scm_payload.get("status") != "completed" or not scm_payload.get("equations"):
        raise ValueError("Observational SCM equations are unavailable for this dataset or regime.")
    if not np.isfinite(shock_sigma) or abs(float(shock_sigma)) > 4.0:
        raise ValueError("shock_sigma must be finite and within [-4.0, +4.0].")
    horizon = int(horizon_steps)
    if not 3 <= horizon <= 12:
        raise ValueError("horizon_steps must be between 3 and 12.")

    equations = scm_payload["equations"]
    eq_by_target = {str(eq["target"]): eq for eq in equations}
    all_nodes: list[str] = []
    for eq in equations:
        t = str(eq["target"])
        if t not in all_nodes:
            all_nodes.append(t)
        for term in eq.get("terms", []):
            p = str(term["parent"])
            if p not in all_nodes:
                all_nodes.append(p)

    if shock_channel not in all_nodes:
        raise ValueError(f"Channel '{shock_channel}' is not part of the fitted SCM graph ({', '.join(all_nodes)}).")

    steps = list(range(horizon + 1))
    trajectory: dict[str, list[float]] = {n: [0.0] * (horizon + 1) for n in all_nodes}
    uncertainty: dict[str, list[float]] = {n: [0.0] * (horizon + 1) for n in all_nodes}
    trajectory[shock_channel][0] = float(shock_sigma)

    for t in range(1, horizon + 1):
        for target, eq in eq_by_target.items():
            delta_val = 0.0
            noise_var = 0.0
            has_active_parent = False
            for term in eq.get("terms", []):
                p = str(term["parent"])
                tau = int(term.get("lag_steps", 1))
                coef_std = float(term.get("standardized_coef", 0.0))
                if t - tau >= 0:
                    prev_p = trajectory[p][t - tau]
                    if abs(prev_p) > 1e-9 or uncertainty[p][t - tau] > 1e-9:
                        has_active_parent = True
                    delta_val += coef_std * prev_p
                    noise_var += (coef_std * uncertainty[p][t - tau]) ** 2
            trajectory[target][t] = round(float(np.clip(delta_val, -12.0, 12.0)), 4)
            if has_active_parent:
                n_std = float(eq.get("normalized_residual_std") or max(0.1, 1.0 - max(0.0, float(eq.get("r2") or 0.0))))
                uncertainty[target][t] = round(float(np.sqrt(noise_var + (n_std * 0.35) ** 2)), 4)

    node_impacts: list[dict[str, Any]] = []
    active_series: dict[str, list[float]] = {}
    active_bands: dict[str, list[float]] = {}
    for n in all_nodes:
        vals = trajectory[n]
        peak_idx = int(np.argmax(np.abs(vals)))
        peak_val = float(vals[peak_idx])
        if n == shock_channel or abs(peak_val) >= 0.005:
            active_series[n] = vals
            active_bands[n] = uncertainty[n]
            eq = eq_by_target.get(n)
            node_impacts.append(
                {
                    "channel": n,
                    "role": "Impulse Origin" if n == shock_channel else "Downstream VAR Response",
                    "peak_delta_sigma": round(peak_val, 4),
                    "peak_step": peak_idx,
                    "final_delta_sigma": round(float(vals[-1]), 4),
                    "direction": "increases" if peak_val >= 0 else "decreases",
                    "r2": eq["r2"] if eq else None,
                    "normalized_residual_std": eq.get("normalized_residual_std") if eq else None,
                }
            )

    node_impacts.sort(key=lambda x: (0 if x["channel"] == shock_channel else 1, -abs(x["peak_delta_sigma"])))
    return {
        "analysis_type": "Level 2 — Observational VAR Linear Shock Propagation (Not Proven Do-Intervention)",
        "shock_channel": shock_channel,
        "shock_sigma": round(float(shock_sigma), 3),
        "horizon_steps": horizon,
        "available_shock_channels": sorted({str(t["parent"]) for eq in equations for t in eq.get("terms", [])}) or all_nodes,
        "steps": steps,
        "series": active_series,
        "residual_band_series": active_bands,
        "node_impacts": node_impacts,
        "requires_experimental_validation": True,
        "scientific_note": (
            "Applies fitted Level 2 observational VAR lagged regression weights to explore temporal co-movement; "
            "this is NOT a validated physical intervention (Level 3) or replacement for empirical What-If bounds."
        ),
    }
