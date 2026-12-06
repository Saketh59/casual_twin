"""Module 6: Temporal Causal Discovery Engine (PCMCI+ & Granger Cross-Check).

Constructs Level 2 candidate temporal causal graphs exclusively when the
DatasetRegistry confirms temporal causal discovery is at least partially
supported. Explicitly refuses causal graph generation for AI4I 2020 and
enforces closed-loop / periodic-cycle assumptions on TEP and Hydraulic 447.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from causaltwin.datasets import DatasetBundle, DatasetRegistry, load_hydraulic_cycle_1hz
from causaltwin.monitoring import get_sensor_catalog


LEVEL_2_LABEL = "Level 2 — Candidate Temporal Causal Relationship"

TEP_CAUSAL_VARS = [
    "XMEAS_1",
    "XMEAS_6",
    "XMEAS_7",
    "XMEAS_8",
    "XMEAS_9",
    "XMEAS_11",
    "XMEAS_13",
    "XMEAS_20",
    "XMEAS_21",
    "XMV_10",
    "XMV_11",
]

HYDRAULIC_CAUSAL_VARS = (
    "PS1",
    "PS5",
    "EPS1",
    "FS1",
    "TS1",
    "TS2",
    "VS1",
    "CE",
    "SE",
)


@dataclass(frozen=True)
class CausalNode:
    """Graph node representing an authentic physical/process variable."""

    id: str
    label: str
    unit: str
    category: str
    role: str
    mean_value: float
    std_value: float


@dataclass(frozen=True)
class CausalEdge:
    """Directed candidate lagged relationship discovered by PCMCI+."""

    id: str
    source: str
    target: str
    lag_steps: int
    lag_seconds: float
    lag_label: str
    effect_strength: float
    p_value: float
    q_value: float
    granger_f_stat: float | None
    granger_p_value: float | None
    confidence_tier: str
    evidence_level: str
    explanation: str


@dataclass
class CausalDiscoveryResult:
    """Complete Module 6 output for API and Cytoscape.js consumption."""

    dataset_id: str
    data_origin_type: str
    compatibility_status: str
    status: str
    method: str
    regime_description: str
    sampling_interval_seconds: float | None
    max_lag_steps: int
    sample_count: int
    evidence_level: str
    stationarity_transform: str
    assumptions: list[str]
    limitations: list[str]
    nodes: list[CausalNode]
    edges: list[CausalEdge]
    suspected_pathways: list[dict[str, Any]]
    generated_at_utc: str


def _confidence_tier(q_val: float, granger_p: float | None) -> str:
    if q_val < 0.001 and (granger_p is not None and granger_p < 0.01):
        return "High"
    if q_val < 0.01:
        return "Moderate"
    return "Tentative"


def _format_lag(lag_steps: int, interval_seconds: float) -> str:
    total_sec = lag_steps * interval_seconds
    if total_sec >= 60.0 and total_sec % 60.0 == 0:
        return f"{int(total_sec // 60)} min"
    return f"{int(total_sec)} s"


def _build_suspected_pathways(
    edges: list[CausalEdge],
    target_nodes: list[str],
    max_paths: int = 6,
) -> list[dict[str, Any]]:
    """Trace 1-hop and 2-hop candidate causal paths ending at key risk variables."""
    by_target: dict[str, list[CausalEdge]] = {}
    for e in edges:
        by_target.setdefault(e.target, []).append(e)

    pathways: list[dict[str, Any]] = []
    for target in target_nodes:
        incoming = sorted(
            by_target.get(target, []),
            key=lambda x: abs(x.effect_strength),
            reverse=True,
        )
        for edge_to_target in incoming[:3]:
            upstream = sorted(
                by_target.get(edge_to_target.source, []),
                key=lambda x: abs(x.effect_strength),
                reverse=True,
            )
            upstream = [u for u in upstream if u.source != target]
            if upstream:
                first = upstream[0]
                pathways.append(
                    {
                        "target": target,
                        "nodes": [first.source, edge_to_target.source, target],
                        "edge_ids": [first.id, edge_to_target.id],
                        "total_lag_seconds": first.lag_seconds + edge_to_target.lag_seconds,
                        "min_strength": round(
                            min(abs(first.effect_strength), abs(edge_to_target.effect_strength)),
                            3,
                        ),
                        "evidence_level": LEVEL_2_LABEL,
                    }
                )
            else:
                pathways.append(
                    {
                        "target": target,
                        "nodes": [edge_to_target.source, target],
                        "edge_ids": [edge_to_target.id],
                        "total_lag_seconds": edge_to_target.lag_seconds,
                        "min_strength": round(abs(edge_to_target.effect_strength), 3),
                        "evidence_level": LEVEL_2_LABEL,
                    }
                )
            if len(pathways) >= max_paths:
                return pathways
    return pathways


def _safe_granger_at_lag(
    series_src: np.ndarray,
    series_dst: np.ndarray,
    lag: int,
) -> tuple[float | None, float | None]:
    """Run bivariate Granger F-test at the specified lag with safety guards."""
    if len(series_dst) <= lag * 3 + 10:
        return None, None
    if np.std(series_src) < 1e-10 or np.std(series_dst) < 1e-10:
        return None, None
    pair = np.column_stack([series_dst, series_src])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = grangercausalitytests(pair, maxlag=[lag])
        f_stat, p_val, _, _ = res[lag][0]["ssr_ftest"]
        return round(float(f_stat), 3), round(float(p_val), 6)
    except (ValueError, np.linalg.LinAlgError):
        return None, None


def _needs_differencing(matrix: np.ndarray) -> bool:
    """Use ADF unit-root test to check if >30% of channels are non-stationary."""
    non_stat = 0
    tested = 0
    for col_idx in range(matrix.shape[1]):
        col = matrix[:, col_idx]
        if np.std(col) < 1e-10:
            continue
        tested += 1
        try:
            p_val = float(adfuller(col, autolag="AIC", result_object=False)[1])
            if p_val > 0.05:
                non_stat += 1
        except Exception:
            continue
    return tested > 0 and (non_stat / tested) > 0.30


def discover_tep_causal_graph(
    bundle: DatasetBundle,
    fault_id: int = 4,
    split: str = "test",
    active_only: bool = True,
    tau_max: int = 3,
    pc_alpha: float = 0.05,
    fdr_alpha: float = 0.05,
    registry: DatasetRegistry | None = None,
) -> CausalDiscoveryResult:
    """Discover Level 2 candidate temporal causal graph for a TEP regime."""
    reg = registry or DatasetRegistry()
    compat = reg.get_compatibility("tep_benchmark", "temporal_causal_discovery")
    if bundle.dataset_id != "tep_benchmark":
        raise ValueError("Expected tep_benchmark bundle.")

    df = bundle.df
    sub = df[(df["split"] == split) & (df["fault_id"] == fault_id)]
    if active_only and fault_id > 0 and split == "test":
        # Skip initial 5 steps of step jump transient to reduce non-stationary step spike
        sub = sub[sub["sample_idx"] > 165]
    if sub.empty:
        raise ValueError(f"No TEP data found for split={split}, fault_id={fault_id}")

    var_names = list(TEP_CAUSAL_VARS)
    raw_mat = sub[var_names].to_numpy(dtype=np.float64)
    if _needs_differencing(raw_mat):
        proc_mat = np.diff(raw_mat, axis=0)
        transform_name = "first_difference_adf_triggered"
    else:
        proc_mat = (raw_mat - raw_mat.mean(axis=0)) / np.maximum(raw_mat.std(axis=0, ddof=1), 1e-9)
        transform_name = "standardized_levels_stationary"

    tg_df = pp.DataFrame(proc_mat, var_names=var_names)
    pcmci = PCMCI(dataframe=tg_df, cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=1, tau_max=tau_max, pc_alpha=pc_alpha)

    graph = res["graph"]
    val_matrix = res["val_matrix"]
    p_matrix = res["p_matrix"]

    candidates: list[tuple[int, int, int, float, float]] = []
    for i in range(len(var_names)):
        for j in range(len(var_names)):
            if i == j:
                continue
            for tau in range(1, tau_max + 1):
                if graph[i, j, tau] == "-->":
                    candidates.append(
                        (i, j, tau, float(val_matrix[i, j, tau]), float(p_matrix[i, j, tau]))
                    )

    edges: list[CausalEdge] = []
    if candidates:
        p_vals = np.array([c[4] for c in candidates], dtype=np.float64)
        rejected, q_vals = fdrcorrection(p_vals, alpha=fdr_alpha, method="indep")
        catalog = get_sensor_catalog("tep_benchmark")

        for (i, j, tau, strength, p_val), is_sig, q_val in zip(candidates, rejected, q_vals):
            if not is_sig:
                continue
            src = var_names[i]
            dst = var_names[j]
            g_f, g_p = _safe_granger_at_lag(proc_mat[:, i], proc_mat[:, j], tau)
            lag_sec = float(tau * 180.0)
            lag_lbl = _format_lag(tau, 180.0)
            src_label = catalog[src].label if src in catalog else src
            dst_label = catalog[dst].label if dst in catalog else dst
            edges.append(
                CausalEdge(
                    id=f"{src}__{dst}__lag{tau}",
                    source=src,
                    target=dst,
                    lag_steps=tau,
                    lag_seconds=lag_sec,
                    lag_label=lag_lbl,
                    effect_strength=round(strength, 4),
                    p_value=round(p_val, 6),
                    q_value=round(float(q_val), 6),
                    granger_f_stat=g_f,
                    granger_p_value=g_p,
                    confidence_tier=_confidence_tier(float(q_val), g_p),
                    evidence_level=LEVEL_2_LABEL,
                    explanation=(
                        f"Changes in {src_label} ({src}) precede changes in {dst_label} ({dst}) "
                        f"by {lag_lbl} (ParCorr={strength:+.3f}, FDR q={float(q_val):.4g})."
                    ),
                )
            )

    edges.sort(key=lambda e: abs(e.effect_strength), reverse=True)
    catalog = get_sensor_catalog("tep_benchmark")
    nodes: list[CausalNode] = []
    for idx, var in enumerate(var_names):
        meta = catalog.get(var)
        nodes.append(
            CausalNode(
                id=var,
                label=meta.label if meta else var,
                unit=meta.unit if meta else "",
                category=meta.category if meta else "Process",
                role="control_valve" if var.startswith("XMV_") else "process_sensor",
                mean_value=round(float(raw_mat[:, idx].mean()), 3),
                std_value=round(float(raw_mat[:, idx].std(ddof=1)), 3),
            )
        )

    pathways = _build_suspected_pathways(edges, target_nodes=["XMEAS_9", "XMEAS_7", "XMEAS_11"])

    return CausalDiscoveryResult(
        dataset_id="tep_benchmark",
        data_origin_type=bundle.data_origin_type,
        compatibility_status=compat.status,
        status="completed",
        method="Tigramite PCMCI+ (ParCorr) + Benjamini-Hochberg FDR + Granger Cross-Check",
        regime_description=f"TEP {split} split, Fault {fault_id} ({'active window' if active_only and fault_id > 0 else 'full trajectory'})",
        sampling_interval_seconds=180.0,
        max_lag_steps=tau_max,
        sample_count=int(len(proc_mat)),
        evidence_level=LEVEL_2_LABEL,
        stationarity_transform=transform_name,
        assumptions=[
            "Causal sufficiency restricted to the 11 monitored reactor/separator/cooling channels.",
            "Linear partial correlations (ParCorr) capture dominant lagged couplings at 3-9 min delays.",
            f"Stationarity handled via '{transform_name}' after ADF testing.",
        ],
        limitations=[
            "Process simulation benchmark (not real physical factory logs).",
            "Closed-loop PID controllers couple XMV valves and XMEAS sensors bidirectionally.",
            "Discovered edges are Level 2 observational candidates, NOT experimentally validated interventions.",
        ],
        nodes=nodes,
        edges=edges,
        suspected_pathways=pathways,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def discover_hydraulic_causal_graph(
    bundle: DatasetBundle,
    regime: str = "cooler_degraded",
    max_cycles: int = 24,
    tau_max: int = 3,
    pc_alpha: float = 0.05,
    fdr_alpha: float = 0.05,
    registry: DatasetRegistry | None = None,
) -> CausalDiscoveryResult:
    """Discover Level 2 within-cycle (1 Hz) causal graph on de-seasonalized residuals.

    Strictly operates within 60-second working cycles after subtracting the
    empirical mean 60-second profile of optimal steady-state cycles, avoiding
    confounding from the repeating cycle schedule and never running across
    programmed factorial cycle_id blocks.
    """
    reg = registry or DatasetRegistry()
    compat = reg.get_compatibility("uci_hydraulic_447", "temporal_causal_discovery")
    if bundle.dataset_id != "uci_hydraulic_447":
        raise ValueError("Expected uci_hydraulic_447 bundle.")

    df = bundle.df
    sensors = list(HYDRAULIC_CAUSAL_VARS)

    opt_ids = df[
        (df["cooler_condition"] == 100)
        & (df["valve_condition"] == 100)
        & (df["pump_leakage"] == 0)
        & (df["accumulator_bar"] == 130)
        & (df["stable_flag"] == 0)
    ]["cycle_id"].tolist()
    opt_curves = np.stack(
        [load_hydraulic_cycle_1hz(cid, sensors=sensors)[sensors].to_numpy() for cid in opt_ids]
    )
    baseline_profile = opt_curves.mean(axis=0)  # shape (60, n_sensors)

    if regime == "cooler_degraded":
        mask = (df["cooler_condition"] == 3) & (df["stable_flag"] == 0)
        regime_desc = "Steady-state cycles with severe cooler degradation (cooler_condition=3, stable_flag=0)"
    elif regime == "pump_leakage":
        mask = (df["pump_leakage"] == 2) & (df["stable_flag"] == 0)
        regime_desc = "Steady-state cycles with severe pump leakage (pump_leakage=2, stable_flag=0)"
    elif regime == "accumulator_degraded":
        mask = (df["accumulator_bar"] == 90) & (df["stable_flag"] == 0)
        regime_desc = "Steady-state cycles with severe accumulator pressure loss (accumulator_bar=90, stable_flag=0)"
    elif regime == "all_steady":
        mask = df["stable_flag"] == 0
        regime_desc = "Representative steady-state cycles across conditions (stable_flag=0)"
    else:
        raise ValueError(f"Unknown hydraulic regime '{regime}'.")

    candidate_ids = df.loc[mask, "cycle_id"].tolist()
    if len(candidate_ids) > max_cycles:
        # Spread evenly across matching cycles rather than taking only one condition block
        step_idx = np.linspace(0, len(candidate_ids) - 1, num=max_cycles, dtype=int)
        selected_ids = [candidate_ids[int(k)] for k in step_idx]
    else:
        selected_ids = candidate_ids

    raw_episodes = [
        load_hydraulic_cycle_1hz(cid, sensors=sensors)[sensors].to_numpy()
        for cid in selected_ids
    ]
    residual_dict = {
        idx: ep - baseline_profile
        for idx, ep in enumerate(raw_episodes)
    }

    tg_df = pp.DataFrame(residual_dict, analysis_mode="multiple", var_names=sensors)
    pcmci = PCMCI(dataframe=tg_df, cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=1, tau_max=tau_max, pc_alpha=pc_alpha)

    graph = res["graph"]
    val_matrix = res["val_matrix"]
    p_matrix = res["p_matrix"]

    candidates: list[tuple[int, int, int, float, float]] = []
    for i in range(len(sensors)):
        for j in range(len(sensors)):
            if i == j:
                continue
            for tau in range(1, tau_max + 1):
                if graph[i, j, tau] == "-->":
                    candidates.append(
                        (i, j, tau, float(val_matrix[i, j, tau]), float(p_matrix[i, j, tau]))
                    )

    concat_residuals = np.vstack(list(residual_dict.values()))
    edges: list[CausalEdge] = []
    catalog = get_sensor_catalog("uci_hydraulic_447")

    if candidates:
        p_vals = np.array([c[4] for c in candidates], dtype=np.float64)
        rejected, q_vals = fdrcorrection(p_vals, alpha=fdr_alpha, method="indep")
        for (i, j, tau, strength, p_val), is_sig, q_val in zip(candidates, rejected, q_vals):
            if not is_sig:
                continue
            src = sensors[i]
            dst = sensors[j]
            g_f, g_p = _safe_granger_at_lag(concat_residuals[:, i], concat_residuals[:, j], tau)
            lag_sec = float(tau * 1.0)
            lag_lbl = _format_lag(tau, 1.0)
            src_meta = catalog.get(f"{src}_mean")
            dst_meta = catalog.get(f"{dst}_mean")
            src_lbl = src_meta.label if src_meta else src
            dst_lbl = dst_meta.label if dst_meta else dst
            edges.append(
                CausalEdge(
                    id=f"{src}__{dst}__lag{tau}",
                    source=src,
                    target=dst,
                    lag_steps=tau,
                    lag_seconds=lag_sec,
                    lag_label=lag_lbl,
                    effect_strength=round(strength, 4),
                    p_value=round(p_val, 6),
                    q_value=round(float(q_val), 6),
                    granger_f_stat=g_f,
                    granger_p_value=g_p,
                    confidence_tier=_confidence_tier(float(q_val), g_p),
                    evidence_level=LEVEL_2_LABEL,
                    explanation=(
                        f"Within-cycle fluctuations in {src_lbl} ({src}) precede {dst_lbl} ({dst}) "
                        f"by {lag_lbl} after removing the 60 s load profile (ParCorr={strength:+.3f}, FDR q={float(q_val):.4g})."
                    ),
                )
            )

    edges.sort(key=lambda e: abs(e.effect_strength), reverse=True)
    raw_concat = np.vstack(raw_episodes)
    nodes: list[CausalNode] = []
    for idx, s in enumerate(sensors):
        meta = catalog.get(f"{s}_mean")
        nodes.append(
            CausalNode(
                id=s,
                label=meta.label if meta else s,
                unit=meta.unit if meta else "",
                category=meta.category if meta else "Sensor",
                role="virtual_efficiency" if s in {"CE", "SE"} else "physical_sensor",
                mean_value=round(float(raw_concat[:, idx].mean()), 3),
                std_value=round(float(raw_concat[:, idx].std(ddof=1)), 3),
            )
        )

    pathways = _build_suspected_pathways(edges, target_nodes=["TS1", "SE", "CE", "VS1"])

    return CausalDiscoveryResult(
        dataset_id="uci_hydraulic_447",
        data_origin_type=bundle.data_origin_type,
        compatibility_status=compat.status,
        status="completed",
        method="Multi-Episode Tigramite PCMCI+ on 1 Hz De-Seasonalized Residuals + FDR + Granger Cross-Check",
        regime_description=f"{regime_desc} ({len(selected_ids)} cycles x 60 s = {len(selected_ids) * 60} 1 Hz samples)",
        sampling_interval_seconds=1.0,
        max_lag_steps=tau_max,
        sample_count=int(len(selected_ids) * 60),
        evidence_level=LEVEL_2_LABEL,
        stationarity_transform="subtracted_optimal_60s_periodic_baseline",
        assumptions=[
            "Within-cycle 1 Hz dynamics analyzed strictly after subtracting the empirical 60 s optimal load profile.",
            "100 Hz (PS1, PS5, EPS1) and 10 Hz (FS1) channels block-averaged per 1-second bin without interpolation.",
            "Cycle-to-cycle transitions across cycle_id are excluded because they follow an experimenter-scheduled factorial protocol.",
        ],
        limitations=[
            "High-speed hydraulic transients faster than 1 second are averaged within 1 s bins.",
            "Virtual channels (CE, SE) are computed from physical flow/temperature/power signals; links to/from CE/SE reflect physical-to-virtual coupling.",
            "Level 2 candidate temporal relationships only — no maintenance intervention outcomes exist in UCI 447.",
        ],
        nodes=nodes,
        edges=edges,
        suspected_pathways=pathways,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def discover_causal_graph(
    bundle: DatasetBundle,
    registry: DatasetRegistry | None = None,
    **kwargs: Any,
) -> CausalDiscoveryResult:
    """Dataset-gated entry point respecting the Dataset-to-Feature Compatibility Matrix."""
    reg = registry or DatasetRegistry()
    compat = reg.get_compatibility(bundle.dataset_id, "temporal_causal_discovery")

    if not compat.is_available:
        return CausalDiscoveryResult(
            dataset_id=bundle.dataset_id,
            data_origin_type=bundle.data_origin_type,
            compatibility_status=compat.status,
            status="not_supported",
            method="Blocked by Scientific Compatibility Gate",
            regime_description="N/A",
            sampling_interval_seconds=bundle.sampling_interval_seconds,
            max_lag_steps=0,
            sample_count=int(len(bundle.df)),
            evidence_level="Not Applicable",
            stationarity_transform="none",
            assumptions=[],
            limitations=[compat.reason],
            nodes=[],
            edges=[],
            suspected_pathways=[],
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    if bundle.dataset_id == "tep_benchmark":
        return discover_tep_causal_graph(bundle, registry=reg, **kwargs)
    if bundle.dataset_id == "uci_hydraulic_447":
        return discover_hydraulic_causal_graph(bundle, registry=reg, **kwargs)

    raise ValueError(f"No causal discovery method registered for '{bundle.dataset_id}'.")
