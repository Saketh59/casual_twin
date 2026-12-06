"""Multi-Machine Physical-Domain Causal Alignment & Transfer Hypothesis Engine.

Aligns candidate temporal causal edges discovered across heterogeneous machines
(e.g., UCI Hydraulic 447, Tennessee Eastman Process, and uploaded CSV telemetry)
via shared physical domains without claiming zero-shot cross-plant intervention validity.
"""

from __future__ import annotations

from typing import Any


HYDRAULIC_DOMAINS: dict[str, str] = {
    "PS1": "Pressure",
    "PS2": "Pressure",
    "PS3": "Pressure",
    "PS4": "Pressure",
    "PS5": "Pressure",
    "PS6": "Pressure",
    "FS1": "Flow",
    "FS2": "Flow",
    "TS1": "Thermal",
    "TS2": "Thermal",
    "TS3": "Thermal",
    "TS4": "Thermal",
    "EPS1": "Electrical / Motor",
    "VS1": "Vibration / Mechanical",
    "CE": "Cooling / Efficiency",
    "CP": "Cooling / Power",
    "SE": "System Efficiency",
}

TEP_DOMAINS: dict[str, str] = {
    "XMEAS_1": "Flow",
    "XMEAS_6": "Flow",
    "XMEAS_7": "Pressure",
    "XMEAS_8": "Level / Inventory",
    "XMEAS_9": "Thermal",
    "XMEAS_11": "Thermal",
    "XMEAS_13": "Pressure",
    "XMEAS_20": "Electrical / Motor",
    "XMEAS_21": "Thermal",
    "XMV_10": "Cooling Valve / Control",
    "XMV_11": "Cooling Valve / Control",
}


def infer_physical_domain(dataset_id: str, var_name: str, category: str = "") -> str:
    """Map an authentic sensor/variable into an engineering domain conservatively."""
    if dataset_id == "uci_hydraulic_447" and var_name in HYDRAULIC_DOMAINS:
        return HYDRAULIC_DOMAINS[var_name]
    if dataset_id == "tep_benchmark" and var_name in TEP_DOMAINS:
        return TEP_DOMAINS[var_name]

    txt = f"{var_name} {category}".lower()
    if any(k in txt for k in ("temp", "thermal", "cool", "heat")):
        return "Thermal"
    if any(k in txt for k in ("press", "bar", "psi", "kpa")):
        return "Pressure"
    if any(k in txt for k in ("flow", "lpm", "rate", "feed")):
        return "Flow"
    if any(k in txt for k in ("vib", "accel", "rpm", "speed", "torque", "spindle")):
        return "Vibration / Mechanical"
    if any(k in txt for k in ("curr", "amp", "volt", "power", "watt", "motor", "eps")):
        return "Electrical / Motor"
    if any(k in txt for k in ("valve", "xmv", "actuator")):
        return "Control / Valve"
    if any(k in txt for k in ("eff",)):
        return "System Efficiency"
    return f"Sensor ({var_name})"


def analyze_cross_machine_transfer(
    causal_graphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare candidate temporal domain-to-domain motifs across loaded machines."""
    machine_profiles: list[dict[str, Any]] = []
    motif_to_machines: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for cg in causal_graphs:
        if cg.get("status") != "completed":
            continue
        did = str(cg["dataset_id"])
        node_cats = {n["id"]: n.get("category", "") for n in cg.get("nodes", [])}
        edges = cg.get("edges", [])
        domain_pairs: set[tuple[str, str]] = set()
        for e in edges:
            src_dom = infer_physical_domain(did, e["source"], node_cats.get(e["source"], ""))
            dst_dom = infer_physical_domain(did, e["target"], node_cats.get(e["target"], ""))
            if src_dom == dst_dom:
                continue
            pair = (src_dom, dst_dom)
            domain_pairs.add(pair)
            motif_to_machines.setdefault(pair, []).append(
                {
                    "dataset_id": did,
                    "source": e["source"],
                    "target": e["target"],
                    "lag_label": e.get("lag_label", f"lag {e.get('lag_steps', 1)}"),
                    "effect_strength": e.get("effect_strength", 0.0),
                    "confidence_tier": e.get("confidence_tier", "Moderate"),
                }
            )

        machine_profiles.append(
            {
                "dataset_id": did,
                "regime_description": cg.get("regime_description", did),
                "edge_count": len(edges),
                "distinct_domain_motifs": sorted([f"{a} -> {b}" for a, b in domain_pairs]),
            }
        )

    shared_motifs: list[dict[str, Any]] = []
    unique_motifs: list[dict[str, Any]] = []
    for (src_dom, dst_dom), instances in motif_to_machines.items():
        distinct_ds = sorted({inst["dataset_id"] for inst in instances})
        entry = {
            "source_domain": src_dom,
            "target_domain": dst_dom,
            "motif": f"{src_dom} -> {dst_dom}",
            "machine_count": len(distinct_ds),
            "machines": distinct_ds,
            "supporting_edges": instances[:6],
        }
        if len(distinct_ds) >= 2:
            shared_motifs.append(entry)
        else:
            unique_motifs.append(entry)

    shared_motifs.sort(key=lambda m: (m["machine_count"], len(m["supporting_edges"])), reverse=True)
    unique_motifs.sort(key=lambda m: len(m["supporting_edges"]), reverse=True)

    total_motifs = len(motif_to_machines)
    jaccard_pct = round(100.0 * len(shared_motifs) / max(total_motifs, 1), 1) if total_motifs else 0.0

    return {
        "status": "completed" if len(machine_profiles) >= 2 else "single_machine_only",
        "compared_machine_count": len(machine_profiles),
        "machine_profiles": machine_profiles,
        "shared_domain_motifs": shared_motifs,
        "machine_specific_motifs": unique_motifs[:12],
        "domain_motif_overlap_pct": jaccard_pct,
        "limitations": [
            "Cross-machine alignment matches physical variable domains across observational temporal graphs.",
            "Shared domain motifs generate transfer hypotheses only; lag magnitudes, thresholds, and control loops differ by asset and require local validation.",
        ],
    }
