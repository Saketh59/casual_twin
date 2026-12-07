"""Shared Ollama fallback selection, numeric/sensor grounding verifier, and SHAP vs. PCMCI+ comparator."""

from __future__ import annotations

import math
import re
from typing import Any


# Common scientific, domain, and UI acronyms that must not be treated as channel codes.
_NON_SENSOR_ACRONYMS = frozenset({
    "AI", "AI4I", "API", "AUC", "BALACC", "CE", "CPU", "CSV", "DB", "DO", "EOF",
    "FAR", "FDR", "F1", "GB", "GPU", "HTTP", "HTTPS", "HZ", "ID", "IEEE", "JSON",
    "KS", "KW", "L1", "L2", "L3", "LLM", "LOO", "MAE", "MB", "MD", "ML", "MS",
    "NAN", "NA", "NEEDS_MORE_VALIDATION", "NOT_APPLICABLE", "OOD", "OLS", "PARCORR",
    "PCA", "PCMCI", "PDF", "PR", "PROMOTE_ENHANCED_CANDIDATE", "PSI",
    "REST", "RF", "RMSE", "RMS", "ROC", "ROI", "SCM", "SHAP", "SPE", "SQL", "STD",
    "SVM", "TEP", "UI", "UCI", "URL", "USD", "UTC", "VAR", "XAI", "XGB",
    "KEEP_BASELINE",
})

_CHANNEL_STAT_SUFFIX_RE = re.compile(
    r"_(mean|std|min|max|median|slope|q95|q05|rms|var)$", re.IGNORECASE
)
_KNOWN_SENSOR_TOKEN_RE = re.compile(
    r"\b(?:[A-Z]{2,5}[0-9]{1,3}|[A-Z]{2,5}[0-9]*_[A-Za-z0-9_]+|XMEAS_[0-9]+|XMV_[0-9]+)\b"
)
# Match standalone numbers (optional leading sign/decimal/percent), avoiding mid-identifier digits.
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%?)(?![A-Za-z0-9_])"
)
_STRUCTURAL_PREFIX_RE = re.compile(
    r"(?:level|phase|step|stage|section|module|fault|sample|record|cycle|lag|tier|regime|version|schema|udi|id)\s*[#:\-]?\s*$",
    re.IGNORECASE,
)
_REL_LAG_PREFIX_RE = re.compile(r"t\s*[\-+]\s*$", re.IGNORECASE)


def normalize_channel_name(name: str) -> str:
    """Normalize summary feature names like CE_mean back to base sensor channel CE."""
    return _CHANNEL_STAT_SUFFIX_RE.sub("", str(name or "").strip())


def select_ollama_candidates(
    status: dict[str, Any],
    *,
    requested_model: str | None = None,
    default_model: str | None = None,
    prefer_fast_for_json: bool = False,
) -> list[str]:
    """Return ordered list of installed non-embedding Ollama models for automatic fallback."""
    available = [str(m) for m in (status.get("models") or []) if m and "embed" not in str(m).lower()]
    if not available:
        return []

    ordered: list[str] = []

    def _add(m: str | None) -> None:
        if m and m in available and m not in ordered:
            ordered.append(m)

    if requested_model:
        _add(requested_model)

    if prefer_fast_for_json:
        # Prefer compact instruction-following chat models first when tight latency + strict JSON are needed.
        fast_prefixes = ("llama3.2", "qwen2.5:1.5b", "qwen2.5:3b", "gemma2:2b", "phi3")
        for pref in fast_prefixes:
            for m in available:
                if m.lower().startswith(pref):
                    _add(m)

    _add(status.get("default_model"))
    _add(default_model)

    # Sort any remaining models deterministically cleanly (smaller tag hints before large 7b/14b if equal).
    for m in available:
        _add(m)
    return ordered


def _register_variants(
    val: float,
    source_hint: str,
    target_map: dict[float, str],
) -> None:
    if not math.isfinite(val):
        return
    if val not in target_map:
        target_map[val] = source_hint
    for dec in (0, 1, 2, 3, 4):
        rv = round(val, dec)
        if rv not in target_map:
            target_map[rv] = source_hint


def _collect_recursive_packet(
    obj: Any,
    path: str,
    packet_nums: dict[float, str],
    derived_nums: dict[float, str],
    known_channels: set[str],
    structural_tokens: set[str],
) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        if not math.isfinite(v):
            return
        _register_variants(v, f"packet:{path}", packet_nums)
        # Percentage representation when metric is a bounded rate/score/probability in [-1, 1]
        if -1.0 <= v <= 1.0 and any(
            k in path.lower()
            for k in (
                "prob", "risk", "auc", "f1", "accuracy", "precision", "recall",
                "rate", "pct", "score", "brier", "trust", "r2", "overlap",
            )
        ):
            _register_variants(v * 100.0, f"derived_pct:{path}", derived_nums)
            _register_variants((1.0 - v) * 100.0, f"derived_complement_pct:{path}", derived_nums)
        # Magnitude of signed z-score or effect strength
        if any(k in path.lower() for k in ("z_score", "cohens", "effect", "shift", "attribution")):
            _register_variants(abs(v), f"derived_abs:{path}", derived_nums)
        return

    if isinstance(obj, str):
        # Extract any embedded known numeric tokens in string fields (e.g. "0.50", "1 Hz", equations)
        s = obj.strip()
        if any(tag in path.lower() for tag in ("dataset_id", "record_id", "task_name", "name", "label", "decision", "status", "compatibility", "method", "mode")):
            for tok in re.findall(r"[A-Za-z0-9_]+", s):
                structural_tokens.add(tok.lower())
        if any(tag in path.lower() for tag in ("channel", "feature", "source", "target", "parent", "dropped")):
            known_channels.add(s)
            known_channels.add(normalize_channel_name(s))
        for m in _NUMERIC_TOKEN_RE.finditer(s):
            try:
                num = float(m.group(1).replace(",", ""))
                _register_variants(num, f"packet_text:{path}", packet_nums)
            except ValueError:
                pass
        return

    if isinstance(obj, dict):
        if any(tag in path.lower() for tag in ("primary_readings", "sensor_trust", "baselines", "signatures")):
            for k in obj.keys():
                ks = str(k)
                known_channels.add(ks)
                known_channels.add(normalize_channel_name(ks))
        if path.endswith("status_distribution") and obj:
            counts = [float(v) for v in obj.values() if isinstance(v, (int, float)) and math.isfinite(float(v))]
            total = sum(counts)
            if total > 0:
                _register_variants(total, "derived_sum:status_distribution", derived_nums)
                for k, v in obj.items():
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        _register_variants((float(v) / total) * 100.0, f"derived_share_pct:{k}", derived_nums)
                crit_high = float(obj.get("Critical", 0)) + float(obj.get("High Risk", 0))
                if crit_high > 0:
                    _register_variants(crit_high, "derived_sum:critical_plus_high_risk", derived_nums)
        for k, v in obj.items():
            sub_path = f"{path}.{k}" if path else str(k)
            _collect_recursive_packet(v, sub_path, packet_nums, derived_nums, known_channels, structural_tokens)
        return

    if isinstance(obj, (list, tuple)):
        if len(obj) > 0:
            _register_variants(float(len(obj)), f"derived_count:{path}", derived_nums)
        for idx, item in enumerate(obj):
            _collect_recursive_packet(item, f"{path}[{idx}]", packet_nums, derived_nums, known_channels, structural_tokens)


def collect_packet_grounding_index(packet: Any, extra_allowed_numbers: list[float] | None = None) -> dict[str, Any]:
    """Build numeric and sensor lookup sets from a verified telemetry/analysis packet."""
    packet_nums: dict[float, str] = {}
    derived_nums: dict[float, str] = {}
    known_channels: set[str] = set()
    structural_tokens: set[str] = set()

    _collect_recursive_packet(packet, "", packet_nums, derived_nums, known_channels, structural_tokens)

    # Include domain timing/rate constants when telemetry is hydraulic/TEP
    packet_str = str(packet)
    if "uci_hydraulic_447" in packet_str:
        for c in (1.0, 60.0, 100.0, 2205.0, 194.0):
            _register_variants(c, "derived_domain:hydraulic_rig", derived_nums)
    if "tep_benchmark" in packet_str:
        for c in (3.0, 52.0, 21.0):
            _register_variants(c, "derived_domain:tep_benchmark", derived_nums)
    for c in (0.0, 100.0):
        _register_variants(c, "derived_scale_bound", derived_nums)

    if extra_allowed_numbers:
        for n in extra_allowed_numbers:
            _register_variants(float(n), "derived_extra", derived_nums)

    return {
        "packet_nums": packet_nums,
        "derived_nums": derived_nums,
        "known_channels": {c for c in known_channels if c},
        "known_channels_lower": {c.lower() for c in known_channels if c},
        "structural_tokens": structural_tokens,
    }


def _match_number_map(val: float, mapping: dict[float, str]) -> str | None:
    """Match val against exact or cleanly 0-4 decimal rounded variants in mapping."""
    if val in mapping:
        return mapping[val]
    for target, hint in mapping.items():
        if abs(val - target) <= 1e-4:
            return hint
    return None


def verify_narrative_grounding(
    text: str,
    packet: Any,
    *,
    extra_allowed_numbers: list[float] | None = None,
) -> dict[str, Any]:
    """Audit every numeric claim and sensor identifier in an AI narrative against verified evidence."""
    index = collect_packet_grounding_index(packet, extra_allowed_numbers=extra_allowed_numbers)
    clean_text = str(text or "")
    lines = clean_text.splitlines()
    raw_lines_text = "\n".join(lines)

    packet_matched = 0
    derived_matched = 0
    ungrounded_numbers: list[dict[str, Any]] = []
    claim_trace: list[dict[str, Any]] = []

    for m in _NUMERIC_TOKEN_RE.finditer(raw_lines_text):
        start_pos = m.start()
        prefix = raw_lines_text[max(0, start_pos - 24) : start_pos]
        suffix = raw_lines_text[m.end() : m.end() + 8].lower()

        # Skip structural ordinals ("Level 1", "Step 2", "Fault 4", "t-1", "1.", "1 Hz")
        if _STRUCTURAL_PREFIX_RE.search(prefix) or _REL_LAG_PREFIX_RE.search(prefix):
            continue
        if suffix.startswith(" hz"):
            continue
        if re.match(r"(?:^|\n)\s*$", prefix) and raw_lines_text[m.end() : m.end() + 2] in (". ", ") "):
            continue

        raw_token = m.group(0)
        num_str = m.group(1).replace(",", "")
        is_pct = bool(m.group(2))
        try:
            val = float(num_str)
        except ValueError:
            continue

        # Check packet exact/rounded first, then derived percentages/counts/magnitudes
        pkt_hint = _match_number_map(val, index["packet_nums"])
        drv_hint = None if pkt_hint else _match_number_map(val, index["derived_nums"])
        if is_pct and not pkt_hint and not drv_hint:
            # Also allow e.g. "0.85%" or probability * 100 in packet
            pkt_hint = _match_number_map(val / 100.0, index["packet_nums"])
            if pkt_hint:
                drv_hint = f"derived_pct:{pkt_hint}"
                pkt_hint = None

        if pkt_hint:
            packet_matched += 1
            if len(claim_trace) < 25:
                claim_trace.append({"token": raw_token, "category": "packet_exact", "source": pkt_hint})
        elif drv_hint:
            derived_matched += 1
            if len(claim_trace) < 25:
                claim_trace.append({"token": raw_token, "category": "derived_metric", "source": drv_hint})
        else:
            item = {"token": raw_token, "value": val, "context": raw_lines_text[max(0, start_pos - 20) : m.end() + 20].strip()}
            ungrounded_numbers.append(item)
            if len(claim_trace) < 25:
                claim_trace.append({"token": raw_token, "category": "ungrounded", "source": "not_found_in_packet"})

    # Check sensor-like identifier tokens (e.g., PS99, XMEAS_99, FAKE_SENSOR)
    known_lower = index["known_channels_lower"] | index["structural_tokens"]
    unverified_sensors: list[str] = []
    seen_sensor_check: set[str] = set()
    for sm in _KNOWN_SENSOR_TOKEN_RE.finditer(raw_lines_text):
        tok = sm.group(0)
        tok_low = tok.lower()
        if tok.upper() in _NON_SENSOR_ACRONYMS or tok_low in seen_sensor_check:
            continue
        seen_sensor_check.add(tok_low)
        norm_low = normalize_channel_name(tok).lower()
        if tok_low not in known_lower and norm_low not in known_lower:
            # Only flag tokens that structurally look like machine channels (uppercase + digit or underscore)
            if re.search(r"[0-9]", tok) or "_" in tok:
                unverified_sensors.append(tok)

    total_checked = packet_matched + derived_matched + len(ungrounded_numbers)
    ungrounded_count = len(ungrounded_numbers)
    unverified_sensor_count = len(unverified_sensors)
    is_verified = (ungrounded_count == 0) and (unverified_sensor_count == 0)
    verified_ratio = (
        round((packet_matched + derived_matched) / total_checked, 4) if total_checked > 0 else 1.0
    )

    return {
        "status": "verified" if is_verified else "flagged_ungrounded",
        "total_claims_checked": total_checked,
        "packet_matched_count": packet_matched,
        "derived_matched_count": derived_matched,
        "ungrounded_count": ungrounded_count,
        "unverified_sensor_count": unverified_sensor_count,
        "verified_ratio": verified_ratio,
        "ungrounded_numbers": ungrounded_numbers[:15],
        "unverified_sensors": unverified_sensors[:15],
        "claim_trace": claim_trace,
    }


def compare_shap_and_pcmci(
    pred_summary: dict[str, Any],
    local_xai: dict[str, Any] | None,
    causal_graph: dict[str, Any] | None,
    decisions_gate: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare Level 1 statistical SHAP predictors against Level 2 PCMCI+ temporal causal links."""
    cg = causal_graph or {}
    cg_status = str(cg.get("status") or "not_supported")
    edges = cg.get("edges") or []
    gate = (decisions_gate or {}).get("intervention_assessment") or {}
    gate_status = str(gate.get("optimization_compatibility") or "not_supported").strip().lower().replace(" ", "_")

    edges_out: dict[str, list[dict[str, Any]]] = {}
    edges_in: dict[str, list[dict[str, Any]]] = {}
    for e in edges:
        src = str(e.get("source") or "")
        dst = str(e.get("target") or "")
        edges_out.setdefault(src, []).append(e)
        edges_in.setdefault(dst, []).append(e)

    # Prefer local SHAP + merge missing global SHAP features up to top 8
    seen_feats: set[str] = set()
    ranked_shap: list[dict[str, Any]] = []
    for d in (local_xai or {}).get("top_drivers") or []:
        f = str(d.get("feature") or "")
        if f and f not in seen_feats:
            seen_feats.add(f)
            ranked_shap.append(
                {
                    "feature": f,
                    "display_name": d.get("display_name") or f,
                    "local_shap": d.get("attribution"),
                    "global_shap": None,
                    "raw_value": d.get("raw_value"),
                    "unit": d.get("unit") or "",
                }
            )

    global_map = {
        str(g.get("feature")): g.get("attribution")
        for g in ((pred_summary.get("global_xai") or {}).get("top_features") or [])
    }
    for row in ranked_shap:
        if row["feature"] in global_map:
            row["global_shap"] = global_map[row["feature"]]
    for g in ((pred_summary.get("global_xai") or {}).get("top_features") or []):
        f = str(g.get("feature") or "")
        if f and f not in seen_feats and len(ranked_shap) < 8:
            seen_feats.add(f)
            ranked_shap.append(
                {
                    "feature": f,
                    "display_name": g.get("display_name") or f,
                    "local_shap": None,
                    "global_shap": g.get("attribution"),
                    "raw_value": None,
                    "unit": g.get("unit") or "",
                }
            )

    comparisons: list[dict[str, Any]] = []
    matched_shap_bases: set[str] = set()
    counts = {
        "upstream_temporal_candidate": 0,
        "downstream_effect_only": 0,
        "statistical_only": 0,
        "causal_disabled": 0,
    }

    for rank_idx, row in enumerate(ranked_shap[:8], start=1):
        feat = row["feature"]
        base = normalize_channel_name(feat)
        matched_shap_bases.add(base)

        out_list = edges_out.get(feat) or edges_out.get(base) or []
        in_list = edges_in.get(feat) or edges_in.get(base) or []

        if cg_status != "completed":
            classification = "causal_disabled"
            classification_label = "Statistical Predictor Only (Causal Discovery Unsupported)"
            interp = (
                "Dataset lacks sequential timestamps or causal sufficiency assumptions; "
                "high SHAP importance cannot be promoted to causal parent."
            )
        elif out_list and in_list:
            classification = "upstream_temporal_candidate"
            classification_label = "Mediating Node (Upstream & Downstream Temporal Candidate)"
            interp = f"Precedes {len(out_list)} downstream variable(s) while driven by {len(in_list)} upstream parent(s); observational candidate."
        elif out_list:
            classification = "upstream_temporal_candidate"
            classification_label = "SHAP Predictor + Upstream Temporal Candidate"
            interp = f"Shows {len(out_list)} outgoing lagged partial correlation(s) in PCMCI+; still requires intervention testing before repair prescriptions."
        elif in_list:
            classification = "downstream_effect_only"
            classification_label = "High-SHAP Downstream Symptom (Not an Upstream Driver)"
            interp = f"Only appears as a downstream target of {len(in_list)} upstream node(s); strong failure indicator, not an initiating root cause."
        else:
            classification = "statistical_only"
            classification_label = "Predictive Correlate Only (No Verified Temporal Link)"
            interp = "Contributes to statistical classifier risk score without FDR-significant lagged PCMCI+ links in this regime."

        counts[classification] += 1
        comparisons.append(
            {
                "shap_rank": rank_idx,
                "feature": feat,
                "display_name": row["display_name"],
                "base_channel": base,
                "local_shap": row["local_shap"],
                "global_shap": row["global_shap"],
                "raw_value": row["raw_value"],
                "unit": row["unit"],
                "outgoing_edges": [
                    f"{e['source']} -> {e['target']} ({e['lag_label']}, r={e['effect_strength']:+.2f})"
                    for e in out_list[:3]
                ],
                "incoming_edges": [
                    f"{e['source']} -> {e['target']} ({e['lag_label']}, r={e['effect_strength']:+.2f})"
                    for e in in_list[:3]
                ],
                "classification": classification,
                "classification_label": classification_label,
                "interpretation": interp,
                "intervention_gate_status": gate_status,
            }
        )

    # Identify upstream PCMCI+ source parents that did NOT rank in top SHAP drivers
    upstream_non_shap: list[dict[str, Any]] = []
    for src, out_list in edges_out.items():
        if src not in matched_shap_bases and normalize_channel_name(src) not in matched_shap_bases:
            strongest = max(out_list, key=lambda x: abs(float(x.get("effect_strength") or 0.0)))
            upstream_non_shap.append(
                {
                    "channel": src,
                    "outgoing_count": len(out_list),
                    "strongest_link": f"{strongest['source']} -> {strongest['target']} ({strongest['lag_label']}, r={strongest['effect_strength']:+.2f})",
                }
            )

    return {
        "dataset_id": pred_summary.get("dataset_id"),
        "task_name": pred_summary.get("task_name"),
        "causal_status": cg_status,
        "causal_regime": cg.get("regime_description"),
        "intervention_gate_status": gate_status,
        "summary_counts": counts,
        "comparisons": comparisons,
        "upstream_non_shap_parents": upstream_non_shap[:6],
        "scientific_distinction_note": (
            "Level 1 SHAP attributions measure predictive feature association on the trained classifier; "
            "Level 2 PCMCI+ links identify lagged conditional associations in time-series residuals; "
            "Level 3 prescriptive interventions remain gated whenever randomized trials or maintenance outcome logs are missing."
        ),
    }
