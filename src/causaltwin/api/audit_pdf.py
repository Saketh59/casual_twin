"""Grounded LLM-Structured Audit Report Synthesizer & Pure-Python PDF Writer.

Produces crisp, multi-page A4 PDF audit reports containing 100% verified CausalTwin
telemetry, predictions, SHAP attributions, temporal causal links, structural equations,
drift indicators, stress benchmarks, scientific decision gates, and an LLM-structured
executive summary (via local Ollama when available, with deterministic fallback).
"""

from __future__ import annotations

import json
import re
import textwrap
import zlib
from typing import Any

import requests

from causaltwin.assistant.engine import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    list_ollama_models,
)
from causaltwin.assistant.grounding import (
    select_ollama_candidates,
    verify_narrative_grounding,
)


_CHAR_REPLACEMENTS = {
    "\u2192": "->",
    "\u2190": "<-",
    "\u2014": "-",
    "\u2013": "-",
    "\u00b7": "-",
    "\u2022": "*",
    "\u03c3": "sigma",
    "\u00b1": "+/-",
    "\u00b2": "^2",
    "\u00b0": " deg",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2265": ">=",
    "\u2264": "<=",
    "\u00d7": "x",
}


def _pdf_safe_text(val: Any) -> str:
    s = str(val if val is not None else "")
    for src, dst in _CHAR_REPLACEMENTS.items():
        s = s.replace(src, dst)
    s = re.sub(r"\s+", " ", s).strip()
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(s: str) -> str:
    return (
        _pdf_safe_text(s)
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _compact_audit_brief(audit_record: dict[str, Any]) -> str:
    mh = audit_record.get("machine_health") or {}
    fp = audit_record.get("failure_prediction") or {}
    lx = fp.get("local_risk") or {}
    promo = fp.get("promotion_decision") or {}
    cg = audit_record.get("causal_discovery") or {}
    scm = cg.get("structural_equations") or {}
    dr = audit_record.get("drift_monitoring") or {}
    stress = audit_record.get("stress_and_benchmarking_summary") or {}
    gates = audit_record.get("scientific_decision_gates") or {}

    brief = {
        "dataset_id": audit_record.get("dataset_id"),
        "dataset_name": audit_record.get("dataset_name"),
        "data_origin_type": audit_record.get("data_origin_type"),
        "task_name": audit_record.get("task_name"),
        "inspected_record_id": audit_record.get("inspected_record_id"),
        "machine_status": mh.get("status"),
        "anomaly_index": mh.get("anomaly_index"),
        "abnormal_sensors": [
            {
                "channel": a.get("channel"),
                "value": a.get("actual_value"),
                "z_score": a.get("z_score"),
                "severity": a.get("severity"),
            }
            for a in (mh.get("abnormal_sensors") or [])[:5]
        ],
        "predicted_risk_score": lx.get("predicted_probability"),
        "risk_label": lx.get("risk_label"),
        "top_shap_drivers": [
            {"feature": d.get("feature"), "attribution": d.get("attribution")}
            for d in (lx.get("top_drivers") or [])[:5]
        ],
        "promotion_decision": promo.get("decision"),
        "causal_status": cg.get("status"),
        "causal_edge_count": cg.get("edge_count"),
        "top_causal_edges": [
            f"{e.get('source')} -> {e.get('target')} (lag={e.get('lag_label')}, r={e.get('effect_strength')})"
            for e in (cg.get("edges") or [])[:4]
        ],
        "scm_equation_count": scm.get("equation_count", len(scm.get("equations") or [])),
        "drift_overall_status": dr.get("overall_status"),
        "significant_drift_count": dr.get("significant_drift_count"),
        "stress_curve_points": len(stress.get("per_sigma_comparison") or []),
        "intervention_gate": (gates.get("intervention_assessment") or {}).get("optimization_compatibility"),
        "limitations": (audit_record.get("limitations") or [])[:4],
    }
    return json.dumps(brief, ensure_ascii=True)


def _deterministic_structured_narrative(audit_record: dict[str, Any]) -> dict[str, Any]:
    mh = audit_record.get("machine_health") or {}
    fp = audit_record.get("failure_prediction") or {}
    lx = fp.get("local_risk") or {}
    promo = fp.get("promotion_decision") or {}
    cg = audit_record.get("causal_discovery") or {}
    scm = cg.get("structural_equations") or {}
    dr = audit_record.get("drift_monitoring") or {}
    stress = audit_record.get("stress_and_benchmarking_summary") or {}
    gates = audit_record.get("scientific_decision_gates") or {}
    trust = audit_record.get("sensor_trust_summary") or {}

    abn = mh.get("abnormal_sensors") or []
    abn_txt = (
        ", ".join(f"{a.get('channel')} (z={a.get('z_score'):+})" for a in abn[:3])
        if abn
        else "no abnormal sensor deviations above threshold"
    )
    low_trust = [k for k, v in trust.items() if v.get("trust_label") != "Trusted"]
    trust_txt = (
        f"All {len(trust)} monitored channels passed signal-trust checks."
        if not low_trust
        else f"{len(low_trust)} channel(s) flagged with degraded/low signal trust: {', '.join(low_trust[:4])}."
    )

    drivers = lx.get("top_drivers") or []
    drv_txt = (
        ", ".join(f"{d.get('feature')} ({d.get('attribution'):+.3f})" for d in drivers[:4])
        if drivers
        else "N/A"
    )
    prob_pct = float(lx.get("predicted_probability") or 0.0) * 100.0

    eq_list = scm.get("equations") or []
    edges = cg.get("edges") or []
    if cg.get("status") == "completed" and edges:
        top_e = edges[0]
        causal_txt = (
            f"Temporal causal discovery completed with {len(edges)} FDR-significant candidate links "
            f"(strongest: {top_e.get('source')} -> {top_e.get('target')} at lag {top_e.get('lag_label')}, "
            f"ParCorr={top_e.get('effect_strength')}) and {len(eq_list)} fitted observational structural equations."
        )
    else:
        causal_txt = (
            f"Temporal causal discovery is '{cg.get('status', 'not_supported')}' for this dataset "
            "because sequential time ordering or causal sufficiency requirements are unmet; no causal arrows are fabricated."
        )

    sigma_rows = stress.get("per_sigma_comparison") or []
    stress_txt = (
        f"Noise stress testing evaluated {len(sigma_rows)} perturbation levels up to sigma={sigma_rows[-1].get('noise_sigma')}."
        if sigma_rows
        else "Supervised noise curves are not applicable for unlabeled telemetry."
    )

    gate_status = (gates.get("intervention_assessment") or {}).get("optimization_compatibility", "not_supported")

    return {
        "synthesis_mode": "Deterministic Grounded Synthesizer",
        "model_name": "deterministic",
        "sections": [
            {
                "heading": "Executive Overview",
                "body": (
                    f"Audit compiled for '{audit_record.get('dataset_name')}' ({audit_record.get('data_origin_type')}) "
                    f"at sample '{audit_record.get('inspected_record_id')}' targeting '{audit_record.get('task_name')}'. "
                    f"Current asset condition is classified as {mh.get('status')} (Anomaly Index {mh.get('anomaly_index')}), "
                    f"with model risk score {prob_pct:.1f}% ({lx.get('risk_label')})."
                ),
            },
            {
                "heading": "Telemetry & Signal Trust Findings",
                "body": f"Observed {len(abn)} abnormal sensor(s): {abn_txt}. {trust_txt}",
            },
            {
                "heading": "Predictive Risk & SHAP Attribution (Non-Causal)",
                "body": (
                    f"Active model '{lx.get('model_name', 'classifier')}' ({promo.get('decision', 'N/A')}) reports {prob_pct:.1f}%. "
                    f"Top SHAP risk drivers: {drv_txt}. These attributions reflect statistical feature association rather than proven causal mechanisms."
                ),
            },
            {
                "heading": "Causal Structure & Structural Equations",
                "body": causal_txt,
            },
            {
                "heading": "Drift, Stress Resilience & Scientific Decision Gates",
                "body": (
                    f"Dynamic drift status: {dr.get('overall_status', 'Unknown')} ({dr.get('significant_drift_count', 0)} significant, "
                    f"{dr.get('moderate_shift_count', 0)} moderate channel shifts). {stress_txt} "
                    f"Prescriptive intervention optimization remains '{gate_status}' pending controlled maintenance logs."
                ),
            },
        ],
    }


def synthesize_structured_audit_brief(
    audit_record: dict[str, Any],
    *,
    use_llm: bool = True,
    model_name: str | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Use local Ollama (strict JSON + model fallback + numeric grounding) or deterministic fallback."""
    fallback = _deterministic_structured_narrative(audit_record)
    det_text = "\n".join(f"{s['heading']}: {s['body']}" for s in fallback["sections"])
    det_grounding = verify_narrative_grounding(det_text, audit_record)
    fallback["attempted_models"] = []
    fallback["fallback_reason"] = "disabled" if not use_llm else "not_attempted"
    fallback["grounding_guard_triggered"] = False
    fallback["rejected_claims"] = []
    fallback["grounding_check"] = det_grounding

    if not use_llm:
        return fallback

    status = list_ollama_models(ollama_url)
    candidates = select_ollama_candidates(
        status,
        requested_model=model_name,
        default_model=DEFAULT_OLLAMA_MODEL,
        prefer_fast_for_json=(model_name is None),
    )
    if not status.get("available") or not candidates:
        fallback["fallback_reason"] = "ollama_offline"
        return fallback

    brief_json = _compact_audit_brief(audit_record)
    prompt = (
        "Structure the following VERIFIED CausalTwin audit packet into concise, objective engineering sections "
        "for an official PDF audit report. Return ONLY a strict JSON object with exact keys:\n"
        '{"executive_overview": "...", "telemetry_findings": "...", "predictive_findings": "...", '
        '"causal_findings": "...", "stability_and_gates": "..."}\n'
        "Strict Grounding Rules:\n"
        "1) ONLY write numbers that appear verbatim (or exact 1-2 decimal roundings / x100 percentages) in the packet. "
        "Never write arbitrary counts like '3' or '5' in prose—use words like 'several' or 'multiple'.\n"
        "2) ONLY cite sensor/channel codes present in the packet.\n"
        "3) State clearly that SHAP/predictions are non-causal statistical associations and PCMCI+ edges are observational candidates.\n"
        "4) Do NOT invent repair actions, costs, or intervention windows. Keep each value 2 concise sentences.\n\n"
        f"VERIFIED_AUDIT_PACKET:\n{brief_json}"
    )
    mapping = [
        ("executive_overview", "Executive Overview"),
        ("telemetry_findings", "Telemetry & Signal Trust Findings"),
        ("predictive_findings", "Predictive Risk & SHAP Attribution (Non-Causal)"),
        ("causal_findings", "Causal Structure & Structural Equations"),
        ("stability_and_gates", "Drift, Stress Resilience & Scientific Decision Gates"),
    ]

    attempted: list[str] = []
    last_reason = "unknown_error"
    rejected_claims: list[str] = []
    guard_triggered = False

    for idx, chosen_model in enumerate(candidates[:2]):
        attempted.append(chosen_model)
        # Compact timeout budget so fallback between installed models completes reliably inside 25s
        req_timeout = (2.5, 11.0)
        try:
            resp = requests.post(
                f"{ollama_url.rstrip('/')}/api/chat",
                json={
                    "model": chosen_model,
                    "format": "json",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a precise industrial reliability auditor returning strictly grounded JSON "
                                "without hallucinating any unlisted numbers or sensor names."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.05, "num_predict": 420},
                },
                timeout=req_timeout,
            )
            if resp.status_code != 200:
                last_reason = f"http_{resp.status_code}"
                continue
            raw = ((resp.json().get("message") or {}).get("content") or "").strip()
            if not raw:
                last_reason = "empty_response"
                continue

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw)
            sections = []
            for k, title in mapping:
                txt = str(parsed.get(k) or "").strip()
                if txt:
                    sections.append({"heading": title, "body": txt})
            if len(sections) < 3:
                last_reason = "incomplete_json_sections"
                continue

            combined_text = "\n".join(f"{s['heading']}: {s['body']}" for s in sections)
            grounding_res = verify_narrative_grounding(combined_text, audit_record)
            if grounding_res["ungrounded_count"] > 0 or grounding_res["unverified_sensor_count"] > 0:
                guard_triggered = True
                last_reason = "grounding_guard_rejected_unverified_claims"
                rejected_claims.extend(
                    [u["token"] for u in grounding_res.get("ungrounded_numbers", [])]
                    + list(grounding_res.get("unverified_sensors", []))
                )
                continue

            return {
                "synthesis_mode": f"Local Ollama LLM ({chosen_model})",
                "model_name": chosen_model,
                "attempted_models": attempted,
                "fallback_reason": None,
                "grounding_guard_triggered": False,
                "rejected_claims": [],
                "grounding_check": grounding_res,
                "sections": sections,
            }
        except requests.exceptions.Timeout:
            last_reason = f"timeout_{chosen_model}"
            continue
        except (ValueError, KeyError, json.JSONDecodeError):
            last_reason = f"invalid_json_{chosen_model}"
            continue
        except requests.RequestException:
            last_reason = f"request_error_{chosen_model}"
            continue

    fallback["attempted_models"] = attempted
    fallback["fallback_reason"] = last_reason
    fallback["grounding_guard_triggered"] = guard_triggered
    fallback["rejected_claims"] = rejected_claims[:12]
    if guard_triggered:
        fallback["synthesis_mode"] = "Deterministic Grounded Fallback (Grounding Guard)"
    return fallback


class _PdfCanvasBuilder:
    """Lightweight pure-Python multi-page A4 PDF 1.4 layout builder."""

    PAGE_W = 595.28
    PAGE_H = 841.89
    MARGIN_L = 42.0
    MARGIN_R = 42.0
    MARGIN_T = 46.0
    MARGIN_B = 46.0

    def __init__(self) -> None:
        self.pages: list[list[str]] = [[]]
        self.y = self.PAGE_H - self.MARGIN_T
        self.usable_w = self.PAGE_W - self.MARGIN_L - self.MARGIN_R

    def _ops(self) -> list[str]:
        return self.pages[-1]

    def new_page(self) -> None:
        self.pages.append([])
        self.y = self.PAGE_H - self.MARGIN_T

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < self.MARGIN_B:
            self.new_page()

    def rect(
        self,
        x: float,
        y_bottom: float,
        w: float,
        h: float,
        *,
        fill_rgb: tuple[float, float, float] | None = None,
        stroke_rgb: tuple[float, float, float] | None = None,
        line_width: float = 0.6,
    ) -> None:
        cmds = ["q"]
        if fill_rgb is not None:
            cmds.append(f"{fill_rgb[0]:.3f} {fill_rgb[1]:.3f} {fill_rgb[2]:.3f} rg")
        if stroke_rgb is not None:
            cmds.append(f"{line_width:.2f} w {stroke_rgb[0]:.3f} {stroke_rgb[1]:.3f} {stroke_rgb[2]:.3f} RG")
        op = "B" if (fill_rgb is not None and stroke_rgb is not None) else ("f" if fill_rgb is not None else "S")
        cmds.append(f"{x:.2f} {y_bottom:.2f} {w:.2f} {h:.2f} re {op}")
        cmds.append("Q")
        self._ops().append("\n".join(cmds))

    def text(
        self,
        x: float,
        y_baseline: float,
        txt: str,
        *,
        font: str = "F1",
        size: float = 9.5,
        rgb: tuple[float, float, float] = (0.09, 0.137, 0.184),
    ) -> None:
        safe = _pdf_escape(txt)
        self._ops().append(
            f"BT /{font} {size:.1f} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg "
            f"1 0 0 1 {x:.2f} {y_baseline:.2f} Tm ({safe}) Tj ET"
        )

    def draw_header_banner(
        self,
        title: str,
        subtitle: str,
        meta_pairs: list[tuple[str, str]],
    ) -> None:
        banner_h = 88.0
        y_top = self.PAGE_H - 28.0
        y_bot = y_top - banner_h
        # Dark slate header block + cobalt left bar
        self.rect(self.MARGIN_L, y_bot, self.usable_w, banner_h, fill_rgb=(0.090, 0.137, 0.184))
        self.rect(self.MARGIN_L, y_bot, 5.0, banner_h, fill_rgb=(0.192, 0.361, 1.000))
        # Highlight pill top right
        self.rect(self.PAGE_W - self.MARGIN_R - 122, y_top - 26, 110, 16, fill_rgb=(0.784, 0.945, 0.412))
        self.text(self.PAGE_W - self.MARGIN_R - 115, y_top - 21, "VERIFIED AUDIT PDF", font="F2", size=7.5, rgb=(0.09, 0.137, 0.184))

        self.text(self.MARGIN_L + 16, y_top - 24, "CausalTwin Industrial Intelligence", font="F2", size=9.0, rgb=(0.784, 0.945, 0.412))
        self.text(self.MARGIN_L + 16, y_top - 43, title[:78], font="F2", size=14.5, rgb=(1.0, 1.0, 1.0))
        self.text(self.MARGIN_L + 16, y_top - 59, subtitle[:96], font="F1", size=8.5, rgb=(0.82, 0.86, 0.90))

        # Compact metadata row at bottom of banner
        meta_str = "  |  ".join(f"{k}: {v}" for k, v in meta_pairs[:4])
        self.text(self.MARGIN_L + 16, y_bot + 11, meta_str[:102], font="F3", size=7.5, rgb=(0.85, 0.89, 0.93))
        self.y = y_bot - 14.0

    def draw_section_heading(self, title: str, tag: str = "") -> None:
        self.ensure_space(34.0)
        self.rect(self.MARGIN_L, self.y - 20, self.usable_w, 20, fill_rgb=(0.933, 0.945, 0.929), stroke_rgb=(0.898, 0.914, 0.906))
        self.rect(self.MARGIN_L, self.y - 20, 3.5, 20, fill_rgb=(0.192, 0.361, 1.000))
        self.text(self.MARGIN_L + 10, self.y - 13.5, title, font="F2", size=10.0, rgb=(0.090, 0.137, 0.184))
        if tag:
            self.text(self.PAGE_W - self.MARGIN_R - min(len(tag) * 4.5 + 8, 175), self.y - 13.5, tag[:36], font="F2", size=8.0, rgb=(0.192, 0.361, 1.000))
        self.y -= 28.0

    def draw_paragraph_box(self, heading: str, body: str) -> None:
        wrapped = textwrap.wrap(_pdf_safe_text(body), width=96) or ["-"]
        box_h = 20.0 + len(wrapped) * 12.2 + 8.0
        self.ensure_space(box_h + 6.0)
        y_bot = self.y - box_h
        self.rect(self.MARGIN_L, y_bot, self.usable_w, box_h, fill_rgb=(1.0, 1.0, 1.0), stroke_rgb=(0.898, 0.914, 0.906))
        self.text(self.MARGIN_L + 10, self.y - 14, heading, font="F2", size=9.0, rgb=(0.192, 0.361, 1.000))
        cy = self.y - 27.5
        for line in wrapped:
            self.text(self.MARGIN_L + 10, cy, line, font="F1", size=8.8, rgb=(0.090, 0.137, 0.184))
            cy -= 12.2
        self.y = y_bot - 7.0

    def draw_kv_bullets(self, items: list[tuple[str, str]]) -> None:
        for k, v in items:
            wrapped = textwrap.wrap(_pdf_safe_text(f"{k}: {v}"), width=98) or [""]
            need = len(wrapped) * 12.0 + 4.0
            self.ensure_space(need)
            for idx, line in enumerate(wrapped):
                font = "F2" if idx == 0 else "F1"
                self.text(self.MARGIN_L + 8, self.y - 10, line, font=font, size=8.6, rgb=(0.090, 0.137, 0.184))
                self.y -= 12.0
            self.y -= 2.0

    def draw_table(self, headers: list[str], rows: list[list[str]], col_fracs: list[float]) -> None:
        if not rows:
            self.draw_kv_bullets([("Records", "None reported for this dataset/view.")])
            return
        widths = [f * self.usable_w for f in col_fracs]
        row_h = 16.5

        def _draw_header_row() -> None:
            self.ensure_space(row_h * 2.2)
            yb = self.y - row_h
            self.rect(self.MARGIN_L, yb, self.usable_w, row_h, fill_rgb=(0.957, 0.961, 0.941), stroke_rgb=(0.85, 0.87, 0.86))
            cx = self.MARGIN_L + 5.0
            for h, w in zip(headers, widths):
                max_ch = max(4, int((w - 8) / 4.7))
                self.text(cx, yb + 5.0, h[:max_ch], font="F2", size=7.8, rgb=(0.392, 0.443, 0.490))
                cx += w
            self.y = yb

        _draw_header_row()
        for r_idx, row in enumerate(rows):
            if self.y - row_h < self.MARGIN_B:
                self.new_page()
                _draw_header_row()
            yb = self.y - row_h
            bg = (1.0, 1.0, 1.0) if r_idx % 2 == 0 else (0.985, 0.988, 0.982)
            self.rect(self.MARGIN_L, yb, self.usable_w, row_h, fill_rgb=bg, stroke_rgb=(0.90, 0.915, 0.91))
            cx = self.MARGIN_L + 5.0
            for val, w in zip(row, widths):
                max_ch = max(4, int((w - 8) / 4.5))
                s_val = _pdf_safe_text(val)
                if len(s_val) > max_ch:
                    s_val = s_val[: max_ch - 3] + "..."
                self.text(cx, yb + 5.0, s_val, font="F1", size=7.8, rgb=(0.090, 0.137, 0.184))
                cx += w
            self.y = yb
        self.y -= 8.0

    def finalize_bytes(self, footer_left: str) -> bytes:
        total = len(self.pages)
        for idx, page_ops in enumerate(self.pages, start=1):
            y_foot = 24.0
            safe_l = _pdf_escape(footer_left[:85])
            safe_r = _pdf_escape(f"Page {idx} of {total}")
            page_ops.append(
                f"q 0.6 w 0.85 0.87 0.86 RG {self.MARGIN_L:.2f} {y_foot + 10:.2f} m "
                f"{self.PAGE_W - self.MARGIN_R:.2f} {y_foot + 10:.2f} l S Q"
            )
            page_ops.append(
                f"BT /F1 7.5 Tf 0.392 0.443 0.490 rg 1 0 0 1 {self.MARGIN_L:.2f} {y_foot:.2f} Tm ({safe_l}) Tj ET"
            )
            page_ops.append(
                f"BT /F2 7.5 Tf 0.392 0.443 0.490 rg 1 0 0 1 {self.PAGE_W - self.MARGIN_R - 50:.2f} {y_foot:.2f} Tm ({safe_r}) Tj ET"
            )

        # Assemble valid PDF 1.4 objects
        objects: list[bytes] = []

        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold, 5: F3 Courier
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        page_obj_nums: list[int] = []
        base_obj_num = 6
        for i in range(total):
            page_obj_nums.append(base_obj_num + i * 2)

        kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
        objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {total} >>".encode("ascii"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")

        for i, ops in enumerate(self.pages):
            p_num = base_obj_num + i * 2
            c_num = p_num + 1
            raw_stream = "\n".join(ops).encode("latin-1", errors="replace")
            comp = zlib.compress(raw_stream, level=6)
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.PAGE_W:.2f} {self.PAGE_H:.2f}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> /Contents {c_num} 0 R >>"
            ).encode("ascii")
            content_obj = (
                f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream"
            )
            objects.append(page_dict)
            objects.append(content_obj)

        buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, obj_body in enumerate(objects, start=1):
            offsets.append(len(buf))
            buf.extend(f"{idx} 0 obj\n".encode("ascii"))
            buf.extend(obj_body)
            buf.extend(b"\nendobj\n")

        xref_pos = len(buf)
        buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        buf.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        buf.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(buf)


def build_audit_pdf_bytes(
    audit_record: dict[str, Any],
    *,
    use_llm: bool = True,
    model_name: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build complete PDF audit record structured with grounded LLM narrative."""
    narrative = synthesize_structured_audit_brief(
        audit_record,
        use_llm=use_llm,
        model_name=model_name,
    )

    c = _PdfCanvasBuilder()
    did = str(audit_record.get("dataset_id", "unknown"))
    dname = str(audit_record.get("dataset_name", did))
    origin = str(audit_record.get("data_origin_type", ""))
    task = str(audit_record.get("task_name", ""))
    rec_id = str(audit_record.get("inspected_record_id", ""))
    exported = str(audit_record.get("exported_at_utc", ""))[:19].replace("T", " ") + " UTC"

    c.draw_header_banner(
        title=f"Audit Report: {dname}",
        subtitle=f"Dataset ID: {did}  |  Origin: {origin}  |  Narrative: {narrative['synthesis_mode']}",
        meta_pairs=[
            ("Target", task),
            ("Sample", f"#{audit_record.get('inspected_record_pos')} ({rec_id})"),
            ("Exported", exported),
        ],
    )

    # 1. Executive Narrative (LLM-Structured or Deterministic Grounded)
    c.draw_section_heading("1. Executive Synthesis & Audit Summary", tag=narrative["synthesis_mode"])
    for sec in narrative["sections"]:
        c.draw_paragraph_box(sec["heading"], sec["body"])

    gc = narrative.get("grounding_check") or {}
    trace_preview = ", ".join(
        f"{t['token']} ({t['category']})"
        for t in (gc.get("claim_trace") or [])[:8]
    ) or "No numeric tokens checked"
    guard_note = (
        f"Fallback triggered after blocking unverified LLM tokens: {', '.join(narrative.get('rejected_claims') or [])}"
        if narrative.get("grounding_guard_triggered")
        else (f"Fallback reason: {narrative.get('fallback_reason')}" if narrative.get("fallback_reason") else "Strict JSON LLM output passed verification")
    )
    c.draw_kv_bullets([
        ("Numeric & Sensor Grounding", f"Status={gc.get('status', 'verified')} | Packet Matched={gc.get('packet_matched_count', 0)} | Derived={gc.get('derived_matched_count', 0)} | Ungrounded Rejected={gc.get('ungrounded_count', 0)}"),
        ("Synthesis Provenance", f"{narrative['synthesis_mode']} (attempted: {', '.join(narrative.get('attempted_models') or ['deterministic'])}) | {guard_note}"),
        ("Sample Verified Claims", trace_preview),
    ])

    # 2. Machine Health, Sensor Readings & Signal Trust
    mh = audit_record.get("machine_health") or {}
    trust_map = audit_record.get("sensor_trust_summary") or {}
    dist = mh.get("status_distribution") or {}
    c.draw_section_heading("2. Machine Health, Telemetry Readings & Signal Trust", tag=str(mh.get("status", "")))
    c.draw_kv_bullets([
        ("Condition Status", f"{mh.get('status')} (Anomaly Index = {mh.get('anomaly_index')})"),
        (
            "Fleet Status Breakdown",
            f"Healthy: {dist.get('Healthy', 0)} | Attention: {dist.get('Attention Required', 0)} | "
            f"High Risk: {dist.get('High Risk', 0)} | Critical: {dist.get('Critical', 0)}",
        ),
    ])

    abn_rows = [
        [
            str(a.get("channel", "")),
            str(a.get("actual_value", "")),
            str(a.get("baseline_median", "")),
            f"{a.get('z_score', 0):+}",
            str(a.get("severity", "")),
        ]
        for a in (mh.get("abnormal_sensors") or [])[:10]
    ]
    if abn_rows:
        c.draw_table(
            ["Flagged Channel", "Observed", "Baseline Med", "z-score", "Severity"],
            abn_rows,
            [0.34, 0.16, 0.18, 0.14, 0.18],
        )

    prim_rows = []
    for ch, info in list((mh.get("primary_readings") or {}).items())[:12]:
        tr = trust_map.get(ch) or {}
        trust_str = f"{tr.get('trust_label', 'Verified')} ({round(float(tr.get('trust_score', 1.0)) * 100)}%)" if tr else "Verified"
        prim_rows.append([
            ch,
            f"{info.get('value')} {info.get('unit', '')}".strip(),
            str(info.get("baseline_median", "")),
            f"{info.get('z_score', 0):+}",
            trust_str,
        ])
    c.draw_table(
        ["Sensor Channel", "Current Value", "Baseline Med", "z-score", "Signal Trust"],
        prim_rows,
        [0.32, 0.18, 0.16, 0.12, 0.22],
    )

    # 3. Failure Prediction, Holdout Validation & SHAP Drivers
    fp = audit_record.get("failure_prediction") or {}
    lx = fp.get("local_risk") or {}
    comp = fp.get("model_comparison") or {}
    promo = fp.get("promotion_decision") or {}
    c.draw_section_heading("3. Failure Prediction, Model Validation & SHAP Explainability", tag="Non-Causal Level 1")
    c.draw_kv_bullets([
        ("Classifier Score", f"{float(lx.get('predicted_probability', 0)) * 100:.1f}% ({lx.get('risk_label')}) via {lx.get('model_name')}"),
        ("Summary", str(lx.get("plain_language_summary", ""))),
        ("Promotion Policy", f"{promo.get('decision', 'N/A')} - {promo.get('rationale', '')}"),
    ])
    drv_rows = [
        [
            str(d.get("feature", "")),
            str(d.get("raw_value", "")),
            f"{float(d.get('attribution', 0)):+.4f}",
            str(d.get("direction", "")),
        ]
        for d in (lx.get("top_drivers") or [])[:8]
    ]
    c.draw_table(
        ["Local SHAP Driver", "Observed Val", "SHAP Impact", "Effect Direction"],
        drv_rows,
        [0.36, 0.18, 0.18, 0.28],
    )
    model_rows = [
        [
            str(m.get("model_name", "")),
            f"{float(m.get('roc_auc', 0)):.4f}",
            f"{float(m.get('pr_auc', 0)):.4f}",
            f"{float(m.get('f1', 0)):.4f}",
            f"{float(m.get('brier_score', 0)):.4f}",
        ]
        for m in (comp.get("models") or [])
    ]
    if model_rows:
        c.draw_table(
            ["Model", "ROC-AUC", "PR-AUC", "F1", "Brier Score"],
            model_rows,
            [0.36, 0.16, 0.16, 0.16, 0.16],
        )

    # 4. Temporal Causal Discovery & Structural Equations
    cg = audit_record.get("causal_discovery") or {}
    scm = cg.get("structural_equations") or {}
    c.draw_section_heading("4. Temporal Causal Discovery & Structural Equations (SCM)", tag=str(cg.get("status", "")))
    c.draw_kv_bullets([
        ("Method & Compatibility", f"{cg.get('compatibility_status')} | {cg.get('method', 'N/A')} ({cg.get('edge_count', 0)} edges)"),
    ])
    edge_rows = [
        [
            f"{e.get('source')} -> {e.get('target')}",
            str(e.get("lag_label", "")),
            f"{float(e.get('effect_strength', 0)):+.3f}",
            f"{float(e.get('q_value', 1)):.2e}",
            str(e.get("confidence_tier", "")),
        ]
        for e in (cg.get("edges") or [])[:12]
    ]
    if edge_rows:
        c.draw_table(
            ["Candidate Temporal Edge", "Lag", "ParCorr", "FDR q-val", "Confidence"],
            edge_rows,
            [0.38, 0.13, 0.15, 0.16, 0.18],
        )
    eq_rows = [
        [
            str(eq.get("target", "")),
            str(eq.get("equation", "")),
            f"{float(eq.get('r2', 0)):.3f}",
            f"{float(eq.get('residual_std', 0)):.3f}",
        ]
        for eq in (scm.get("equations") or [])[:8]
    ]
    if eq_rows:
        c.draw_table(
            ["Target", "Fitted Observational Equation", "R^2", "Resid Std"],
            eq_rows,
            [0.18, 0.58, 0.11, 0.13],
        )

    # 5. Dynamic Drift & Stress Benchmarks
    dr = audit_record.get("drift_monitoring") or {}
    stress = audit_record.get("stress_and_benchmarking_summary") or {}
    c.draw_section_heading("5. Dynamic Drift Monitoring & Stress Benchmarks", tag=str(dr.get("overall_status", "")))
    pred_dr = dr.get("prediction_drift") or {}
    drift_items = [
        ("Comparison Windows", f"{dr.get('reference_label')} -> {dr.get('current_label')}"),
        ("Overall Drift Status", f"{dr.get('overall_status')} ({dr.get('significant_drift_count', 0)} significant, {dr.get('moderate_shift_count', 0)} moderate)"),
    ]
    if pred_dr:
        drift_items.append((
            "Prediction Score Drift",
            f"Mean {float(pred_dr.get('ref_mean_probability', 0)) * 100:.1f}% -> {float(pred_dr.get('cur_mean_probability', 0)) * 100:.1f}% (PSI={pred_dr.get('prediction_psi')})",
        ))
    c.draw_kv_bullets(drift_items)

    dr_rows = [
        [
            str(d.get("feature", "")),
            f"{float(d.get('psi', 0)):.4f}",
            f"{float(d.get('ks_stat', 0)):.3f}",
            f"{float(d.get('mean_shift_sigma', 0)):+.2f}s",
            str(d.get("status", "")),
        ]
        for d in (dr.get("channel_drifts") or [])[:10]
    ]
    if dr_rows:
        c.draw_table(
            ["Drifted Feature", "PSI", "KS Stat", "Mean Shift", "Drift Status"],
            dr_rows,
            [0.34, 0.15, 0.15, 0.16, 0.20],
        )

    sigma_rows = [
        [
            f"sigma = {r.get('noise_sigma')}",
            f"{float(r['baseline_metrics']['pr_auc']):.4f} ({float(r.get('baseline_pr_auc_retention_pct', 0)):.1f}%)",
            f"{float(r['enhanced_metrics']['pr_auc']):.4f} ({float(r.get('enhanced_pr_auc_retention_pct', 0)):.1f}%)",
            f"{float(r.get('pr_auc_improvement', 0)):+.4f}",
            f"{float(r['baseline_metrics']['false_alarm_rate']) * 100:.2f}% -> {float(r['enhanced_metrics']['false_alarm_rate']) * 100:.2f}%",
        ]
        for r in (stress.get("per_sigma_comparison") or [])
    ]
    if sigma_rows:
        c.draw_table(
            ["Noise Level", "Baseline PR (Ret%)", "Enhanced PR (Ret%)", "PR Delta", "False Alarm Rate"],
            sigma_rows,
            [0.16, 0.22, 0.22, 0.15, 0.25],
        )

    # 6. Scientific Decision Gates & Limitations
    gates = audit_record.get("scientific_decision_gates") or {}
    c.draw_section_heading("6. Scientific Decision Gates & Documented Limitations", tag="Evidence Gating")
    gate_rows = [
        ["Intervention Optimizer", str((gates.get("intervention_assessment") or {}).get("optimization_compatibility", "not_supported")), "Requires historical repair logs & cost tables"],
        ["Intervention Timing Window", str((gates.get("intervention_timing") or {}).get("timing_compatibility", "not_supported")), "Requires run-to-failure survival logs"],
        ["Side-Effect Analysis", str((gates.get("side_effect_analysis") or {}).get("side_effect_compatibility", "not_supported")), "Requires treated vs untreated trial data"],
        ["Safety Multi-Objective Gate", str((gates.get("safety_multi_objective_gate") or {}).get("status", "not_supported")), "Requires verified safety bounds & repair costs"],
    ]
    c.draw_table(
        ["Decision Capability", "Gate Status", "Required Evidence"],
        gate_rows,
        [0.30, 0.22, 0.48],
    )
    lim_items = [(f"Limitation {i + 1}", lim) for i, lim in enumerate((audit_record.get("limitations") or [])[:8])]
    c.draw_kv_bullets(lim_items)

    pdf_bytes = c.finalize_bytes("CausalTwin Audit Record - Strictly Grounded Telemetry, Model Scores & Evidence Gates")
    return pdf_bytes, narrative
