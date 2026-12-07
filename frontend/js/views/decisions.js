/**
 * Interventions, Timing & Side-Effect Scientific Gating View
 * Explicitly presents validation gates, safety constraints, missing records, and audit exports.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  escapeHtml,
  humanizeLabel,
  originBadge,
  triggerAuditPdfDownload,
} from "../components.js?v=20261207r6";

export async function renderDecisionsView(container, state) {
  const gate = await ApiClient.getDecisions(state.datasetId);
  const assess = gate.intervention_assessment || {};
  const timing = gate.intervention_timing || {};
  const side = gate.side_effect_analysis || {};
  const multi = gate.safety_multi_objective_gate || {};

  const missingItems = (assess.missing_experimental_evidence || [])
    .map((m) => `<li>${escapeHtml(m)}</li>`)
    .join("");

  const hintsHtml = (assess.diagnostic_focus_areas || [])
    .map((h) => `<div class="sensor-row"><span class="sensor-name">${escapeHtml(h)}</span></div>`)
    .join("");

  const sideRows = (side.evaluated_dimensions || [])
    .map(
      (dim) => `
        <tr>
          <td><strong>${escapeHtml(humanizeLabel(dim))}</strong></td>
          <td><span class="badge status-critical">${escapeHtml(humanizeLabel(side.side_effect_compatibility))}</span></td>
          <td class="card-summary">Requires controlled maintenance intervention logs</td>
        </tr>
      `
    )
    .join("");

  container.innerHTML = `
    <section class="hero-summary-card">
      <div class="card-header" style="margin-bottom:0;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
            <span class="badge status-attention">Scientific Evidence Gate Active</span>
            ${originBadge(gate.data_origin_type)}
          </div>
          <h2 style="margin:0;font-size:19px;font-weight:700;color:var(--text-primary);">
            Maintenance Decisions, Timing Windows &amp; Safety Gates
          </h2>
          <p class="card-summary" style="color:var(--text-secondary);margin-top:4px;">
            Automated repair prescriptions, timing curves, and cost trade-offs are strictly withheld unless verified intervention trials and cost tables exist.
          </p>
        </div>
        <div class="toolbar-group">
          <span class="badge badge-evidence hidden" id="decisions-synthesis-badge"></span>
          <button type="button" class="btn-primary" id="decisions-download-pdf-btn">Download Audit (PDF)</button>
          <a class="btn-secondary" href="${escapeHtml(ApiClient.getAuditExportUrl(state.datasetId, "json", state.taskName, state.recordPos))}" download>JSON</a>
          <a class="btn-secondary" href="${escapeHtml(ApiClient.getAuditExportUrl(state.datasetId, "markdown", state.taskName, state.recordPos))}" download>Markdown</a>
        </div>
      </div>
    </section>

    <section class="kpi-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Intervention Optimizer</h2>
          <span class="badge status-critical">${escapeHtml(humanizeLabel(assess.optimization_compatibility))}</span>
        </div>
        <div class="metric-hero" style="font-size:18px;">Gated (Evidence Gap)</div>
        <p class="card-summary">${escapeHtml(assess.explanation)}</p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Intervention Timing Window</h2>
          <span class="badge status-critical">${escapeHtml(humanizeLabel(timing.timing_compatibility))}</span>
        </div>
        <div class="metric-hero" style="font-size:18px;">Safe Windows Unsupported</div>
        <p class="card-summary">${escapeHtml(timing.explanation)}</p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Side-Effect Analysis</h2>
          <span class="badge status-critical">${escapeHtml(humanizeLabel(side.side_effect_compatibility))}</span>
        </div>
        <div class="metric-hero" style="font-size:18px;">Unsupported Without Trials</div>
        <p class="card-summary">${escapeHtml(side.explanation)}</p>
      </article>
    </section>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Safety-Constrained Multi-Objective Optimization Gate</h2>
          <p class="card-summary" style="margin-top:4px;">${escapeHtml(multi.explanation || "Multi-objective Pareto optimization is withheld until verified maintenance costs and intervention outcome logs exist.")}</p>
        </div>
        <span class="badge status-critical">${escapeHtml(humanizeLabel(multi.status || "not_supported"))}</span>
      </div>
      <div class="two-col-grid" style="margin-top:8px;">
        <div class="sensor-list">
          ${(multi.objectives || []).map((o) => `<div class="sensor-row"><span class="sensor-name">Objective</span><span class="sensor-val">${escapeHtml(o)}</span></div>`).join("")}
        </div>
        <div class="sensor-list">
          ${(multi.hard_safety_constraints || []).map((c) => `<div class="sensor-row"><span class="sensor-name">Safety Constraint</span><span class="sensor-val">${escapeHtml(c)}</span></div>`).join("")}
        </div>
      </div>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Evidence Required to Unlock</h2>
          <span class="badge status-attention">Maintenance Records Missing</span>
        </div>
        <ul style="margin:8px 0 0;padding-left:18px;color:var(--text-secondary);display:flex;flex-direction:column;gap:8px;">
          ${missingItems}
        </ul>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Diagnostic Focus Areas</h2>
          <span class="badge badge-evidence">Inspection Guidance</span>
        </div>
        <div class="sensor-list">${hintsHtml}</div>
      </article>
    </section>

    <section class="card">
      <div class="card-header">
        <h2 class="card-title">Side-Effect Dimensions Status</h2>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Impact Dimension</th>
              <th>Gate Status</th>
              <th>Requirement</th>
            </tr>
          </thead>
          <tbody>${sideRows}</tbody>
        </table>
      </div>
    </section>

    ${createEvidencePanel("Missing Temporal Maintenance Records", timing.missing_temporal_evidence || [])}
  `;

  bindEvidenceToggles(container);

  document.getElementById("decisions-download-pdf-btn")?.addEventListener("click", async (e) => {
    const url = ApiClient.getAuditExportUrl(
      state.datasetId,
      "pdf",
      state.taskName,
      state.recordPos,
      true,
      state.ollamaModel || null
    );
    await triggerAuditPdfDownload({
      btn: e.currentTarget,
      url,
      datasetId: state.datasetId,
    });
  });
}
