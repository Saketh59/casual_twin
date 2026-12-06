/**
 * Interventions, Timing & Side-Effect Scientific Gating View (Section 13)
 * Strictly communicates unavailable/insufficient-evidence status rather than
 * inventing repair ROI, safe windows, or side-effect estimates.
 */

import { ApiClient } from "../api.js?v=20261206e";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  escapeHtml,
  humanizeLabel,
  originBadge,
} from "../components.js?v=20261206e";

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
          <td class="card-summary">Requires logged maintenance trials</td>
        </tr>
      `
    )
    .join("");

  container.innerHTML = `
    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Maintenance Decisions &amp; Validation Gate</h2>
          <p class="card-summary" style="color:var(--text-primary);margin-top:4px;">
            Automated repair prescriptions, timing windows, and side-effect estimates are withheld whenever controlled maintenance trial records are missing.
          </p>
        </div>
        ${originBadge(gate.data_origin_type)}
      </div>
    </section>

    <section class="kpi-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Intervention Optimizer</h2>
          <span class="badge status-critical">${escapeHtml(humanizeLabel(assess.optimization_compatibility))}</span>
        </div>
        <div class="metric-hero" style="font-size:18px;">Unavailable (Evidence Gap)</div>
        <p class="card-summary">${escapeHtml(assess.explanation)}</p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Intervention Timing</h2>
          <span class="badge status-critical">${escapeHtml(humanizeLabel(timing.timing_compatibility))}</span>
        </div>
        <div class="metric-hero" style="font-size:18px;">Safe Windows Not Supported</div>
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
          <p class="card-summary" style="margin-top:4px;">${escapeHtml(multi.explanation || "Multi-objective Pareto repair optimization is withheld until verified maintenance cost tables and controlled intervention outcomes exist.")}</p>
        </div>
        <div class="toolbar-group">
          <span class="badge status-critical">${escapeHtml(humanizeLabel(multi.status || "not_supported"))}</span>
          <a class="btn-secondary" href="${escapeHtml(ApiClient.getAuditExportUrl(state.datasetId, "json", state.taskName, state.recordPos))}" download>Download Audit (JSON)</a>
          <a class="btn-secondary" href="${escapeHtml(ApiClient.getAuditExportUrl(state.datasetId, "markdown", state.taskName, state.recordPos))}" download>Download Audit (MD)</a>
        </div>
      </div>
      <div class="two-col-grid" style="margin-top:10px;">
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
          <span class="badge status-attention">Maintenance Trials Missing</span>
        </div>
        <ul style="margin:8px 0 0;padding-left:18px;color:var(--text-secondary);display:flex;flex-direction:column;gap:8px;">
          ${missingItems}
        </ul>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Diagnostic Focus Areas</h2>
          <span class="badge badge-evidence">Inspection Hints Only</span>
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
              <th>Status</th>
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
}
