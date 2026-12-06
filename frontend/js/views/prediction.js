/**
 * Failure Prediction, SHAP Explainable AI & Fault Diagnosis View (Section 12)
 * Clearly labels Level 1 predictive reliance and presents Module 5 signatures.
 */

import { ApiClient } from "../api.js?v=20261206e";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  humanizeLabel,
  originBadge,
  statusBadge,
} from "../components.js?v=20261206e";

export async function renderPredictionView(container, state) {
  const pos = state.recordPos ?? 0;
  const [predData, localXai, diagData] = await Promise.all([
    ApiClient.getPrediction(state.datasetId, state.taskName),
    ApiClient.explainRecord(state.datasetId, pos, state.taskName),
    ApiClient.getDiagnosis(state.datasetId),
  ]);

  const comp = predData.comparison || {};
  const promo = predData.promotion_decision || {};
  const models = comp.models || [];
  const globalFeatures = (predData.global_xai?.top_features || []).slice(0, 10);
  const localDrivers = (localXai.top_drivers || []).slice(0, 6);

  const promoBadge =
    promo.decision === "PROMOTE_ENHANCED_CANDIDATE"
      ? `<span class="badge status-healthy">Enhanced Promoted</span>`
      : promo.decision === "NEEDS_MORE_VALIDATION"
      ? `<span class="badge status-attention">Needs More Validation</span>`
      : `<span class="badge badge-evidence">Baseline Retained</span>`;

  const modelRows = models
    .map((m) => {
      const isBest = m.model_name === comp.best_model_name;
      return `
        <tr>
          <td><strong>${escapeHtml(m.model_name)}</strong> ${isBest ? '<span class="badge badge-evidence">Selected</span>' : ""}</td>
          <td class="mono">${Number(m.roc_auc).toFixed(4)}</td>
          <td class="mono">${Number(m.pr_auc).toFixed(4)}</td>
          <td class="mono">${Number(m.f1).toFixed(4)}</td>
          <td class="mono">${Number(m.balanced_accuracy).toFixed(4)}</td>
          <td class="mono">${Number(m.brier_score).toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  const sigGroups = Object.entries(diagData.fault_signatures || {});
  const defaultSigKey = sigGroups.length ? sigGroups[0][0] : "";
  const chosenSigKey = state.diagSigKey && diagData.fault_signatures?.[state.diagSigKey] ? state.diagSigKey : defaultSigKey;
  const sigOptions = sigGroups
    .map(([k]) => `<option value="${escapeHtml(k)}" ${k === chosenSigKey ? "selected" : ""}>${escapeHtml(k)}</option>`)
    .join("");
  const sigRows = (diagData.fault_signatures?.[chosenSigKey] || [])
    .map(
      (s) => `
        <tr>
          <td><strong>${escapeHtml(s.label)}</strong> <span class="mono" style="color:var(--text-muted);font-size:11px;">(${escapeHtml(s.channel)})</span></td>
          <td class="mono">${escapeHtml(s.baseline_mean)} ${escapeHtml(s.unit || "")}</td>
          <td class="mono">${escapeHtml(s.fault_mean)} ${escapeHtml(s.unit || "")}</td>
          <td class="mono" style="color:${s.effect_size_z >= 0 ? "#fb7185" : "#22d3ee"};">${s.effect_size_z >= 0 ? "+" : ""}${escapeHtml(s.effect_size_z)}</td>
        </tr>
      `
    )
    .join("");

  const diagMetricsHtml = (diagData.per_fault_metrics || [])
    .slice(0, 8)
    .map((row) => {
      if (state.datasetId === "uci_hydraulic_447") {
        return `<div class="sensor-row"><span class="sensor-name">${escapeHtml(row.subsystem)}</span><span class="sensor-val">BalAcc=${row.balanced_accuracy} | F1=${row.macro_f1}</span></div>`;
      }
      if (state.datasetId === "tep_benchmark") {
        return `<div class="sensor-row"><span class="sensor-name">Fault ${row.fault_id} (${escapeHtml(row.top_spe_contributor)})</span><span class="sensor-val">SPE=${row.pca_spe_detection_rate} | Recall=${row.diagnosis_recall}</span></div>`;
      }
      return `<div class="sensor-row"><span class="sensor-name">Mode ${escapeHtml(row.mode)} (test n=${row.test_positives})</span><span class="sensor-val">P=${row.precision} R=${row.recall} F1=${row.f1}</span></div>`;
    })
    .join("");

  container.innerHTML = `
    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Sample Risk Estimate (${escapeHtml(humanizeLabel(predData.task_name))})</h2>
          <p class="card-summary" style="margin-top:4px;">${escapeHtml(localXai.plain_language_summary)}</p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          ${originBadge(predData.data_origin_type)}
          ${statusBadge(localXai.risk_label)}
        </div>
      </div>
      <div class="metric-hero mono">${(localXai.predicted_probability * 100).toFixed(1)}%</div>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Local SHAP Risk Drivers (Sample #${pos})</h2>
            <p class="card-summary">Top predictive drivers for this observation (correlation, not causation)</p>
          </div>
          <span class="badge badge-evidence">SHAP Attribution</span>
        </div>
        <div id="local-shap-plot" class="plot-box"></div>
      </article>

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Global Feature Importance (Mean |SHAP|)</h2>
            <p class="card-summary">Top predictive drivers across ${escapeHtml(predData.global_xai?.sample_count || 0)} samples</p>
          </div>
          <span class="badge badge-evidence">SHAP Attribution</span>
        </div>
        <div id="global-shap-plot" class="plot-box"></div>
      </article>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Fault Detection &amp; Diagnosis Summary</h2>
          <span class="badge badge-evidence">Fault Signatures</span>
        </div>
        <div class="sensor-list">${diagMetricsHtml}</div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Diagnostic Sensor Signatures (Cohen's d)</h2>
          <select id="diag-sig-select" class="select-input" aria-label="Select fault signature group">${sigOptions}</select>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Sensor</th>
                <th>Baseline Mean</th>
                <th>Fault Mean</th>
                <th>Shift (d)</th>
              </tr>
            </thead>
            <tbody>${sigRows}</tbody>
          </table>
        </div>
      </article>
    </section>
  `;

  bindEvidenceToggles(container);

  if (window.Plotly) {
    const locRev = [...localDrivers].reverse();
    window.Plotly.newPlot(
      document.getElementById("local-shap-plot"),
      [
        {
          x: locRev.map((d) => Number(d.attribution)),
          y: locRev.map((d) => String(d.display_name || d.feature)),
          type: "bar",
          orientation: "h",
          marker: { color: locRev.map((d) => (d.attribution >= 0 ? "#f43f5e" : "#10b981")) },
        },
      ],
      createPlotlyLayout({
        margin: { t: 18, r: 20, b: 44, l: 185 },
        xaxis: {
          type: "linear",
          title: "SHAP Contribution (+ increases risk)",
          zeroline: true,
          zerolinecolor: "rgba(148, 163, 184, 0.35)",
        },
        yaxis: {
          type: "category",
          automargin: true,
        },
      }),
      { responsive: true, displayModeBar: false }
    );

    const globRev = [...globalFeatures].reverse();
    window.Plotly.newPlot(
      document.getElementById("global-shap-plot"),
      [
        {
          x: globRev.map((d) => Number(d.attribution)),
          y: globRev.map((d) => String(d.display_name || d.feature)),
          type: "bar",
          orientation: "h",
          marker: { color: "#8b5cf6" },
        },
      ],
      createPlotlyLayout({
        margin: { t: 18, r: 20, b: 44, l: 185 },
        xaxis: {
          type: "linear",
          title: "Mean |SHAP| Impact",
          rangemode: "tozero",
        },
        yaxis: {
          type: "category",
          automargin: true,
        },
      }),
      { responsive: true, displayModeBar: false }
    );
  }

  document.getElementById("diag-sig-select")?.addEventListener("change", (e) => {
    state.diagSigKey = e.target.value;
    renderPredictionView(container, state);
  });
}
