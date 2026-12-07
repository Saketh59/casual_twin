/**
 * Failure Prediction, SHAP Explainable AI & Fault Diagnosis View
 * Clearly distinguishes predictive model scores from calibrated real-world failure probabilities.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  humanizeLabel,
  originBadge,
  statusBadge,
} from "../components.js?v=20261207r6";

function buildShapVsCausalHtml(comp) {
  if (!comp) return "";
  const counts = comp.summary_counts || {};
  const rows = (comp.comparisons || [])
    .map((r) => {
      const clsBadge =
        r.classification === "upstream_temporal_candidate"
          ? `<span class="badge status-healthy">${escapeHtml(r.classification_label)}</span>`
          : r.classification === "downstream_effect_only"
          ? `<span class="badge status-attention">${escapeHtml(r.classification_label)}</span>`
          : `<span class="badge badge-evidence">${escapeHtml(r.classification_label)}</span>`;
      const shapVal =
        r.local_shap !== null && r.local_shap !== undefined
          ? `${Number(r.local_shap) >= 0 ? "+" : ""}${Number(r.local_shap).toFixed(4)}`
          : `${Number(r.global_shap || 0).toFixed(4)} (mean|SHAP|)`;
      const linksList = [...(r.outgoing_edges || []), ...(r.incoming_edges || [])];
      const linksHtml = linksList.length
        ? `<div class="mono" style="font-size:11px;color:var(--accent);margin-top:4px;">${linksList.map(escapeHtml).join(" · ")}</div>`
        : "";
      return `
        <tr>
          <td class="mono">#${r.shap_rank}</td>
          <td>
            <strong>${escapeHtml(r.display_name)}</strong>
            <br/><span class="mono" style="color:var(--text-muted);font-size:11px;">${escapeHtml(r.feature)} &rarr; node ${escapeHtml(r.base_channel)}</span>
          </td>
          <td class="mono">${escapeHtml(shapVal)}</td>
          <td>${clsBadge}</td>
          <td>
            <span class="card-summary" style="color:var(--text-primary);">${escapeHtml(r.interpretation)}</span>
            ${linksHtml}
          </td>
        </tr>
      `;
    })
    .join("");

  const silentParents = (comp.upstream_non_shap_parents || [])
    .map(
      (p) =>
        `<span class="badge badge-evidence" title="${escapeHtml(p.strongest_link)}">${escapeHtml(p.channel)} &middot; ${escapeHtml(p.strongest_link)}</span>`
    )
    .join(" ");

  const gateLabel = humanizeLabel(comp.intervention_gate_status || "not_supported");
  const causalPill =
    comp.causal_status === "completed"
      ? `<span class="badge status-healthy">PCMCI+ Graph Active (${escapeHtml(comp.causal_regime || "temporal")})</span>`
      : `<span class="badge status-critical">Causal Discovery Unsupported</span>`;

  return `
    <section class="card" id="shap-vs-pcmci-panel">
      <div class="card-header">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
            <span class="badge badge-highlight">Level 1 Correlation vs. Level 2 Causal Alignment</span>
            ${causalPill}
            <span class="badge status-attention">Intervention Gate: ${escapeHtml(gateLabel)}</span>
          </div>
          <h2 class="card-title">SHAP Risk Predictors vs. PCMCI+ Temporal Causal Parents</h2>
          <p class="card-summary" style="margin-top:4px;">
            Separates statistical failure predictors (SHAP) from observational upstream temporal candidates (PCMCI+) without assuming causal intervention efficacy.
          </p>
        </div>
      </div>

      <div class="hero-metrics-strip" style="margin-bottom:14px;">
        <div class="hero-stat">
          <div class="hero-stat-label">Upstream Temporal Candidates</div>
          <div class="hero-stat-value mono">${Number(counts.upstream_temporal_candidate || 0)}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Downstream Symptoms Only</div>
          <div class="hero-stat-value mono">${Number(counts.downstream_effect_only || 0)}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Statistical Predictors Only</div>
          <div class="hero-stat-value mono">${Number(counts.statistical_only || 0) + Number(counts.causal_disabled || 0)}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Prescriptive Intervention Gate</div>
          <div class="hero-stat-value">${escapeHtml(gateLabel)}</div>
        </div>
      </div>

      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>SHAP Predictor</th>
              <th>SHAP Impact</th>
              <th>Distinction Class</th>
              <th>PCMCI+ Evidence &amp; Role</th>
            </tr>
          </thead>
          <tbody>${rows || '<tr><td colspan="5" class="card-summary">No comparison rows available.</td></tr>'}</tbody>
        </table>
      </div>

      ${
        silentParents
          ? `<div style="margin-top:12px;">
               <span class="control-label" style="display:block;margin-bottom:6px;">Upstream PCMCI+ Candidate Parents Outside Top SHAP Predictors</span>
               <div class="toolbar-group">${silentParents}</div>
             </div>`
          : ""
      }

      <div class="info-note-banner" style="margin-top:12px;">
        <strong>Scientific Gate Boundary:</strong> ${escapeHtml(comp.scientific_distinction_note || "")}
      </div>
    </section>
  `;
}

export async function renderPredictionView(container, state) {
  const pos = state.recordPos ?? 0;
  const [predData, localXai, diagData, shapVsCausal] = await Promise.all([
    ApiClient.getPrediction(state.datasetId, state.taskName),
    ApiClient.explainRecord(state.datasetId, pos, state.taskName),
    ApiClient.getDiagnosis(state.datasetId),
    ApiClient.getShapVsCausal(state.datasetId, state.taskName, pos).catch(() => null),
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
          <td><strong>${escapeHtml(humanizeLabel(m.model_name))}</strong> ${isBest ? '<span class="badge badge-evidence">Selected</span>' : ""}</td>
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
          <td class="mono" style="font-weight:600;color:${s.effect_size_z >= 0 ? "var(--status-critical)" : "var(--accent)"};">${s.effect_size_z >= 0 ? "+" : ""}${escapeHtml(s.effect_size_z)}</td>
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
      return `<div class="sensor-row"><span class="sensor-name">${escapeHtml(row.mode)} (test n=${row.test_positives})</span><span class="sensor-val">P=${row.precision} R=${row.recall} F1=${row.f1}</span></div>`;
    })
    .join("");

  container.innerHTML = `
    <section class="hero-summary-card">
      <div class="card-header">
        <div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
            <span class="badge badge-evidence">Predictive Model Risk Estimate</span>
            ${originBadge(predData.data_origin_type)}
            ${statusBadge(localXai.risk_label)}
            ${promoBadge}
          </div>
          <h2 style="margin:0;font-size:19px;font-weight:700;color:var(--text-primary);">
            ${escapeHtml(humanizeLabel(predData.task_name))} — Sample #${pos}
          </h2>
          <p class="card-summary" style="margin-top:4px;color:var(--text-primary);">
            ${escapeHtml(localXai.plain_language_summary)}
          </p>
        </div>
        <div style="text-align:right;">
          <div class="metric-hero mono" style="margin:0;">${(localXai.predicted_probability * 100).toFixed(1)}%</div>
          <span class="card-summary" style="font-size:11.5px;">Classifier score &middot; Non-causal</span>
        </div>
      </div>
      <div class="info-note-banner" style="margin-top:12px;">
        <strong>Model Output vs. Real-World Risk:</strong> ${escapeHtml(localXai.model_name ? humanizeLabel(localXai.model_name) : "Trained classifier")} outputs reflect learned statistical associations on the holdout split (${escapeHtml(comp.split_strategy || "holdout")}), not calibrated field failure rates or proven causal drivers.
      </div>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Local SHAP Risk Drivers (Sample #${pos})</h2>
            <p class="card-summary">Top predictive contributors for this observation (correlation, not causation)</p>
          </div>
          <span class="badge badge-evidence">Local XAI</span>
        </div>
        <div id="local-shap-plot" class="plot-box"></div>
      </article>

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Global Feature Importance (Mean |SHAP|)</h2>
            <p class="card-summary">Top drivers averaged across ${escapeHtml(predData.global_xai?.sample_count || 0)} evaluation samples</p>
          </div>
          <span class="badge badge-evidence">Global XAI</span>
        </div>
        <div id="global-shap-plot" class="plot-box"></div>
      </article>
    </section>

    ${buildShapVsCausalHtml(shapVsCausal)}

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Fault Detection &amp; Diagnosis Summary</h2>
          <span class="badge badge-evidence">Fault Signatures</span>
        </div>
        <div class="sensor-list">${diagMetricsHtml || '<p class="card-summary">No per-fault breakdown available.</p>'}</div>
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

    ${
      modelRows
        ? `<section class="card">
             <div class="card-header">
               <div>
                 <h2 class="card-title">Holdout Model Evaluation Comparison</h2>
                 <p class="card-summary">${escapeHtml(comp.split_strategy || "Leakage-free holdout split")} (train=${comp.train_size ?? "—"}, test=${comp.test_size ?? "—"})</p>
               </div>
               ${promoBadge}
             </div>
             <div class="data-table-wrap">
               <table class="data-table">
                 <thead>
                   <tr>
                     <th>Model</th>
                     <th>ROC-AUC</th>
                     <th>PR-AUC</th>
                     <th>F1</th>
                     <th>Balanced Acc</th>
                     <th>Brier Score</th>
                   </tr>
                 </thead>
                 <tbody>${modelRows}</tbody>
               </table>
             </div>
           </section>`
        : ""
    }

    ${createEvidencePanel("Predictive Evaluation Limitations & Validation Guardrails", [
      promo.rationale || "Models are validated on leakage-free splits without using test-set scaling parameters.",
      ...(diagData.limitations || []),
    ])}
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
          marker: { color: locRev.map((d) => (d.attribution >= 0 ? "#DC2626" : "#15803D")) },
        },
      ],
      createPlotlyLayout({
        margin: { t: 18, r: 22, b: 46, l: 190 },
        xaxis: {
          type: "linear",
          title: "SHAP Contribution (+ increases risk)",
          zeroline: true,
          zerolinecolor: "#94A3B8",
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
          marker: { color: "#315CFF" },
        },
      ],
      createPlotlyLayout({
        margin: { t: 18, r: 22, b: 46, l: 190 },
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
