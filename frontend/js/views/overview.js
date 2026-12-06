/**
 * Overview Dashboard View (Section 11)
 * Communicates machine health, failure risk, active warnings, suspected causes,
 * honest recommended action status, and real sensor trends within 5 seconds.
 */

import {
  bindEvidenceToggles,
  buildMultiSensorTraces,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  humanizeLabel,
  originBadge,
  statusBadge,
} from "../components.js?v=20261206e";

const TRACE_COLORS = ["#22d3ee", "#8b5cf6", "#10b981", "#f59e0b", "#f43f5e", "#3b82f6"];

export function renderOverviewView(container, data, handlers) {
  const health = data.machine_health || {};
  const risk = data.failure_risk || {};
  const cause = data.suspected_cause || {};
  const action = data.recommended_action || {};
  const abnormal = health.abnormal_sensors || [];
  const promo = risk.promotion_decision || {};

  const activeProb =
    risk.promoted_enhanced_probability !== undefined && risk.promoted_enhanced_probability !== null
      ? risk.promoted_enhanced_probability
      : risk.predicted_probability;

  const probPct = activeProb !== undefined ? `${(activeProb * 100).toFixed(1)}%` : "N/A";
  const promoNote =
    promo.decision === "PROMOTE_ENHANCED_CANDIDATE"
      ? `Noise-resilient ${humanizeLabel(risk.promoted_enhanced_model || "model")}`
      : promo.decision === "NEEDS_MORE_VALIDATION"
      ? "Benchmark estimate (high false-alarm caveat)"
      : humanizeLabel(risk.model_name || "model");

  const topWarning = abnormal.length
    ? `${abnormal[0].label}: ${abnormal[0].actual_value} ${abnormal[0].unit || ""} (z = ${abnormal[0].z_score >= 0 ? "+" : ""}${abnormal[0].z_score})`
    : "All monitored channels within healthy baseline range";

  const readingRows = Object.entries(health.primary_readings || {})
    .slice(0, 6)
    .map(
      ([ch, info]) => `
        <div class="sensor-row">
          <span class="sensor-name">${escapeHtml(info.label || ch)}</span>
          <span class="sensor-val">${escapeHtml(info.value)} ${escapeHtml(info.unit || "")}</span>
        </div>
      `
    )
    .join("");

  container.innerHTML = `
    <section class="kpi-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Machine Health</h2>
          ${statusBadge(health.status)}
        </div>
        <div class="metric-hero mono">${escapeHtml(health.anomaly_index)} <span style="font-size:13px;font-weight:500;color:var(--text-secondary);">anomaly index</span></div>
        <p class="card-summary">
          Sample <span class="mono">${escapeHtml(data.record_id)}</span> &middot; ${escapeHtml(data.dataset_name)}
        </p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Failure Risk (${escapeHtml(humanizeLabel(data.task_name))})</h2>
          ${statusBadge(risk.risk_label)}
        </div>
        <div class="metric-hero mono">${escapeHtml(probPct)}</div>
        <p class="card-summary">
          <span class="badge badge-evidence">Predictive Risk Estimate</span>
        </p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Active Sensor Warning</h2>
          ${originBadge(data.data_origin_type)}
        </div>
        <div class="metric-hero" style="font-size:17px;line-height:1.35;">
          ${escapeHtml(topWarning)}
        </div>
        <p class="card-summary">
          ${abnormal.length} abnormal sensor${abnormal.length === 1 ? "" : "s"} in current sample.
        </p>
      </article>
    </section>

    <section class="overview-split">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Recent Sensor Trends</h2>
            <p class="card-summary">${escapeHtml(data.recent_trends?.x_axis_label || "")}</p>
          </div>
          <div class="toolbar-group">
            <button type="button" class="pill-btn" data-ov-scale="z">Normalized (z)</button>
            <button type="button" class="pill-btn" data-ov-scale="raw">Raw</button>
            <button type="button" class="btn-secondary" id="overview-go-monitoring">Full Monitoring</button>
          </div>
        </div>
        <div id="overview-trend-plot" class="plot-box"></div>
      </article>

      <div style="display:flex;flex-direction:column;gap:16px;">
        <article class="card">
          <div class="card-header">
            <h2 class="card-title">Suspected Root Cause</h2>
            <span class="badge badge-evidence">${escapeHtml(cause.status === "candidate_available" ? "Candidate Cause" : "Statistical Driver")}</span>
          </div>
          <p class="card-summary" style="color:var(--text-primary);margin-bottom:10px;">
            ${escapeHtml(cause.summary)}
          </p>
          <button type="button" class="btn-secondary" id="overview-go-causal">Explore Causal Graph</button>
        </article>

        <article class="card">
          <div class="card-header">
            <h2 class="card-title">Recommended Action Status</h2>
            <span class="badge status-attention">Validation Required</span>
          </div>
          <p class="card-summary" style="margin-bottom:10px;">
            ${escapeHtml(action.summary)}
          </p>
          <button type="button" class="btn-secondary" id="overview-go-decisions">View Decision Gate</button>
        </article>
      </div>
    </section>

    <section class="overview-split">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Key Sensor Readings (${escapeHtml(data.record_id)})</h2>
          <span class="mono" style="font-size:12px;color:var(--text-muted);">${Number(data.row_count || 0).toLocaleString()} total rows</span>
        </div>
        <div class="sensor-list">${readingRows || '<p class="card-summary">No primary channels.</p>'}</div>
      </article>

      <div style="display:flex;flex-direction:column;gap:12px;">
        ${createEvidencePanel("Dataset Scope & Limitations", data.limitations || [])}
      </div>
    </section>
  `;

  bindEvidenceToggles(container);

  document.getElementById("overview-go-monitoring")?.addEventListener("click", () => handlers.navigate("monitoring"));
  document.getElementById("overview-go-causal")?.addEventListener("click", () => handlers.navigate("causal"));
  document.getElementById("overview-go-decisions")?.addEventListener("click", () => handlers.navigate("decisions"));

  const trend = data.recent_trends;
  const plotEl = document.getElementById("overview-trend-plot");
  const drawOverviewTrend = (scalePref) => {
    if (!(trend && plotEl && window.Plotly)) return;
    const entries = Object.entries(trend.series || {}).slice(0, 4);
    const { traces, useNormalized } = buildMultiSensorTraces(trend.x, entries, health.primary_readings, scalePref, TRACE_COLORS);
    const activeScale = useNormalized ? "z" : "raw";
    container.querySelectorAll("[data-ov-scale]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-ov-scale") === activeScale);
    });
    window.Plotly.newPlot(
      plotEl,
      traces,
      createPlotlyLayout({
        margin: { t: 62, r: 24, b: 48, l: 60 },
        xaxis: { title: trend.x_axis_name || "Index" },
        yaxis: { title: useNormalized ? "Standardized (z)" : "Sensor Value" },
        legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0, xanchor: "left", font: { size: 11 } },
      }),
      { responsive: true, displayModeBar: false }
    );
  };
  drawOverviewTrend("auto");
  container.querySelectorAll("[data-ov-scale]").forEach((btn) => {
    btn.addEventListener("click", () => drawOverviewTrend(btn.getAttribute("data-ov-scale")));
  });
}
