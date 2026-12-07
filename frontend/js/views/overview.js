/**
 * Operational Overview View — Enterprise Industrial Intelligence
 * Organizes verified data into:
 *   A. Operational Summary
 *   B. Machine Health & Trends
 *   C. Failure Prediction (Model Output vs. Real-World Caveat)
 *   D. Causal Intelligence & Quick Actions
 *   E. Recent Monitoring Activity & Alerts
 */

import {
  bindEvidenceToggles,
  buildMultiSensorTraces,
  CHART_COLORS,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  humanizeLabel,
  originBadge,
  statusBadge,
} from "../components.js?v=20261207r6";

export function renderOverviewView(container, data, handlers) {
  const health = data.machine_health || {};
  const risk = data.failure_risk || {};
  const cause = data.suspected_cause || {};
  const action = data.recommended_action || {};
  const monSummary = handlers.monSummary || {};
  const predData = handlers.predData || {};
  const sampleQueue = handlers.sampleQueue || {};
  const queueItems = sampleQueue.items || [];
  const abnormal = health.abnormal_sensors || [];
  const statusDist = health.status_distribution || {};
  const promo = risk.promotion_decision || {};

  const activeProb =
    risk.promoted_enhanced_probability !== undefined && risk.promoted_enhanced_probability !== null
      ? risk.promoted_enhanced_probability
      : risk.predicted_probability;
  const probPct = activeProb !== undefined ? `${(activeProb * 100).toFixed(1)}%` : "N/A";

  const activeModelName =
    promo.decision === "PROMOTE_ENHANCED_CANDIDATE" && risk.promoted_enhanced_model
      ? humanizeLabel(risk.promoted_enhanced_model)
      : humanizeLabel(risk.model_name || "model");

  const comp = predData.comparison || {};
  const bestRow = (comp.models || []).find((m) => m.model_name === comp.best_model_name) || (comp.models || [])[0];
  const modelPerfText = bestRow && bestRow.pr_auc !== undefined
    ? `Holdout PR-AUC ${Number(bestRow.pr_auc).toFixed(3)}`
    : predData.compatibility_status
    ? humanizeLabel(predData.compatibility_status)
    : "Evaluated";

  const channelCount =
    monSummary.monitored_channel_count ??
    Object.keys(health.primary_readings || {}).length ??
    0;

  const topWarning = abnormal.length
    ? `${abnormal[0].label}: ${abnormal[0].actual_value} ${abnormal[0].unit || ""} (z = ${abnormal[0].z_score >= 0 ? "+" : ""}${abnormal[0].z_score})`
    : "All monitored channels within healthy baseline envelope";

  const readingRows = Object.entries(health.primary_readings || {})
    .slice(0, 6)
    .map(
      ([ch, info]) => `
        <div class="sensor-row">
          <div>
            <span class="sensor-name">${escapeHtml(info.label || ch)}</span>
            <span class="mono" style="color:var(--text-muted);font-size:11px;margin-left:6px;">${escapeHtml(ch)}</span>
          </div>
          <span class="sensor-val">${escapeHtml(info.value)} ${escapeHtml(info.unit || "")}</span>
        </div>
      `
    )
    .join("");

  // Build authentic Recent Activity items strictly from verified API outputs
  const activityItems = [];
  abnormal.slice(0, 3).forEach((abn) => {
    const dotColor = abn.severity === "Critical" ? "red" : "amber";
    activityItems.push({
      dot: dotColor,
      title: `Sensor Deviation: ${abn.label}`,
      detail: `Observed ${abn.actual_value} ${abn.unit || ""} (z = ${abn.z_score >= 0 ? "+" : ""}${abn.z_score}) in sample ${data.record_id}.`,
      badge: statusBadge(abn.severity),
    });
  });

  if (!abnormal.length) {
    activityItems.push({
      dot: "green",
      title: `Baseline Envelope Verified (${data.record_id})`,
      detail: "No abnormal channel excursions detected relative to documented healthy baseline bounds.",
      badge: statusBadge("Healthy"),
    });
  }

  const critCount = Number(statusDist.Critical || 0) + Number(statusDist["High Risk"] || 0);
  activityItems.push({
    dot: critCount > 0 ? "amber" : "blue",
    title: "Dataset Fleet Condition Distribution",
    detail: `${Number(statusDist.Healthy || 0).toLocaleString()} Healthy · ${Number(statusDist["Attention Required"] || 0).toLocaleString()} Attention · ${critCount.toLocaleString()} High-Risk/Critical records.`,
    badge: `<span class="badge badge-evidence">Monitoring Audit</span>`,
  });

  activityItems.push({
    dot: "blue",
    title: "Intervention Gate & Safety Status",
    detail: action.summary || "Automated maintenance prescriptions remain gated until controlled intervention records exist.",
    badge: `<span class="badge status-attention">Validation Required</span>`,
  });

  const activityHtml = activityItems
    .map(
      (item) => `
        <div class="activity-item">
          <span class="activity-dot ${item.dot}" aria-hidden="true"></span>
          <div style="flex:1;min-width:0;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <strong style="font-size:13px;color:var(--text-primary);">${escapeHtml(item.title)}</strong>
              ${item.badge}
            </div>
            <p class="card-summary" style="margin-top:3px;">${escapeHtml(item.detail)}</p>
          </div>
        </div>
      `
    )
    .join("");

  container.innerHTML = `
    <!-- A. Operational Summary -->
    <section class="hero-summary-card" aria-label="Operational Summary">
      <div class="hero-top-row">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <span class="badge badge-highlight">Operational Summary</span>
            ${originBadge(data.data_origin_type)}
            ${statusBadge(health.status)}
          </div>
          <h2 style="margin:0;font-size:21px;font-weight:700;letter-spacing:-0.02em;color:var(--text-primary);">
            ${escapeHtml(data.dataset_name)}
          </h2>
          <p class="card-summary" style="margin-top:4px;">
            Inspecting sample <span class="mono" style="color:var(--text-primary);font-weight:600;">${escapeHtml(data.record_id)}</span>
            for target <strong>${escapeHtml(humanizeLabel(data.task_name))}</strong>.
          </p>
        </div>

        <div class="toolbar-group">
          <button type="button" class="btn-secondary" id="overview-go-monitoring">Machine Monitoring</button>
          <button type="button" class="btn-primary" id="overview-go-whatif">Open What-If Simulator</button>
        </div>
      </div>

      <div class="hero-metrics-strip">
        <div class="hero-stat">
          <div class="hero-stat-label">Machine Status</div>
          <div class="hero-stat-value">${escapeHtml(health.status || "Unknown")}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Observations</div>
          <div class="hero-stat-value mono">${Number(data.row_count || 0).toLocaleString()}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Monitored Sensors</div>
          <div class="hero-stat-value mono">${escapeHtml(channelCount)} channels</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Predictive Model</div>
          <div class="hero-stat-value">${escapeHtml(activeModelName)}</div>
        </div>
        <div class="hero-stat">
          <div class="hero-stat-label">Model Status</div>
          <div class="hero-stat-value mono">${escapeHtml(modelPerfText)}</div>
        </div>
      </div>
    </section>

    ${
      queueItems.length
        ? `<section class="card" id="flagged-queue-panel" aria-label="Flagged & High-Risk Samples Queue">
             <div class="card-header">
               <div>
                 <h2 class="card-title">Flagged &amp; High-Risk Samples Quick-Jump Queue</h2>
                 <p class="card-summary">${escapeHtml(sampleQueue.scientific_note || "Click any critical, warning, or healthy anchor observation to inspect telemetry or simulate What-If sensitivity.")}</p>
               </div>
               <span class="badge badge-evidence">${queueItems.length} Prioritized Samples</span>
             </div>
             <div class="queue-grid">
               ${queueItems
                 .map((item) => {
                   const isActive = Number(item.record_pos) === Number(data.record_pos);
                   const scorePct = `${(Number(item.predicted_probability || 0) * 100).toFixed(1)}%`;
                   const devTxt = item.top_deviating_channel
                     ? `${item.top_deviating_channel} (z=${item.top_deviation_z >= 0 ? "+" : ""}${item.top_deviation_z})`
                     : "Within baseline";
                   return `
                     <div class="queue-chip ${isActive ? "active" : ""}" data-queue-pos="${item.record_pos}">
                       <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                         <strong class="mono" style="font-size:12.5px;color:var(--text-primary);">${escapeHtml(item.record_id)} <span style="color:var(--text-muted);font-weight:500;">(#${item.record_pos})</span></strong>
                         ${statusBadge(item.status)}
                       </div>
                       <div style="display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--text-secondary);margin-top:6px;">
                         <span>Risk score: <strong class="mono" style="color:var(--text-primary);">${escapeHtml(scorePct)}</strong></span>
                         <span>Index: <strong class="mono" style="color:var(--text-primary);">${escapeHtml(item.anomaly_index)}</strong></span>
                       </div>
                       <div style="font-size:11px;color:var(--text-muted);margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(devTxt)}">
                         ${escapeHtml(devTxt)}
                       </div>
                       <div style="display:flex;gap:6px;margin-top:8px;">
                         <button type="button" class="pill-btn ${isActive ? "active" : ""}" data-jump-pos="${item.record_pos}" style="flex:1;padding:4px 8px;font-size:11px;">${isActive ? "Inspecting" : "Inspect"}</button>
                         <button type="button" class="pill-btn" data-jump-whatif="${item.record_pos}" style="padding:4px 8px;font-size:11px;" title="Open in What-If Simulator">What-If</button>
                       </div>
                     </div>
                   `;
                 })
                 .join("")}
             </div>
           </section>`
        : ""
    }

    <!-- B (Health KPI), C (Failure Prediction), D (Causal Intelligence) -->
    <section class="kpi-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Machine Health &amp; Anomaly</h2>
          ${statusBadge(health.status)}
        </div>
        <div class="metric-hero mono">${escapeHtml(health.anomaly_index)} <span style="font-size:13px;font-weight:500;color:var(--text-secondary);">RMS deviation</span></div>
        <p class="card-summary" style="margin-top:4px;">${escapeHtml(topWarning)}</p>
        <p class="card-summary" style="margin-top:6px;">
          ${abnormal.length} abnormal sensor${abnormal.length === 1 ? "" : "s"} flagged in current sample.
        </p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Failure Prediction (${escapeHtml(humanizeLabel(data.task_name))})</h2>
          ${statusBadge(risk.risk_label)}
        </div>
        <div class="metric-hero mono">${escapeHtml(probPct)}</div>
        <p class="card-summary" style="margin-top:4px;">
          Model risk score from <strong>${escapeHtml(activeModelName)}</strong> — classification estimate on learned features, not a calibrated real-world probability guarantee.
        </p>
        <div style="margin-top:12px;">
          <button type="button" class="btn-secondary" id="overview-go-prediction">Inspect SHAP &amp; Model XAI</button>
        </div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Causal Intelligence</h2>
          <span class="badge badge-evidence">${escapeHtml(cause.status === "candidate_available" ? "Temporal Candidate" : "Statistical Only")}</span>
        </div>
        <p class="card-summary" style="color:var(--text-primary);line-height:1.5;margin-bottom:12px;">
          ${escapeHtml(cause.summary)}
        </p>
        <div class="toolbar-group">
          <button type="button" class="btn-secondary" id="overview-go-causal">Explore Causal Graph</button>
          <button type="button" class="btn-secondary" id="overview-go-decisions">Intervention Gate</button>
        </div>
      </article>
    </section>

    <!-- B2 Historical Trends + Sensor Readings -->
    <section class="overview-split">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Machine Sensor Trends</h2>
            <p class="card-summary">${escapeHtml(data.recent_trends?.x_axis_label || "")}</p>
          </div>
          <div class="toolbar-group">
            <button type="button" class="pill-btn" data-ov-scale="z">Normalized (z)</button>
            <button type="button" class="pill-btn" data-ov-scale="raw">Raw</button>
            <button type="button" class="btn-secondary" id="overview-go-monitoring-2">Full Telemetry</button>
          </div>
        </div>
        <div id="overview-trend-plot" class="plot-box"></div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Key Sensor Measurements (${escapeHtml(data.record_id)})</h2>
          <span class="badge badge-evidence">${Object.keys(health.primary_readings || {}).length} Active</span>
        </div>
        <div class="sensor-list">${readingRows || '<p class="card-summary">No primary channels recorded.</p>'}</div>
      </article>
    </section>

    <!-- E. Recent Activity & Scope -->
    <section class="overview-split">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Recent Monitoring Activity &amp; Alerts</h2>
          <span class="badge badge-evidence">Verified Signals</span>
        </div>
        <div class="activity-list">${activityHtml}</div>
      </article>

      <article class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="card-header" style="margin-bottom:0;">
          <h2 class="card-title">Dataset Provenance &amp; Limitations</h2>
          ${originBadge(data.data_origin_type)}
        </div>
        ${createEvidencePanel("View Scope, Assumptions & Limitations", data.limitations || [])}
      </article>
    </section>
  `;

  bindEvidenceToggles(container);

  document.getElementById("overview-go-monitoring")?.addEventListener("click", () => handlers.navigate("monitoring"));
  document.getElementById("overview-go-monitoring-2")?.addEventListener("click", () => handlers.navigate("monitoring"));
  document.getElementById("overview-go-whatif")?.addEventListener("click", () => handlers.navigate("whatif"));
  document.getElementById("overview-go-prediction")?.addEventListener("click", () => handlers.navigate("prediction"));
  document.getElementById("overview-go-causal")?.addEventListener("click", () => handlers.navigate("causal"));
  document.getElementById("overview-go-decisions")?.addEventListener("click", () => handlers.navigate("decisions"));

  container.querySelectorAll("[data-jump-pos]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      handlers.jumpToSample?.(btn.getAttribute("data-jump-pos"));
    });
  });
  container.querySelectorAll("[data-jump-whatif]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      handlers.jumpToSample?.(btn.getAttribute("data-jump-whatif"), "whatif");
    });
  });

  const trend = data.recent_trends;
  const plotEl = document.getElementById("overview-trend-plot");
  const drawOverviewTrend = (scalePref) => {
    if (!(trend && plotEl && window.Plotly)) return;
    const entries = Object.entries(trend.series || {}).slice(0, 4);
    const { traces, useNormalized } = buildMultiSensorTraces(
      trend.x,
      entries,
      health.primary_readings,
      scalePref,
      CHART_COLORS
    );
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
