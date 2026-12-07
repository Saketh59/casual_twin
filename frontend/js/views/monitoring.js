/**
 * Machine Monitoring & Sensor Telemetry View
 * Light-theme telemetry trend charts, baseline separation, and signal trust checks.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import {
  bindEvidenceToggles,
  buildMultiSensorTraces,
  CHART_COLORS,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  originBadge,
  statusBadge,
} from "../components.js?v=20261207r6";

export async function renderMonitoringView(container, state) {
  const pos = state.recordPos ?? 0;

  const trendQuery = {};
  if (state.datasetId === "uci_hydraulic_447") {
    if (state.hydraulicTrendMode !== "all_cycles") {
      trendQuery.hydraulic_cycle_id = String(state.hydraulicCycleId || Math.max(1, Math.min(2205, pos + 1)));
    }
  } else if (state.datasetId === "tep_benchmark") {
    trendQuery.tep_fault_id = String(state.monitoringTepFault ?? 4);
    trendQuery.tep_split = "test";
  } else {
    trendQuery.ai4i_limit = "400";
  }

  const [summary, record, trends] = await Promise.all([
    ApiClient.getMonitoringSummary(state.datasetId),
    ApiClient.getOverview(state.datasetId, state.taskName, pos),
    ApiClient.getMonitoringTrends(state.datasetId, trendQuery),
  ]);

  const health = record.machine_health || {};
  const sep = summary.separation_check || {};
  const statusDist = summary.status_distribution || {};
  const baselines = summary.sensor_baselines || {};
  const trustMap = summary.sensor_trust || {};

  let modeControls = "";
  if (state.datasetId === "uci_hydraulic_447") {
    const mode = state.hydraulicTrendMode || "within_cycle";
    const cycVal = state.hydraulicCycleId || Math.max(1, Math.min(2205, (record.record_pos ?? 0) + 1));
    modeControls = `
      <div class="toolbar-group">
        <button type="button" class="pill-btn ${mode === "within_cycle" ? "active" : ""}" data-hyd-mode="within_cycle">
          Within-Cycle 1 Hz (60 s)
        </button>
        <button type="button" class="pill-btn ${mode === "all_cycles" ? "active" : ""}" data-hyd-mode="all_cycles">
          Cycle Index (2,205 Cycles)
        </button>
        ${
          mode === "within_cycle"
            ? `<label class="control-group" style="flex-direction:row;align-items:center;gap:6px;">
                 <span class="control-label">Cycle</span>
                 <input type="number" id="mon-hyd-cycle" class="number-input" min="1" max="2205" value="${cycVal}" />
               </label>`
            : ""
        }
      </div>
    `;
  } else if (state.datasetId === "tep_benchmark") {
    const fid = state.monitoringTepFault ?? 4;
    const opts = Array.from({ length: 22 }, (_, i) => {
      const label = i === 0 ? "Fault 0 (Normal)" : `Fault ${i}`;
      return `<option value="${i}" ${i === fid ? "selected" : ""}>${label}</option>`;
    }).join("");
    modeControls = `
      <label class="control-group" style="flex-direction:row;align-items:center;gap:6px;">
        <span class="control-label">TEP Scenario</span>
        <select id="mon-tep-fault" class="select-input">${opts}</select>
      </label>
    `;
  }

  const channelRows = Object.entries(baselines)
    .slice(0, 17)
    .map(([ch, b]) => {
      const liveReading = (health.primary_readings || {})[ch];
      const abnMatch = (health.abnormal_sensors || []).find((a) => a.channel === ch);
      const valDisplay = liveReading
        ? `${liveReading.value}`
        : abnMatch
        ? `${abnMatch.actual_value}`
        : "—";
      const zDisplay = liveReading
        ? `${liveReading.z_score >= 0 ? "+" : ""}${liveReading.z_score}`
        : abnMatch
        ? `${abnMatch.z_score >= 0 ? "+" : ""}${abnMatch.z_score}`
        : "—";
      const sevLabel = liveReading
        ? liveReading.severity === "Normal"
          ? "Healthy"
          : liveReading.severity
        : abnMatch
        ? abnMatch.severity
        : "Baseline";
      const trInfo = trustMap[ch];
      const trustHtml = trInfo
        ? `<span class="badge ${trInfo.trust_label === "Trusted" ? "status-healthy" : trInfo.trust_label === "Degraded" ? "status-attention" : "status-critical"}" title="Missing: ${trInfo.missing_pct}% | Flatline: ${trInfo.flatline_pct}% | Outliers: ${trInfo.extreme_outlier_pct}%">${escapeHtml(trInfo.trust_label)} (${Math.round(Number(trInfo.trust_score) * 100)}%)</span>`
        : `<span class="badge badge-evidence">Verified</span>`;

      return `
        <tr>
          <td><strong>${escapeHtml(b.label)}</strong><br/><span class="mono" style="color:var(--text-muted);font-size:11px;">${escapeHtml(ch)}</span></td>
          <td>${escapeHtml(b.category)}</td>
          <td class="mono">${escapeHtml(valDisplay)} ${escapeHtml(b.unit || "")}</td>
          <td class="mono">${escapeHtml(Number(b.baseline_median).toFixed(3))} ${escapeHtml(b.unit || "")}</td>
          <td class="mono">[${escapeHtml(Number(b.global_q05).toFixed(2))}, ${escapeHtml(Number(b.global_q95).toFixed(2))}]</td>
          <td class="mono">${escapeHtml(zDisplay)}</td>
          <td>${sevLabel === "Baseline" ? '<span class="badge badge-evidence">Tracked</span>' : statusBadge(sevLabel)}</td>
          <td>${trustHtml}</td>
        </tr>
      `;
    })
    .join("");

  container.innerHTML = `
    <section class="kpi-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Active Sample Condition</h2>
          ${statusBadge(health.status)}
        </div>
        <div class="metric-hero mono">${escapeHtml(health.anomaly_index)} <span style="font-size:13px;font-weight:500;color:var(--text-secondary);">index</span></div>
        <p class="card-summary">Record <span class="mono">${escapeHtml(record.record_id)}</span> &middot; ${originBadge(summary.data_origin_type)}</p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Baseline vs. Fault Separation</h2>
          <span class="badge badge-evidence">${escapeHtml(summary.monitored_channel_count)} Channels</span>
        </div>
        <div class="metric-hero mono" style="font-size:22px;">
          ${escapeHtml(sep.baseline_mean_anomaly_index)} &rarr; ${escapeHtml(sep.fault_mean_anomaly_index)}
        </div>
        <p class="card-summary">
          Healthy baseline mean index vs. ${escapeHtml(sep.fault_subset_label || "fault subset")}.
        </p>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Healthy Baseline Reference</h2>
          <span class="badge badge-real">${escapeHtml(summary.baseline_row_count || 0)} Normal Rows</span>
        </div>
        <p class="card-summary" style="color:var(--text-primary);margin-top:6px;">
          ${escapeHtml(summary.baseline_description)}
        </p>
      </article>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Multi-Sensor Telemetry</h2>
            <p class="card-summary">${escapeHtml(trends.x_axis_label || "")}</p>
          </div>
          <div class="toolbar-group">
            ${modeControls}
            <div class="toolbar-group" id="mon-scale-toggles">
              <button type="button" class="pill-btn" data-mon-scale="z">Normalized (z)</button>
              <button type="button" class="pill-btn" data-mon-scale="raw">Raw Units</button>
            </div>
          </div>
        </div>
        <div id="mon-telemetry-plot" class="plot-box"></div>
      </article>

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Dataset Operating Status Distribution</h2>
            <p class="card-summary">${Number(summary.row_count || 0).toLocaleString()} evaluated observations</p>
          </div>
          <span class="badge badge-evidence">Fleet Breakdown</span>
        </div>
        <div id="mon-status-plot" class="plot-box"></div>
      </article>
    </section>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Sensor Baselines, Readings &amp; Signal Trust (${escapeHtml(record.record_id)})</h2>
          <p class="card-summary">Signal trust scores reflect empirical missingness, stuck-flatline ratios, and outlier rates.</p>
        </div>
        <span class="badge badge-evidence">${Object.keys(baselines).length} Monitored</span>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Variable</th>
              <th>Category</th>
              <th>Current Value</th>
              <th>Baseline Median</th>
              <th>Observed 5%–95%</th>
              <th>z-score</th>
              <th>Condition</th>
              <th>Signal Trust</th>
            </tr>
          </thead>
          <tbody>${channelRows}</tbody>
        </table>
      </div>
    </section>

    ${createEvidencePanel("Baseline & Anomaly Score Methodology", [
      `Baseline: ${summary.baseline_description}.`,
      "Anomaly index is the RMS deviation of the top 5 standardized sensors relative to the healthy baseline median.",
    ])}
  `;

  bindEvidenceToggles(container);

  const renderTelemetryChart = (scalePref) => {
    if (!window.Plotly) return;
    const plotEl = document.getElementById("mon-telemetry-plot");
    const entries = Object.entries(trends.series || {}).slice(0, 5);
    const { traces, useNormalized } = buildMultiSensorTraces(
      trends.x,
      entries,
      baselines,
      scalePref,
      CHART_COLORS
    );
    const activeScale = useNormalized ? "z" : "raw";
    container.querySelectorAll("[data-mon-scale]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-mon-scale") === activeScale);
    });
    if (trends.anomaly_index) {
      traces.push({
        x: trends.x,
        y: trends.anomaly_index,
        type: "scatter",
        mode: "lines",
        name: "Anomaly Index",
        yaxis: "y2",
        line: { width: 2.1, dash: "dot", color: "#DC2626" },
      });
    }
    const legendRows = Math.ceil(traces.length / 2);
    const topMargin = Math.max(68, 38 + legendRows * 22);
    const layout = createPlotlyLayout({
      margin: { t: topMargin, r: 74, b: 48, l: 62 },
      xaxis: { title: trends.x_axis_name || "Index" },
      yaxis: { title: useNormalized ? "Deviation (z-score)" : "Sensor Value" },
      yaxis2: {
        title: { text: "Anomaly Index", standoff: 14, font: { color: "#DC2626", size: 12 } },
        tickfont: { color: "#DC2626", size: 11 },
        overlaying: "y",
        side: "right",
        automargin: true,
        gridcolor: "rgba(0,0,0,0)",
      },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0, xanchor: "left", font: { size: 11 } },
    });
    if (state.datasetId === "tep_benchmark" && (state.monitoringTepFault ?? 4) > 0) {
      layout.shapes = [
        {
          type: "line",
          x0: 480,
          x1: 480,
          y0: 0,
          y1: 1,
          xref: "x",
          yref: "paper",
          line: { color: "#D97706", width: 1.6, dash: "dash" },
        },
      ];
    }
    window.Plotly.newPlot(plotEl, traces, layout, { responsive: true, displayModeBar: false });
  };

  if (window.Plotly) {
    renderTelemetryChart(state.monitoringScaleMode || "auto");

    const statusOrder = ["Healthy", "Attention Required", "High Risk", "Critical"];
    const statusColors = ["#15803D", "#D97706", "#EA580C", "#DC2626"];
    window.Plotly.newPlot(
      document.getElementById("mon-status-plot"),
      [
        {
          x: statusOrder,
          y: statusOrder.map((s) => statusDist[s] || 0),
          type: "bar",
          marker: { color: statusColors },
        },
      ],
      createPlotlyLayout({
        margin: { t: 28, r: 20, b: 46, l: 58 },
        yaxis: { title: "Observation Count" },
      }),
      { responsive: true, displayModeBar: false }
    );
  }

  container.querySelectorAll("[data-mon-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.monitoringScaleMode = btn.getAttribute("data-mon-scale");
      renderTelemetryChart(state.monitoringScaleMode);
    });
  });
  container.querySelectorAll("[data-hyd-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.hydraulicTrendMode = btn.getAttribute("data-hyd-mode");
      renderMonitoringView(container, state);
    });
  });
  document.getElementById("mon-hyd-cycle")?.addEventListener("change", (e) => {
    state.hydraulicCycleId = Math.max(1, Math.min(2205, Number.parseInt(e.target.value, 10) || 1));
    renderMonitoringView(container, state);
  });
  document.getElementById("mon-tep-fault")?.addEventListener("change", (e) => {
    state.monitoringTepFault = Number.parseInt(e.target.value, 10) || 0;
    renderMonitoringView(container, state);
  });
}
