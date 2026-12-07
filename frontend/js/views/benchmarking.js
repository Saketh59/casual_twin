/**
 * Stress Testing, Benchmarking, Dynamic Drift & Fault Injection View
 * Light-theme performance charts, model validation tables, drift detector, and interactive fault lab.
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

function buildDriftAndFaultLabHtml(drift, channels) {
  const predDrift = drift?.prediction_drift;
  const chRows = (drift?.channel_drifts || [])
    .slice(0, 10)
    .map(
      (d) => `
        <tr>
          <td><strong>${escapeHtml(d.feature)}</strong></td>
          <td class="mono">${Number(d.psi).toFixed(4)}</td>
          <td class="mono">${Number(d.ks_stat).toFixed(3)} (p=${Number(d.ks_p_value).toExponential(1)})</td>
          <td class="mono">${d.mean_shift_sigma >= 0 ? "+" : ""}${Number(d.mean_shift_sigma).toFixed(2)}&sigma;</td>
          <td>${statusBadge(d.status)}</td>
        </tr>
      `
    )
    .join("");

  const chOpts = (channels || [])
    .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
    .join("");

  return `
    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Dynamic Feature &amp; Model Drift Monitor</h2>
            <p class="card-summary">${escapeHtml(drift?.reference_label || "Reference")} &rarr; ${escapeHtml(drift?.current_label || "Holdout")}</p>
          </div>
          ${statusBadge(drift?.overall_status || "Attention Required")}
        </div>
        ${
          predDrift
            ? `<div class="sensor-list" style="margin-bottom:12px;">
                 <div class="sensor-row">
                   <span class="sensor-name">Prediction Score Mean Shift</span>
                   <span class="sensor-val">${(predDrift.ref_mean_probability * 100).toFixed(1)}% &rarr; ${(predDrift.cur_mean_probability * 100).toFixed(1)}% (PSI=${predDrift.prediction_psi})</span>
                 </div>
               </div>`
            : ""
        }
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>PSI</th>
                <th>KS Stat</th>
                <th>Mean Shift</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>${chRows || '<tr><td colspan="5" class="card-summary">No drift metrics available.</td></tr>'}</tbody>
          </table>
        </div>
      </article>

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Interactive Automated Fault Injection Lab</h2>
            <p class="card-summary">Inject synthetic sensor perturbations onto holdout records to measure model resilience.</p>
          </div>
          <span class="badge badge-evidence">On-Demand Stress</span>
        </div>
        <div class="form-grid" style="margin-top:8px;">
          <label class="control-group">
            <span class="control-label">Fault Type</span>
            <select id="fi-type-select" class="select-input">
              <option value="spike_outliers" selected>Spike Outliers (12% rows)</option>
              <option value="gaussian_noise">Gaussian Sensor Noise</option>
              <option value="frozen_sensor">Frozen / Stuck Sensor</option>
              <option value="bias_drift">Calibration Bias Drift</option>
              <option value="sensor_dropout">Sensor Dropout (Missing NaN)</option>
            </select>
          </label>
          <label class="control-group">
            <span class="control-label">Target Channel</span>
            <select id="fi-channel-select" class="select-input">
              <option value="all" selected>All Numeric Model Sensors</option>
              ${chOpts}
            </select>
          </label>
          <label class="control-group">
            <span class="control-label">Severity (&sigma; / intensity)</span>
            <input type="number" id="fi-severity-input" class="text-input" min="0.1" max="3.0" step="0.1" value="0.5" style="min-width:110px;" />
          </label>
          <div style="display:flex;align-items:flex-end;">
            <button type="button" class="btn-primary" id="fi-run-btn" style="width:100%;">Run Fault Injection</button>
          </div>
        </div>
        <div id="fi-result-box" style="margin-top:14px;">
          <p class="card-summary">Select parameters above and click <strong>Run Fault Injection</strong> to compare clean vs. perturbed performance.</p>
        </div>
      </article>
    </section>
  `;
}

function bindFaultInjectionControls(container, state) {
  const runBtn = document.getElementById("fi-run-btn");
  const box = document.getElementById("fi-result-box");
  if (!runBtn || !box) return;
  runBtn.addEventListener("click", async () => {
    const faultType = document.getElementById("fi-type-select")?.value || "spike_outliers";
    const channel = document.getElementById("fi-channel-select")?.value || "all";
    const severity = Number(document.getElementById("fi-severity-input")?.value || 0.5);
    runBtn.disabled = true;
    runBtn.textContent = "Injecting...";
    try {
      const res = await ApiClient.runFaultInjection(state.datasetId, {
        fault_type: faultType,
        severity,
        target_channel: channel,
        task_name: state.taskName,
      });
      if (res.supervised) {
        box.innerHTML = `
          <div class="kv-grid">
            <div class="kv-item">
              <div class="kv-label">PR-AUC (Clean &rarr; Injected)</div>
              <div class="kv-value mono">${res.clean_metrics.pr_auc.toFixed(4)} &rarr; ${res.injected_metrics.pr_auc.toFixed(4)} (${res.pr_auc_delta >= 0 ? "+" : ""}${res.pr_auc_delta.toFixed(4)})</div>
            </div>
            <div class="kv-item">
              <div class="kv-label">F1 Score (Clean &rarr; Injected)</div>
              <div class="kv-value mono">${res.clean_metrics.f1.toFixed(4)} &rarr; ${res.injected_metrics.f1.toFixed(4)} (${res.f1_delta >= 0 ? "+" : ""}${res.f1_delta.toFixed(4)})</div>
            </div>
            <div class="kv-item">
              <div class="kv-label">False Alarm Rate Shift</div>
              <div class="kv-value mono">${(res.clean_metrics.false_alarm_rate * 100).toFixed(2)}% &rarr; ${(res.injected_metrics.false_alarm_rate * 100).toFixed(2)}%</div>
            </div>
            <div class="kv-item">
              <div class="kv-label">Mean Predicted Risk Shift</div>
              <div class="kv-value mono">${res.mean_risk_shift >= 0 ? "+" : ""}${(res.mean_risk_shift * 100).toFixed(2)} pts</div>
            </div>
          </div>
          <p class="card-summary" style="margin-top:8px;">${escapeHtml(res.scientific_note)}</p>
        `;
      } else {
        box.innerHTML = `
          <div class="kv-grid">
            <div class="kv-item">
              <div class="kv-label">Mean Anomaly Risk Shift</div>
              <div class="kv-value mono">${(res.clean_mean_risk * 100).toFixed(1)}% &rarr; ${(res.injected_mean_risk * 100).toFixed(1)}%</div>
            </div>
            <div class="kv-item">
              <div class="kv-label">Rank Stability (Spearman)</div>
              <div class="kv-value mono">${Number(res.rank_stability_spearman).toFixed(4)}</div>
            </div>
          </div>
          <p class="card-summary" style="margin-top:8px;">${escapeHtml(res.scientific_note)}</p>
        `;
      }
    } catch (err) {
      box.innerHTML = `<div class="modal-status error">${escapeHtml(err.message)}</div>`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Run Fault Injection";
    }
  });
}

export async function renderBenchmarkingView(container, state) {
  const [payload, drift, monSummary] = await Promise.all([
    ApiClient.getBenchmarking(state.datasetId, state.taskName),
    ApiClient.getDrift(state.datasetId, state.taskName).catch(() => null),
    ApiClient.getMonitoringSummary(state.datasetId).catch(() => null),
  ]);
  const channels = Object.keys(monSummary?.sensor_baselines || {});

  if (!payload.module12_benchmark && !payload.module13_robustness) {
    const promo = payload.promotion_decision || {};
    container.innerHTML = `
      <section class="onboarding-hero" style="flex-direction:column;align-items:flex-start;">
        <div class="toolbar-group">
          ${originBadge(payload.data_origin_type)}
          <span class="badge status-attention">Unsupervised Dataset</span>
        </div>
        <h2 style="margin:6px 0 4px;">Supervised Noise Curves Unavailable</h2>
        <p>${escapeHtml(promo.rationale || "Supervised stress curves require a labeled binary target column.")}</p>
      </section>
      ${buildDriftAndFaultLabHtml(drift, channels)}
    `;
    bindFaultInjectionControls(container, state);
    return;
  }

  const m12 = payload.module12_benchmark || {};
  const m13 = payload.module13_robustness || {};
  const promo = payload.promotion_decision || {};

  const baseSum = m13.baseline_summary || {};
  const enhSum = m13.enhanced_summary || {};
  const perSigma = m13.per_sigma_comparison || [];
  const subgroups = m12.subgroup_robustness || [];
  const dropouts = m12.sensor_dropout_stress || [];
  const prepExp = m13.preprocessing_experiment || [];
  const faultScenarios = m13.sensor_fault_scenarios || [];

  const promoBadge =
    promo.decision === "PROMOTE_ENHANCED_CANDIDATE"
      ? `<span class="badge status-healthy">PROMOTE ENHANCED</span>`
      : promo.decision === "NEEDS_MORE_VALIDATION"
      ? `<span class="badge status-attention">NEEDS MORE VALIDATION</span>`
      : `<span class="badge badge-evidence">KEEP BASELINE</span>`;

  const sigmaRows = perSigma
    .map(
      (r) => `
        <tr>
          <td class="mono">&sigma; = ${r.noise_sigma}</td>
          <td class="mono">${r.baseline_metrics.pr_auc.toFixed(4)} (${r.baseline_pr_auc_retention_pct.toFixed(1)}%)</td>
          <td class="mono">${r.enhanced_metrics.pr_auc.toFixed(4)} (${r.enhanced_pr_auc_retention_pct.toFixed(1)}%)</td>
          <td class="mono" style="font-weight:600;color:${r.pr_auc_improvement >= 0 ? "var(--status-healthy)" : "var(--status-critical)"};">${r.pr_auc_improvement >= 0 ? "+" : ""}${r.pr_auc_improvement.toFixed(4)}</td>
          <td class="mono">${(r.baseline_metrics.false_alarm_rate * 100).toFixed(2)}% &rarr; ${(r.enhanced_metrics.false_alarm_rate * 100).toFixed(2)}%</td>
        </tr>
      `
    )
    .join("");

  const subgroupRows = subgroups
    .map(
      (s) => `
        <tr>
          <td><strong>${escapeHtml(s.subgroup_name)}</strong></td>
          <td class="mono">${s.sample_count} (pos=${s.positive_count})</td>
          <td class="mono">${s.roc_auc !== null ? s.roc_auc.toFixed(4) : "N/A"}</td>
          <td class="mono">${s.pr_auc !== null ? s.pr_auc.toFixed(4) : "N/A"}</td>
          <td class="mono">${s.f1.toFixed(4)}</td>
        </tr>
      `
    )
    .join("");

  const prepRows = prepExp
    .map(
      (p) => `
        <tr>
          <td><strong>${escapeHtml(p.variant_name)}</strong></td>
          <td><span class="badge ${p.status === "evaluated" ? "status-healthy" : "status-critical"}">${escapeHtml(p.status)}</span></td>
          <td class="mono">${p.clean_pr_auc !== null ? p.clean_pr_auc.toFixed(4) : "—"}</td>
          <td class="mono">${p.noisy_025_pr_auc !== null ? p.noisy_025_pr_auc.toFixed(4) : "—"}</td>
          <td class="mono">${p.noisy_050_pr_auc !== null ? p.noisy_050_pr_auc.toFixed(4) : "—"}</td>
        </tr>
      `
    )
    .join("");

  const faultRows = faultScenarios
    .map(
      (f) => `
        <tr>
          <td><strong>${escapeHtml(f.scenario_name)}</strong><br/><span class="card-summary">${escapeHtml(f.description)}</span></td>
          <td><span class="badge ${f.status === "evaluated" ? "badge-evidence" : "status-attention"}">${escapeHtml(f.status)}</span></td>
          <td class="mono">${f.baseline_pr_auc !== null ? f.baseline_pr_auc.toFixed(4) : "N/A"}</td>
          <td class="mono">${f.enhanced_pr_auc !== null ? f.enhanced_pr_auc.toFixed(4) : "N/A"}</td>
          <td class="mono" style="font-weight:600;color:${(f.pr_auc_delta ?? 0) >= 0 ? "var(--status-healthy)" : "var(--status-critical)"};">${f.pr_auc_delta !== null ? `${f.pr_auc_delta >= 0 ? "+" : ""}${f.pr_auc_delta.toFixed(4)}` : "N/A"}</td>
        </tr>
      `
    )
    .join("");

  container.innerHTML = `
    <section class="hero-summary-card">
      <div class="card-header" style="margin-bottom:0;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
            ${promoBadge}
            ${originBadge(payload.data_origin_type)}
            <span class="badge badge-evidence">${escapeHtml(humanizeLabel(payload.task_name))}</span>
          </div>
          <h2 style="margin:0;font-size:18px;font-weight:700;color:var(--text-primary);">
            Stress Testing &amp; Model Promotion Policy
          </h2>
          <p class="card-summary" style="margin-top:4px;color:var(--text-secondary);">
            ${escapeHtml(promo.rationale || "Paired baseline vs. noise-resilient validation under standardized Gaussian noise, channel dropouts, and fault scenarios.")}
          </p>
        </div>
      </div>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Paired Gaussian Noise Stress Curve (&sigma; = 0.0 &rarr; 1.0)</h2>
          <span class="badge badge-evidence">Paired Test Realizations</span>
        </div>
        <div id="bench-noise-plot" class="plot-box"></div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Sensor-Channel Dropout Fragility</h2>
          <span class="badge badge-evidence">PR-AUC Drop When Frozen</span>
        </div>
        <div id="bench-dropout-plot" class="plot-box"></div>
      </article>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Per-Severity Baseline vs. Enhanced Comparison</h2>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Noise</th>
                <th>Baseline PR (Ret%)</th>
                <th>Enhanced PR (Ret%)</th>
                <th>PR Delta</th>
                <th>FAR (Base &rarr; Enh)</th>
              </tr>
            </thead>
            <tbody>${sigmaRows}</tbody>
          </table>
        </div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Empirical Subgroup &amp; Regime Robustness</h2>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Subgroup</th>
                <th>Samples</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
                <th>F1</th>
              </tr>
            </thead>
            <tbody>${subgroupRows}</tbody>
          </table>
        </div>
      </article>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Preprocessing &amp; Filtering Comparison</h2>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Variant</th>
                <th>Status</th>
                <th>Clean PR</th>
                <th>&sigma;=0.25 PR</th>
                <th>&sigma;=0.50 PR</th>
              </tr>
            </thead>
            <tbody>${prepRows}</tbody>
          </table>
        </div>
      </article>

      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Non-Gaussian Sensor Fault Scenarios</h2>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Scenario</th>
                <th>Status</th>
                <th>Base PR</th>
                <th>Enh PR</th>
                <th>Delta</th>
              </tr>
            </thead>
            <tbody>${faultRows}</tbody>
          </table>
        </div>
      </article>
    </section>

    ${buildDriftAndFaultLabHtml(drift, channels)}
  `;

  bindEvidenceToggles(container);
  bindFaultInjectionControls(container, state);

  if (window.Plotly) {
    if (perSigma.length) {
      window.Plotly.newPlot(
        document.getElementById("bench-noise-plot"),
        [
          {
            x: perSigma.map((p) => p.noise_sigma),
            y: perSigma.map((p) => p.baseline_metrics.pr_auc),
            type: "scatter",
            mode: "lines+markers",
            name: `Baseline (${baseSum.model_name})`,
            line: { color: "#64717D", width: 2.5 },
          },
          {
            x: perSigma.map((p) => p.noise_sigma),
            y: perSigma.map((p) => p.enhanced_metrics.pr_auc),
            type: "scatter",
            mode: "lines+markers",
            name: `Enhanced (${enhSum.model_name})`,
            line: { color: "#315CFF", width: 2.5 },
          },
        ],
        createPlotlyLayout({
          margin: { t: 54, r: 22, b: 48, l: 58 },
          xaxis: { title: "Gaussian Noise Severity (sigma)" },
          yaxis: { title: "Test PR-AUC", range: [0, 1.05] },
        }),
        { responsive: true, displayModeBar: false }
      );
    }

    if (dropouts.length) {
      const rev = [...dropouts].reverse();
      window.Plotly.newPlot(
        document.getElementById("bench-dropout-plot"),
        [
          {
            x: rev.map((d) => d.pr_auc_drop),
            y: rev.map((d) => d.dropped_group),
            type: "bar",
            orientation: "h",
            marker: { color: "#D97706" },
          },
        ],
        createPlotlyLayout({
          margin: { t: 20, r: 22, b: 44, l: 195 },
          xaxis: { type: "linear", title: "PR-AUC Drop When Frozen", rangemode: "tozero" },
          yaxis: { type: "category", automargin: true },
        }),
        { responsive: true, displayModeBar: false }
      );
    }
  }
}
