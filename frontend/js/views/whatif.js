/**
 * Interactive What-If Sensitivity Simulator View
 * Bounded empirical controls, calibrated OOD reliability gating, and clear baseline vs. adjusted comparison.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  humanizeLabel,
  originBadge,
  showToast,
} from "../components.js?v=20261207r6";

export async function renderWhatIfView(container, state) {
  const pos = state.recordPos ?? 0;
  const [ctrlResp, overview] = await Promise.all([
    ApiClient.getWhatIfControls(state.datasetId, state.taskName, pos),
    ApiClient.getOverview(state.datasetId, state.taskName, pos),
  ]);

  const controls = ctrlResp.controls || [];
  const controlByFeature = Object.fromEntries(controls.map((c) => [c.feature, c]));
  const primaryReadings = overview.machine_health?.primary_readings || {};
  const abnormalSensors = overview.machine_health?.abnormal_sensors || [];

  const getInitialValue = (ctrl) => {
    if (ctrl.current_value !== undefined && ctrl.current_value !== null) {
      return Number(ctrl.current_value);
    }
    const p = primaryReadings[ctrl.feature];
    if (p && p.value !== undefined) return Number(p.value);
    const a = abnormalSensors.find((x) => x.channel === ctrl.feature);
    if (a && a.actual_value !== undefined) return Number(a.actual_value);
    return Number(ctrl.median_value);
  };

  const baselineValues = {};
  controls.forEach((c) => {
    const raw = getInitialValue(c);
    baselineValues[c.feature] = Math.min(c.max_value, Math.max(c.min_value, raw));
  });
  const proposedValues = { ...baselineValues };
  const touchedFeatures = new Set();

  const slidersHtml = controls
    .map((c) => {
      const val = proposedValues[c.feature];
      return `
        <div class="slider-row">
          <div class="slider-top">
            <span><strong>${escapeHtml(c.label)}</strong> <span class="mono" style="color:var(--text-muted);font-size:11px;">(${escapeHtml(c.feature)})</span></span>
            <span class="mono badge badge-evidence" id="whatif-val-${escapeHtml(c.feature)}" style="font-size:12px;">
              ${val.toFixed(2)} ${escapeHtml(c.unit || "")}
            </span>
          </div>
          <div class="slider-control-row">
            <input
              type="range"
              class="range-input"
              data-feature="${escapeHtml(c.feature)}"
              min="${c.min_value}"
              max="${c.max_value}"
              step="any"
              value="${val}"
              aria-label="${escapeHtml(c.label)}"
            />
            <input
              type="number"
              class="whatif-num-input mono"
              data-num-feature="${escapeHtml(c.feature)}"
              min="${c.min_value}"
              max="${c.max_value}"
              step="any"
              value="${val.toFixed(4)}"
              aria-label="${escapeHtml(c.label)} numeric value"
            />
          </div>
          <div class="slider-bounds mono">
            <span>Min: ${c.min_value}</span>
            <span>Actual: ${val.toFixed(2)}</span>
            <span>Max: ${c.max_value}</span>
          </div>
        </div>
      `;
    })
    .join("");

  const presets = ctrlResp.presets || {};
  const presetOrder = ["nominal_healthy", "boundary_stress", "ood_safety_gate"].filter((k) => presets[k]);
  const presetBarHtml = presetOrder.length
    ? `
      <div class="preset-bar" id="whatif-preset-bar">
        <span class="control-label" style="margin-right:4px;">Scenario Presets:</span>
        ${presetOrder
          .map((pk) => {
            const pr = presets[pk];
            return `<button type="button" class="pill-btn whatif-preset-btn" data-preset-id="${escapeHtml(pk)}" title="${escapeHtml(pr.description || "")}">${escapeHtml(pr.label)}</button>`;
          })
          .join("")}
      </div>
    `
    : "";

  container.innerHTML = `
    <section class="card">
      <div class="toolbar-row">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
            <span class="badge badge-evidence">Model Sensitivity Analysis (Non-Causal)</span>
            ${originBadge(ctrlResp.data_origin_type)}
          </div>
          <p class="card-summary" style="color:var(--text-primary);">
            Adjust operating inputs for <strong>${escapeHtml(humanizeLabel(ctrlResp.task_name))}</strong> around sample <span class="mono" style="font-weight:600;">${escapeHtml(overview.record_id)}</span>.
          </p>
        </div>
        <div class="toolbar-group">
          <button type="button" class="btn-secondary" id="whatif-reset-btn">Reset to Actual Values</button>
          <button type="button" class="btn-primary" id="whatif-run-btn">Evaluate Model Sensitivity</button>
        </div>
      </div>
      ${presetBarHtml}
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <h2 class="card-title">Empirical Operating Controls</h2>
          <span class="mono" style="font-size:12px;color:var(--text-secondary);">${controls.length} variables</span>
        </div>
        <div class="slider-list">${slidersHtml}</div>
      </article>

      <article class="card" id="whatif-results-panel">
        <div class="card-header">
          <h2 class="card-title">Before vs. After Sensitivity Output</h2>
          <span class="badge badge-evidence">Ready</span>
        </div>
        <p class="card-summary" style="margin-top:8px;">
          Move any slider to test a hypothetical input change, then click
          <strong>Evaluate Model Sensitivity</strong> to inspect how the trained model responds and whether the state remains inside training density.
        </p>
      </article>
    </section>
  `;

  function syncFeatureControl(feat, nextVal, { markTouched = true, updateNumberInput = true } = {}) {
    const c = controlByFeature[feat];
    if (!c || !Number.isFinite(nextVal)) return;
    const clamped = Math.min(c.max_value, Math.max(c.min_value, Number(nextVal)));
    proposedValues[feat] = clamped;
    if (markTouched) {
      if (Math.abs(clamped - baselineValues[feat]) > 1e-6) {
        touchedFeatures.add(feat);
      } else {
        touchedFeatures.delete(feat);
      }
    }
    const slider = container.querySelector(`input[data-feature="${CSS.escape(feat)}"]`);
    const numBox = container.querySelector(`input[data-num-feature="${CSS.escape(feat)}"]`);
    const readout = document.getElementById(`whatif-val-${feat}`);
    if (slider) slider.value = String(clamped);
    if (numBox && updateNumberInput) numBox.value = String(Number(clamped.toFixed(4)));
    if (readout) readout.textContent = `${clamped.toFixed(2)} ${c.unit || ""}`;
  }

  controls.forEach((c) => {
    const slider = container.querySelector(`input[data-feature="${CSS.escape(c.feature)}"]`);
    const numBox = container.querySelector(`input[data-num-feature="${CSS.escape(c.feature)}"]`);
    slider?.addEventListener("input", (e) => {
      container.querySelectorAll(".whatif-preset-btn").forEach((b) => b.classList.remove("active"));
      syncFeatureControl(c.feature, Number(e.target.value), { markTouched: true, updateNumberInput: true });
    });
    numBox?.addEventListener("input", (e) => {
      const parsed = Number(e.target.value);
      if (e.target.value !== "" && Number.isFinite(parsed)) {
        container.querySelectorAll(".whatif-preset-btn").forEach((b) => b.classList.remove("active"));
        syncFeatureControl(c.feature, parsed, { markTouched: true, updateNumberInput: false });
      }
    });
    numBox?.addEventListener("change", (e) => {
      const parsed = Number(e.target.value);
      const safeVal = Number.isFinite(parsed) ? parsed : baselineValues[c.feature];
      syncFeatureControl(c.feature, safeVal, { markTouched: true, updateNumberInput: true });
    });
  });

  function resetAllControlsToActual() {
    touchedFeatures.clear();
    container.querySelectorAll(".whatif-preset-btn").forEach((b) => b.classList.remove("active"));
    controls.forEach((c) => {
      syncFeatureControl(c.feature, baselineValues[c.feature], { markTouched: false, updateNumberInput: true });
    });
  }

  document.getElementById("whatif-reset-btn")?.addEventListener("click", () => {
    resetAllControlsToActual();
    const resultsPanel = document.getElementById("whatif-results-panel");
    if (resultsPanel) {
      resultsPanel.innerHTML = `
        <div class="card-header">
          <h2 class="card-title">Before vs. After Sensitivity Output</h2>
          <span class="badge badge-evidence">Ready</span>
        </div>
        <p class="card-summary" style="margin-top:8px;">
          Controls reset to actual sample values. Move any slider and click
          <strong>Evaluate Model Sensitivity</strong> to inspect how the trained model responds.
        </p>
      `;
    }
  });

  container.querySelectorAll(".whatif-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-preset-id");
      const preset = presets[pid];
      if (!preset) return;
      resetAllControlsToActual();
      btn.classList.add("active");
      Object.entries(preset.proposed_values || {}).forEach(([feat, val]) => {
        if (controlByFeature[feat]) {
          syncFeatureControl(feat, Number(val), { markTouched: true, updateNumberInput: true });
        }
      });
      document.getElementById("whatif-run-btn")?.click();
    });
  });

  document.getElementById("whatif-run-btn")?.addEventListener("click", async () => {
    const resultsPanel = document.getElementById("whatif-results-panel");
    resultsPanel.innerHTML = `<p class="card-summary">Evaluating trained predictive model...</p>`;

    const changedPayload = {};
    touchedFeatures.forEach((feat) => {
      const val = proposedValues[feat];
      if (Math.abs(val - baselineValues[feat]) > 1e-6) {
        changedPayload[feat] = val;
      }
    });

    try {
      const res = await ApiClient.simulateWhatIf(state.datasetId, {
        record_pos: overview.record_pos,
        proposed_values: changedPayload,
        task_name: state.taskName,
      });

      const basePct = (res.baseline_probability * 100).toFixed(1);
      const adjPct = (res.adjusted_probability * 100).toFixed(1);
      const deltaPct = (res.delta_probability * 100).toFixed(1);
      const reliability =
        res.prediction_reliability ||
        (res.extrapolation_warning ? "unreliable_out_of_distribution" : "in_domain");
      const isUnreliable = reliability === "unreliable_out_of_distribution";
      const isCaution = reliability === "caution_partial_shift";
      const isInDomainFixedCorr = isCaution && !res.extrapolation_warning;
      const isBoundaryCaution = isCaution && Boolean(res.extrapolation_warning);

      const expMode = res.experiment_mode || "baseline_unchanged";
      const expModeBadge =
        expMode === "independent_single_variable"
          ? `<span class="badge badge-evidence">Independent Single-Variable Sensitivity</span>`
          : expMode === "coordinated_multi_variable"
          ? `<span class="badge badge-evidence">Coordinated Multi-Variable Scenario</span>`
          : `<span class="badge badge-evidence">Baseline Snapshot</span>`;

      const relBadge = isUnreliable
        ? `<span class="badge status-critical">Unreliable &middot; Out of Distribution</span>`
        : isInDomainFixedCorr
        ? `<span class="badge badge-evidence">In-Domain &middot; Correlated Variables Fixed</span>`
        : isBoundaryCaution
        ? `<span class="badge status-attention">Caution &middot; Near Boundary</span>`
        : `<span class="badge status-healthy">In-Domain Support</span>`;

      const adjColor = isUnreliable
        ? "var(--status-attention)"
        : isBoundaryCaution
        ? res.delta_probability <= 0
          ? "var(--status-attention)"
          : "var(--status-critical)"
        : isInDomainFixedCorr
        ? res.delta_probability <= 0
          ? "var(--accent)"
          : "var(--status-critical)"
        : res.delta_probability <= 0
        ? "var(--status-healthy)"
        : "var(--status-critical)";

      const barColor = isUnreliable
        ? "#D97706"
        : isBoundaryCaution
        ? res.delta_probability <= 0
          ? "#D97706"
          : "#DC2626"
        : isInDomainFixedCorr
        ? res.delta_probability <= 0
          ? "#315CFF"
          : "#DC2626"
        : res.delta_probability <= 0
        ? "#15803D"
        : "#DC2626";

      const adjTag = isUnreliable
        ? " [Unreliable]"
        : isBoundaryCaution
        ? " [Caution]"
        : isInDomainFixedCorr
        ? " [Isolated Sensitivity]"
        : "";

      const physNotes = res.physical_consistency_warnings || [];
      const physBannerHtml = physNotes.length
        ? `<div class="info-note-banner" style="margin-top:10px;">
             <strong>Empirical Interpretation Note (Unadjusted Correlated Sensors):</strong>
             <ul style="margin:6px 0 0;padding-left:18px;">
               ${physNotes.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}
             </ul>
           </div>`
        : "";

      const adjRows = Object.entries(res.adjustments || {})
        .filter(([, v]) => Math.abs(v.delta) > 1e-6)
        .map(([feat, v]) => {
          const meta = controlByFeature[feat];
          const nameHtml = meta
            ? `${escapeHtml(meta.label)} <span class="mono" style="color:var(--text-muted);font-size:11px;">(${escapeHtml(feat)})</span>`
            : escapeHtml(feat);
          const unit = meta?.unit ? ` ${escapeHtml(meta.unit)}` : "";
          return `
            <div class="sensor-row">
              <span class="sensor-name">${nameHtml}</span>
              <span class="sensor-val">${v.before} &rarr; ${v.after}${unit} (${v.delta >= 0 ? "+" : ""}${v.delta})</span>
            </div>
          `;
        })
        .join("");

      const statusBannerHtml = isUnreliable
        ? `<div class="danger-banner" style="margin-top:12px;">
             <strong>Unreliable Prediction Gated:</strong> ${escapeHtml(res.uncertainty_note)}
           </div>`
        : isBoundaryCaution
        ? `<div class="warning-banner" style="margin-top:12px;">
             <strong>Boundary Notice:</strong> ${escapeHtml(res.uncertainty_note)}
           </div>`
        : `<div class="info-note-banner" style="margin-top:12px;">
             <strong>Sensitivity Context:</strong> ${escapeHtml(res.uncertainty_note)}
           </div>`;

      resultsPanel.innerHTML = `
        <div class="card-header">
          <h2 class="card-title">Before vs. After Sensitivity Output</h2>
          <div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">
            ${expModeBadge}
            ${relBadge}
          </div>
        </div>

        <div class="kv-grid">
          <div class="kv-item">
            <div class="kv-label">Observed Risk</div>
            <div class="kv-value mono">${basePct}%</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Adjusted Sensitivity${escapeHtml(adjTag)}</div>
            <div class="kv-value mono" style="color:${adjColor};">${adjPct}% (${res.delta_probability >= 0 ? "+" : ""}${deltaPct}%)</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Nearest Training Dist (RMS)</div>
            <div class="kv-value mono">${res.nearest_training_distance} &sigma; <span style="font-size:11px;color:var(--text-muted);">(cutoff ${res.empirical_rms_unreliable})</span></div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Max Feature Gap (|dz|)</div>
            <div class="kv-value mono">${res.max_feature_z_distance} &sigma; <span style="font-size:11px;color:var(--text-muted);">(${escapeHtml(res.max_feature_z_name)})</span></div>
          </div>
        </div>

        ${statusBannerHtml}
        ${physBannerHtml}

        <div id="whatif-compare-plot" class="plot-box" style="height:240px;min-height:220px;margin-top:10px;"></div>

        ${adjRows ? `<div class="sensor-list">${adjRows}</div>` : `<p class="card-summary" style="margin-top:8px;">No variable modified from baseline.</p>`}

        <div style="margin-top:12px;">
          ${createEvidencePanel("Scope & Scientific Limitations", [
            "Shows how the trained model responds to hypothetical input adjustments — never proves causal effect or real-world machine safety.",
            "Changing a subset of inputs holds unrelated physical channels constant unless adjusted together.",
            "Cycle-average controls automatically shift their within-cycle min/max envelope coherently.",
          ])}
        </div>
      `;
      bindEvidenceToggles(resultsPanel);

      if (window.Plotly) {
        window.Plotly.newPlot(
          document.getElementById("whatif-compare-plot"),
          [
            {
              x: ["Observed Baseline", isUnreliable ? "Extrapolated (Unreliable)" : "Hypothetical Adjustment"],
              y: [res.baseline_probability * 100, res.adjusted_probability * 100],
              type: "bar",
              marker: { color: ["#64717D", barColor] },
            },
          ],
          createPlotlyLayout({
            margin: { t: 18, r: 16, b: 38, l: 50 },
            yaxis: { title: "Predicted Score (%)", range: [0, 105] },
          }),
          { responsive: true, displayModeBar: false }
        );
      }
    } catch (err) {
      showToast(err.message);
      resultsPanel.innerHTML = `<p class="card-summary" style="color:var(--status-critical);">${escapeHtml(err.message)}</p>`;
    }
  });
}
