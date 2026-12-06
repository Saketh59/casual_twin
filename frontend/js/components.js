/**
 * Shared UI Rendering Helpers, Badges, Skeletons, Toasts & Plotly Theme
 */

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const KNOWN_LABELS = {
  random_forest: "Random Forest",
  hist_gradient_boosting: "HistGradientBoosting",
  logistic_regression: "Logistic Regression",
  cooler_severe: "Cooler Severe",
  valve_severe: "Valve Severe",
  pump_severe: "Pump Severe",
  accumulator_severe: "Accumulator Severe",
  machine_failure: "Machine Failure",
  fault_active: "Process Fault",
  compatible: "Supported",
  not_supported: "Not Supported",
  unavailable_insufficient_evidence: "Evidence Unavailable",
  PROMOTE_ENHANCED_CANDIDATE: "Noise-Resilient Model Active",
  KEEP_BASELINE: "Baseline Model Active",
  NEEDS_MORE_VALIDATION: "Baseline Retained (Needs Validation)",
};

export function humanizeLabel(str) {
  const s = String(str ?? "").trim();
  if (!s) return "";
  if (KNOWN_LABELS[s]) return KNOWN_LABELS[s];
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function showToast(message) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

export function renderSkeleton(container) {
  container.innerHTML = `
    <div class="skeleton-grid">
      <div class="skeleton-card"></div>
      <div class="skeleton-card"></div>
      <div class="skeleton-card"></div>
      <div class="skeleton-card wide"></div>
    </div>
  `;
}

export function originBadge(originType) {
  if (originType === "real_physical_sensor_telemetry") {
    return `<span class="badge badge-real" title="Genuine physical test-rig measurements">Real Physical Telemetry</span>`;
  }
  if (originType === "process_simulation_benchmark") {
    return `<span class="badge badge-sim" title="Simulation-generated chemical process benchmark">Process Simulation Benchmark</span>`;
  }
  if (originType === "user_uploaded_csv") {
    return `<span class="badge badge-evidence" title="User-uploaded CSV machine telemetry">Uploaded CSV Telemetry</span>`;
  }
  return `<span class="badge badge-synth" title="Synthetic benchmark equations">Synthetic Benchmark</span>`;
}

export function statusBadge(status) {
  const s = (status || "").toLowerCase();
  if (s === "healthy") return `<span class="badge status-healthy">Healthy</span>`;
  if (s === "attention required") return `<span class="badge status-attention">Attention Required</span>`;
  if (s === "high risk") return `<span class="badge status-high">High Risk</span>`;
  return `<span class="badge status-critical">${escapeHtml(status || "Critical")}</span>`;
}

export function renderEmptyState(datasets, onSelectDataset) {
  const cards = (datasets || [])
    .map(
      (d) => `
      <div class="empty-dataset-card">
        <div>
          <div style="margin-bottom:6px;">${originBadge(d.data_origin_type)}</div>
          <strong>${escapeHtml(d.name)}</strong>
          <p class="card-summary" style="margin-top:6px;">
            ${d.is_loaded ? `${Number(d.row_count || 0).toLocaleString()} observations ready` : "Not loaded in processed store"}
          </p>
        </div>
        <button
          class="btn-primary"
          data-load-dataset="${escapeHtml(d.dataset_id)}"
          ${d.is_loaded ? "" : "disabled"}
        >
          ${d.is_loaded ? "Inspect Machine Data" : "Unavailable"}
        </button>
      </div>
    `
    )
    .join("");

  const html = `
    <section class="empty-state">
      <h2>No Machine Dataset Active</h2>
      <p>
        Select an approved, verified industrial dataset below to inspect real measurements,
        failure risk predictions, and causal evidence. CausalTwin never displays placeholder values.
      </p>
      <div class="empty-dataset-grid">${cards}</div>
    </section>
  `;
  const container = document.getElementById("view-container");
  container.innerHTML = html;
  container.querySelectorAll("[data-load-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => onSelectDataset(btn.getAttribute("data-load-dataset")));
  });
}

export function createEvidencePanel(title, items = []) {
  const id = `ev-${Math.random().toString(36).slice(2, 9)}`;
  const lis = items.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  return `
    <div class="evidence-panel">
      <button class="evidence-toggle" type="button" data-toggle-target="${id}" aria-expanded="false">
        <span>${escapeHtml(title)}</span>
        <span>Show Details &#9662;</span>
      </button>
      <div class="evidence-body hidden" id="${id}">
        <ul>${lis}</ul>
      </div>
    </div>
  `;
}

export function bindEvidenceToggles(rootEl) {
  rootEl.querySelectorAll("[data-toggle-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.getAttribute("data-toggle-target"));
      if (!target) return;
      const isHidden = target.classList.toggle("hidden");
      btn.setAttribute("aria-expanded", String(!isHidden));
    });
  });
}

const BASE_PLOTLY_DARK_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(9, 14, 26, 0.65)",
  font: { family: "Inter, sans-serif", color: "#cbd5e1", size: 12 },
  margin: { t: 48, r: 24, b: 48, l: 58 },
  xaxis: {
    gridcolor: "rgba(148, 163, 184, 0.12)",
    zerolinecolor: "rgba(148, 163, 184, 0.16)",
    automargin: true,
  },
  yaxis: {
    gridcolor: "rgba(148, 163, 184, 0.12)",
    zerolinecolor: "rgba(148, 163, 184, 0.16)",
    automargin: true,
  },
  legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0, xanchor: "left", font: { size: 11 } },
};

export function createPlotlyLayout(overrides = {}) {
  return {
    ...BASE_PLOTLY_DARK_LAYOUT,
    ...overrides,
    font: { ...BASE_PLOTLY_DARK_LAYOUT.font, ...(overrides.font || {}) },
    margin: { ...BASE_PLOTLY_DARK_LAYOUT.margin, ...(overrides.margin || {}) },
    xaxis: { ...BASE_PLOTLY_DARK_LAYOUT.xaxis, ...(overrides.xaxis || {}) },
    yaxis: { ...BASE_PLOTLY_DARK_LAYOUT.yaxis, ...(overrides.yaxis || {}) },
    legend: { ...BASE_PLOTLY_DARK_LAYOUT.legend, ...(overrides.legend || {}) },
  };
}

export function buildMultiSensorTraces(xVals, seriesEntries, baselines = null, scaleMode = "auto", colors = ["#22d3ee", "#8b5cf6", "#10b981", "#f59e0b", "#f43f5e", "#3b82f6"]) {
  const spans = seriesEntries.map(([, yVals]) => {
    const valid = (yVals || []).filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v))).map(Number);
    if (!valid.length) return 0;
    return Math.max(...valid) - Math.min(...valid);
  }).filter((s) => s > 0);
  const wideSpread = spans.length >= 2 && (Math.max(...spans) / Math.max(Math.min(...spans), 1e-6)) > 5;
  const useNormalized = scaleMode === "z" || (scaleMode === "auto" && wideSpread);

  const traces = seriesEntries.map(([name, rawY], idx) => {
    const nums = (rawY || []).map((v) => (v === null || v === undefined ? null : Number(v)));
    let plotY = nums;
    if (useNormalized) {
      const base = baselines && baselines[name] ? baselines[name] : null;
      let center = base ? Number(base.baseline_median) : null;
      let scale = base ? Number(base.scale) : null;
      if (center === null || !Number.isFinite(center) || scale === null || !Number.isFinite(scale) || scale <= 0) {
        const finite = nums.filter((v) => v !== null && Number.isFinite(v));
        const mean = finite.length ? finite.reduce((a, b) => a + b, 0) / finite.length : 0;
        const variance = finite.length > 1 ? finite.reduce((a, b) => a + (b - mean) ** 2, 0) / (finite.length - 1) : 1;
        center = mean;
        scale = Math.max(Math.sqrt(variance), 1e-6);
      }
      plotY = nums.map((v) => (v === null ? null : Number(((v - center) / scale).toFixed(3))));
    }
    return {
      x: xVals,
      y: plotY,
      customdata: nums,
      type: "scatter",
      mode: "lines",
      name,
      line: { width: 2, color: colors[idx % colors.length] },
      hovertemplate: useNormalized
        ? `<b>${name}</b><br>z = %{y:.2f}&sigma; (raw = %{customdata:.4g})<extra></extra>`
        : `<b>${name}</b><br>value = %{y:.4g}<extra></extra>`,
    };
  });

  return { traces, useNormalized };
}
