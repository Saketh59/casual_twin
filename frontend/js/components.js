/**
 * Shared UI Components, Badges, Onboarding State & Light Enterprise Chart Theme
 */

export const CHART_COLORS = [
  "#315CFF",
  "#0284C7",
  "#15803D",
  "#D97706",
  "#DC2626",
  "#4F46E5",
];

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
  isolation_forest: "Isolation Forest (Anomaly)",
  cooler_severe: "Cooler Severe",
  valve_severe: "Valve Severe",
  pump_severe: "Pump Severe",
  accumulator_severe: "Accumulator Severe",
  machine_failure: "Machine Failure",
  fault_active: "Process Fault",
  anomaly_detection: "Anomaly Detection",
  compatible: "Supported",
  not_supported: "Not Supported",
  unavailable_insufficient_evidence: "Evidence Unavailable",
  PROMOTE_ENHANCED_CANDIDATE: "Noise-Resilient Model Active",
  KEEP_BASELINE: "Baseline Model Active",
  NEEDS_MORE_VALIDATION: "Baseline Retained (Needs Validation)",
  NOT_APPLICABLE: "Not Applicable",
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
  setTimeout(() => el.remove(), 3800);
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
    return `<span class="badge badge-real" title="Genuine physical test-rig sensor telemetry">Real Physical Telemetry</span>`;
  }
  if (originType === "process_simulation_benchmark") {
    return `<span class="badge badge-sim" title="Closed-loop chemical process simulation benchmark">Process Simulation Benchmark</span>`;
  }
  if (originType === "user_uploaded_csv") {
    return `<span class="badge badge-uploaded" title="User-uploaded industrial CSV telemetry">Uploaded CSV Telemetry</span>`;
  }
  return `<span class="badge badge-synth" title="Synthetic equation benchmark">Synthetic Benchmark</span>`;
}

export function statusBadge(status) {
  const s = (status || "").toLowerCase();
  if (s === "healthy" || s === "trusted" || s === "stable") {
    return `<span class="badge status-healthy">${escapeHtml(status || "Healthy")}</span>`;
  }
  if (s === "attention required" || s === "degraded" || s === "moderate shift") {
    return `<span class="badge status-attention">${escapeHtml(status || "Attention Required")}</span>`;
  }
  if (s === "high risk") {
    return `<span class="badge status-high">High Risk</span>`;
  }
  return `<span class="badge status-critical">${escapeHtml(status || "Critical")}</span>`;
}

function getOriginMeta(dataset) {
  const origin = dataset.data_origin_type;
  if (origin === "real_physical_sensor_telemetry") {
    return {
      cardClass: "origin-real",
      description: "Multi-rate physical hydraulic test-rig telemetry covering real cooling, valve, pump, and accumulator degradation cycles.",
      icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#15803D" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`,
    };
  }
  if (origin === "process_simulation_benchmark") {
    return {
      cardClass: "origin-sim",
      description: "Closed-loop chemical plant simulation trajectories across 21 process disturbances for temporal fault isolation.",
      icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#315CFF" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1.03 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>`,
    };
  }
  if (origin === "user_uploaded_csv") {
    return {
      cardClass: "origin-uploaded",
      description: "Custom CSV telemetry ingested into CausalTwin for monitoring, prediction, causal screening, and drift evaluation.",
      icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2B4C11" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/><polyline points="9 15 12 12 15 15"/></svg>`,
    };
  }
  return {
    cardClass: "origin-synth",
    description: "Synthetic predictive maintenance benchmark designed for failure classification and explainable SHAP analysis.",
    icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#B45309" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7" rx="0.5"/><rect x="12" y="6" width="3" height="11" rx="0.5"/><rect x="17" y="13" width="3" height="4" rx="0.5"/></svg>`,
  };
}

export function renderEmptyState(datasets, onSelectDataset) {
  const visibleDatasets = (datasets || []).filter(
    (d) => d.data_origin_type !== "user_uploaded_csv" || d.is_loaded
  );

  const cards = visibleDatasets
    .map((d) => {
      const meta = getOriginMeta(d);
      const countText = d.is_loaded
        ? `${Number(d.row_count || 0).toLocaleString()} observations`
        : "Not processed in store";
      return `
        <article class="empty-dataset-card ${meta.cardClass}">
          <div>
            <div class="dataset-card-head">
              ${originBadge(d.data_origin_type)}
              <div class="dataset-icon-box" aria-hidden="true">${meta.icon}</div>
            </div>
            <h3 class="dataset-card-title">${escapeHtml(d.name)}</h3>
            <p class="card-summary">${escapeHtml(d.role_in_project || meta.description)}</p>
          </div>
          <div class="dataset-card-foot">
            <span class="mono" style="font-size:12px;color:var(--text-secondary);">${escapeHtml(countText)}</span>
            <button
              type="button"
              class="btn-primary"
              data-load-dataset="${escapeHtml(d.dataset_id)}"
              ${d.is_loaded ? "" : "disabled"}
            >
              ${d.is_loaded ? "Inspect Dataset" : "Unavailable"}
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  const html = `
    <div class="onboarding-shell view-enter">
      <section class="onboarding-hero">
        <div>
          <span class="onboarding-kicker">Industrial Data Workspace</span>
          <h2>Connect Your Industrial Data</h2>
          <p>
            Select a verified dataset or upload your own telemetry to explore machine behaviour, predictions and causal relationships.
          </p>
        </div>
        <div class="toolbar-group">
          <button type="button" class="btn-primary" id="empty-upload-csv-btn">+ Upload Custom CSV</button>
        </div>
      </section>

      <div class="section-header-bar">
        <span class="section-kicker">Available Industrial Datasets (${visibleDatasets.length})</span>
        <span class="card-summary">Classified transparently by empirical data origin</span>
      </div>

      <section class="empty-dataset-grid">${cards}</section>
    </div>
  `;

  const container = document.getElementById("view-container");
  container.innerHTML = html;
  container.querySelectorAll("[data-load-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => onSelectDataset(btn.getAttribute("data-load-dataset")));
  });
  document.getElementById("empty-upload-csv-btn")?.addEventListener("click", () => {
    document.getElementById("open-upload-modal-btn")?.click();
  });
}

export function createEvidencePanel(title, items = []) {
  const id = `ev-${Math.random().toString(36).slice(2, 9)}`;
  const lis = items.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  return `
    <div class="evidence-panel">
      <button class="evidence-toggle" type="button" data-toggle-target="${id}" aria-expanded="false">
        <span>${escapeHtml(title)}</span>
        <span>Details &#9662;</span>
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

const BASE_PLOTLY_LIGHT_LAYOUT = {
  paper_bgcolor: "#FFFFFF",
  plot_bgcolor: "#FAFBFA",
  font: { family: "Inter, system-ui, sans-serif", color: "#17232F", size: 12 },
  margin: { t: 44, r: 24, b: 48, l: 58 },
  xaxis: {
    gridcolor: "#E5E9E7",
    linecolor: "#CFD6D2",
    zerolinecolor: "#D0D7D3",
    tickfont: { color: "#64717D", size: 11 },
    titlefont: { color: "#17232F", size: 12 },
    automargin: true,
  },
  yaxis: {
    gridcolor: "#E5E9E7",
    linecolor: "#CFD6D2",
    zerolinecolor: "#D0D7D3",
    tickfont: { color: "#64717D", size: 11 },
    titlefont: { color: "#17232F", size: 12 },
    automargin: true,
  },
  legend: {
    orientation: "h",
    y: 1.03,
    yanchor: "bottom",
    x: 0,
    xanchor: "left",
    font: { size: 11, color: "#17232F" },
  },
  hoverlabel: {
    bgcolor: "#17232F",
    bordercolor: "#17232F",
    font: { family: "Inter, sans-serif", color: "#FFFFFF", size: 12 },
  },
};

export function createPlotlyLayout(overrides = {}) {
  return {
    ...BASE_PLOTLY_LIGHT_LAYOUT,
    ...overrides,
    font: { ...BASE_PLOTLY_LIGHT_LAYOUT.font, ...(overrides.font || {}) },
    margin: { ...BASE_PLOTLY_LIGHT_LAYOUT.margin, ...(overrides.margin || {}) },
    xaxis: { ...BASE_PLOTLY_LIGHT_LAYOUT.xaxis, ...(overrides.xaxis || {}) },
    yaxis: { ...BASE_PLOTLY_LIGHT_LAYOUT.yaxis, ...(overrides.yaxis || {}) },
    legend: { ...BASE_PLOTLY_LIGHT_LAYOUT.legend, ...(overrides.legend || {}) },
  };
}

export function buildMultiSensorTraces(
  xVals,
  seriesEntries,
  baselines = null,
  scaleMode = "auto",
  colors = CHART_COLORS
) {
  const spans = seriesEntries
    .map(([, yVals]) => {
      const valid = (yVals || [])
        .filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)))
        .map(Number);
      if (!valid.length) return 0;
      return Math.max(...valid) - Math.min(...valid);
    })
    .filter((s) => s > 0);
  const wideSpread =
    spans.length >= 2 && Math.max(...spans) / Math.max(Math.min(...spans), 1e-6) > 5;
  const useNormalized = scaleMode === "z" || (scaleMode === "auto" && wideSpread);

  const traces = seriesEntries.map(([name, rawY], idx) => {
    const nums = (rawY || []).map((v) =>
      v === null || v === undefined ? null : Number(v)
    );
    let plotY = nums;
    if (useNormalized) {
      const base = baselines && baselines[name] ? baselines[name] : null;
      let center = base ? Number(base.baseline_median) : null;
      let scale = base ? Number(base.scale) : null;
      if (
        center === null ||
        !Number.isFinite(center) ||
        scale === null ||
        !Number.isFinite(scale) ||
        scale <= 0
      ) {
        const finite = nums.filter((v) => v !== null && Number.isFinite(v));
        const mean = finite.length
          ? finite.reduce((a, b) => a + b, 0) / finite.length
          : 0;
        const variance =
          finite.length > 1
            ? finite.reduce((a, b) => a + (b - mean) ** 2, 0) / (finite.length - 1)
            : 1;
        center = mean;
        scale = Math.max(Math.sqrt(variance), 1e-6);
      }
      plotY = nums.map((v) =>
        v === null ? null : Number(((v - center) / scale).toFixed(3))
      );
    }
    return {
      x: xVals,
      y: plotY,
      customdata: nums,
      type: "scatter",
      mode: "lines",
      name,
      line: { width: 2.1, color: colors[idx % colors.length] },
      hovertemplate: useNormalized
        ? `<b>${name}</b><br>z = %{y:.2f}&sigma; (raw = %{customdata:.4g})<extra></extra>`
        : `<b>${name}</b><br>value = %{y:.4g}<extra></extra>`,
    };
  });

  return { traces, useNormalized };
}

export function updateAuditSynthesisBadge(meta) {
  const badges = [
    document.getElementById("audit-synthesis-badge"),
    document.getElementById("decisions-synthesis-badge"),
  ].filter(Boolean);
  if (!meta) {
    badges.forEach((b) => {
      b.className = "badge badge-evidence hidden";
      b.textContent = "";
    });
    return;
  }
  const mode = String(meta.synthesisMode || "Deterministic Grounded Synthesizer");
  const isOllama = mode.toLowerCase().includes("ollama");
  const groundingOk = String(meta.groundingStatus || "verified") === "verified";
  const countTxt = Number(meta.verifiedCount || 0) > 0 ? ` · ${meta.verifiedCount} claims verified` : "";
  const cls = isOllama ? "badge status-healthy" : groundingOk ? "badge badge-evidence" : "badge status-attention";
  badges.forEach((el) => {
    el.className = cls;
    el.textContent = `${mode}${countTxt}`;
    el.title = meta.fallbackReason ? `Fallback reason: ${meta.fallbackReason}` : "Grounded narrative verified against telemetry packet";
    el.classList.remove("hidden");
  });
}

export async function triggerAuditPdfDownload({
  btn,
  url,
  datasetId,
  onMeta = null,
}) {
  if (!datasetId) return null;
  const origText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Generating PDF...";
  }
  showToast("Generating structured PDF audit report...");
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const synthesisMode = res.headers.get("X-Audit-Synthesis-Mode") || "Deterministic Grounded Synthesizer";
    const groundingStatus = res.headers.get("X-Audit-Grounding-Status") || "verified";
    const verifiedCount = Number(res.headers.get("X-Audit-Grounding-Verified-Count") || "0");
    const fallbackReason = res.headers.get("X-Audit-Fallback-Reason") || "";
    const meta = { synthesisMode, groundingStatus, verifiedCount, fallbackReason };
    updateAuditSynthesisBadge(meta);
    if (onMeta) onMeta(meta);

    const blob = await res.blob();
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = dlUrl;
    a.download = `${datasetId}_audit_record.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(dlUrl), 1500);
    showToast(`PDF downloaded (${synthesisMode}${verifiedCount ? ` · ${verifiedCount} verified claims` : ""}).`);
    return meta;
  } catch (err) {
    showToast(`Audit export failed: ${err.message}`);
    return null;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }
}
