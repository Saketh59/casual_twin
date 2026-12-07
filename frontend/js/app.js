/**
 * CausalTwin Frontend Application Controller
 */

import { ApiClient } from "./api.js?v=20261207r6";
import {
  escapeHtml,
  humanizeLabel,
  originBadge,
  renderEmptyState,
  renderSkeleton,
  showToast,
  triggerAuditPdfDownload,
  updateAuditSynthesisBadge,
} from "./components.js?v=20261207r6";
import { renderOverviewView } from "./views/overview.js?v=20261207r6";
import { renderMonitoringView } from "./views/monitoring.js?v=20261207r6";
import { renderCausalView } from "./views/causal.js?v=20261207r6";
import { renderPredictionView } from "./views/prediction.js?v=20261207r6";
import { renderWhatIfView } from "./views/whatif.js?v=20261207r6";
import { renderDecisionsView } from "./views/decisions.js?v=20261207r6";
import { renderBenchmarkingView } from "./views/benchmarking.js?v=20261207r6";
import { renderAssistantView } from "./views/assistant.js?v=20261207r6";

const VIEW_HEADERS = {
  overview: {
    title: "Operational Overview",
    subtitle: "Asset health, model risk estimates, causal evidence, and monitoring activity.",
  },
  monitoring: {
    title: "Machine Monitoring",
    subtitle: "Sensor telemetry, baseline envelopes, signal trust, and temporal trends.",
  },
  causal: {
    title: "Causal Graph",
    subtitle: "Candidate temporal causal links, structural equations, and cross-machine alignment.",
  },
  prediction: {
    title: "Prediction & XAI",
    subtitle: "Holdout model validation, SHAP feature attributions, and fault signatures.",
  },
  whatif: {
    title: "What-If Simulator",
    subtitle: "Bounded input sensitivity analysis with out-of-distribution reliability gating.",
  },
  decisions: {
    title: "Interventions & Timing",
    subtitle: "Evidence gates, missing experimental requirements, and audit exports.",
  },
  benchmarking: {
    title: "Stress & Benchmarks",
    subtitle: "Noise robustness curves, covariate drift monitoring, and fault injection.",
  },
  assistant: {
    title: "Industrial AI Assistant",
    subtitle: "Conversational intelligence grounded in verified measurements and artifacts.",
  },
};

const DEMO_TOUR_STEPS = [
  {
    title: "Real Telemetry & Triage Queue",
    description:
      "Start on real physical UCI Hydraulic telemetry (sample #211, severe cooler condition). The priority triage queue lets operators jump immediately across flagged critical cycles and baseline anchors without fabricated numbers.",
    view: "overview",
    datasetId: "uci_hydraulic_447",
    taskName: "cooler_severe",
    recordPos: 211,
  },
  {
    title: "SHAP Predictors vs. PCMCI+ Causal Parents",
    description:
      "Compare Level 1 statistical SHAP failure drivers against Level 2 PCMCI+ temporal parents. Predictive correlates are separated from candidate upstream drivers while prescriptive repairs remain gated.",
    view: "prediction",
    datasetId: "uci_hydraulic_447",
    taskName: "pump_severe",
    recordPos: 211,
  },
  {
    title: "Temporal Causal Graph & Level 2 VAR Explorer",
    description:
      "Explore within-cycle 1 Hz candidate causal edges alongside the interactive Level 2 Observational VAR Shock Propagation simulator and R² residual-fit scatter plots.",
    view: "causal",
    datasetId: "uci_hydraulic_447",
    taskName: "cooler_severe",
    recordPos: 211,
  },
  {
    title: "Bounded What-If Controls & OOD Guardrail",
    description:
      "Test synchronized slider + numeric controls or click 'Trigger OOD Safety Gate' to confirm how CausalTwin flags out-of-distribution extrapolations rather than claiming false safety.",
    view: "whatif",
    datasetId: "uci_hydraulic_447",
    taskName: "cooler_severe",
    recordPos: 211,
  },
  {
    title: "Streamed Grounded AI Assistant & Audited PDF",
    description:
      "Stream real-time reliability explanations audited against the telemetry packet (Numeric & Sensor Grounding Check), or click Export Audit (PDF) for an executive report.",
    view: "assistant",
    datasetId: "uci_hydraulic_447",
    taskName: "cooler_severe",
    recordPos: 211,
  },
];

const state = {
  datasets: [],
  datasetId: "uci_hydraulic_447",
  taskName: "cooler_severe",
  recordPos: null,
  currentView: "overview",
  tourActive: false,
  tourStep: 0,
};

function writeStateToHash() {
  try {
    const params = new URLSearchParams();
    params.set("view", state.currentView || "overview");
    if (state.datasetId) {
      params.set("dataset", state.datasetId);
      if (state.taskName) params.set("task", state.taskName);
      if (state.recordPos !== null && state.recordPos !== undefined) {
        params.set("pos", String(state.recordPos));
      }
    } else {
      params.set("dataset", "onboarding");
    }
    const nextHash = `#${params.toString()}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, "", nextHash);
    }
  } catch (_) {
    // ignore history restrictions in non-browser harnesses
  }
}

function applyHashToState(hashStr) {
  const raw = (hashStr || "").replace(/^#/, "").trim();
  if (!raw) return false;
  const params = new URLSearchParams(raw);
  let changed = false;

  const v = params.get("view");
  if (v && VIEW_HEADERS[v] && v !== state.currentView) {
    state.currentView = v;
    changed = true;
  }

  const ds = params.get("dataset");
  if (ds !== null) {
    if (ds === "" || ds === "onboarding") {
      if (state.datasetId !== "") {
        state.datasetId = "";
        state.recordPos = null;
        changed = true;
      }
    } else if (state.datasets.some((d) => d.dataset_id === ds && d.is_loaded)) {
      if (state.datasetId !== ds) {
        state.datasetId = ds;
        changed = true;
      }
      const activeDs = state.datasets.find((d) => d.dataset_id === ds);
      const t = params.get("task");
      if (t && (activeDs?.available_tasks || []).includes(t)) {
        if (state.taskName !== t) {
          state.taskName = t;
          changed = true;
        }
      }
      const p = params.get("pos");
      if (p !== null && /^\d+$/.test(p)) {
        const parsedPos = Math.max(0, Number.parseInt(p, 10));
        if (state.recordPos !== parsedPos) {
          state.recordPos = parsedPos;
          changed = true;
        }
      }
    }
  }
  return changed;
}

function renderDemoTourBanner() {
  const panel = document.getElementById("demo-tour-panel");
  if (!panel) return;
  if (!state.tourActive) {
    panel.classList.add("hidden");
    return;
  }
  const idx = Math.max(0, Math.min(DEMO_TOUR_STEPS.length - 1, state.tourStep));
  const step = DEMO_TOUR_STEPS[idx];
  const badge = document.getElementById("tour-step-badge");
  const titleEl = document.getElementById("tour-step-title");
  const descEl = document.getElementById("tour-step-desc");
  const prevBtn = document.getElementById("tour-prev-btn");
  const nextBtn = document.getElementById("tour-next-btn");
  const fillEl = document.getElementById("tour-progress-fill");

  if (badge) badge.textContent = `Step ${idx + 1} of ${DEMO_TOUR_STEPS.length}`;
  if (titleEl) titleEl.textContent = step.title;
  if (descEl) descEl.textContent = step.description;
  if (prevBtn) prevBtn.disabled = idx === 0;
  if (nextBtn) nextBtn.textContent = idx === DEMO_TOUR_STEPS.length - 1 ? "Finish Tour" : "Next Step ›";
  if (fillEl) fillEl.style.width = `${((idx + 1) / DEMO_TOUR_STEPS.length) * 100}%`;
  panel.classList.remove("hidden");
}

let tourNavigationBusy = false;
let activeRenderSeq = 0;

async function goToTourStep(idx) {
  if (tourNavigationBusy) return;
  if (idx < 0 || idx >= DEMO_TOUR_STEPS.length) {
    state.tourActive = false;
    renderDemoTourBanner();
    return;
  }
  tourNavigationBusy = true;
  const prevBtn = document.getElementById("tour-prev-btn");
  const nextBtn = document.getElementById("tour-next-btn");
  if (prevBtn) prevBtn.disabled = true;
  if (nextBtn) nextBtn.disabled = true;
  try {
    state.tourActive = true;
    state.tourStep = idx;
    const step = DEMO_TOUR_STEPS[idx];
    if (state.datasets.some((d) => d.dataset_id === step.datasetId && d.is_loaded)) {
      state.datasetId = step.datasetId;
      state.taskName = step.taskName;
      state.recordPos = step.recordPos;
    }
    state.currentView = step.view;
    renderDemoTourBanner();
    await renderCurrentView();
  } finally {
    tourNavigationBusy = false;
    renderDemoTourBanner();
    if (nextBtn) nextBtn.disabled = false;
  }
}

function updateHeaderCopy() {
  const meta = VIEW_HEADERS[state.currentView] || VIEW_HEADERS.overview;
  const titleEl = document.getElementById("page-title");
  const subEl = document.getElementById("page-subtitle");
  if (titleEl) titleEl.textContent = meta.title;
  if (subEl) subEl.textContent = meta.subtitle;
}

function populateDatasetSelector() {
  const dsSelect = document.getElementById("dataset-select");
  if (!dsSelect) return;
  dsSelect.innerHTML = [
    `<option value="">All Datasets (Onboarding)</option>`,
    ...state.datasets.map(
      (d) =>
        `<option value="${escapeHtml(d.dataset_id)}" ${d.dataset_id === state.datasetId ? "selected" : ""}>${escapeHtml(d.name)}</option>`
    ),
  ].join("");
}

function parseCsvHeaderLine(line) {
  const cols = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      cols.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cols.push(cur.trim());
  return cols.filter(Boolean);
}

function syncSelectors() {
  const dsSelect = document.getElementById("dataset-select");
  const taskSelect = document.getElementById("task-select");
  const originWrap = document.getElementById("origin-badge-wrap");
  const taskGroup = document.getElementById("task-control-group");
  const recGroup = document.getElementById("record-control-group");
  const delBtn = document.getElementById("delete-custom-ds-btn");
  const expBtn = document.getElementById("export-audit-btn");

  const activeDs = state.datasets.find((d) => d.dataset_id === state.datasetId);
  if (dsSelect && dsSelect.value !== state.datasetId) {
    dsSelect.value = state.datasetId;
  }
  if (delBtn) {
    delBtn.classList.toggle("hidden", !(activeDs && activeDs.is_custom));
  }
  if (expBtn) {
    expBtn.classList.toggle("hidden", !(activeDs && activeDs.is_loaded));
  }
  if (!activeDs) {
    if (originWrap) originWrap.innerHTML = "";
    updateAuditSynthesisBadge(null);
    taskGroup?.classList.add("hidden");
    recGroup?.classList.add("hidden");
    return;
  }

  taskGroup?.classList.remove("hidden");
  recGroup?.classList.remove("hidden");
  if (originWrap) originWrap.innerHTML = originBadge(activeDs.data_origin_type);
  const recInputEl = document.getElementById("record-input");
  if (recInputEl && state.recordPos !== null && state.recordPos !== undefined) {
    recInputEl.value = String(state.recordPos);
  }

  const tasks = activeDs.available_tasks || [];
  if (!tasks.includes(state.taskName)) {
    state.taskName = activeDs.default_task || tasks[0] || "";
  }
  if (taskSelect) {
    taskSelect.innerHTML = tasks
      .map(
        (t) =>
          `<option value="${escapeHtml(t)}" ${t === state.taskName ? "selected" : ""}>${escapeHtml(humanizeLabel(t))}</option>`
      )
      .join("");
  }
}

async function renderCurrentView() {
  const renderSeq = ++activeRenderSeq;
  const container = document.getElementById("view-container");
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === state.currentView);
  });
  updateHeaderCopy();
  syncSelectors();
  writeStateToHash();

  if (!state.datasetId) {
    renderEmptyState(state.datasets, (selectedId) => {
      state.datasetId = selectedId;
      state.recordPos = null;
      const dsSelect = document.getElementById("dataset-select");
      if (dsSelect) dsSelect.value = selectedId;
      renderCurrentView();
    });
    return;
  }

  renderSkeleton(container);

  try {
    if (state.currentView === "overview") {
      const [data, monSummary, predData, sampleQueue] = await Promise.all([
        ApiClient.getOverview(state.datasetId, state.taskName, state.recordPos),
        ApiClient.getMonitoringSummary(state.datasetId).catch(() => null),
        ApiClient.getPrediction(state.datasetId, state.taskName).catch(() => null),
        ApiClient.getMonitoringQueue(state.datasetId, state.taskName, 12).catch(() => null),
      ]);
      if (renderSeq !== activeRenderSeq) return;
      state.recordPos = data.record_pos;
      const recEl = document.getElementById("record-input");
      if (recEl) recEl.value = String(data.record_pos);
      writeStateToHash();
      renderOverviewView(container, data, {
        monSummary,
        predData,
        sampleQueue,
        navigate: (viewName) => setActiveView(viewName),
        jumpToSample: (pos, targetView = null) => {
          state.recordPos = Math.max(0, Number.parseInt(pos, 10) || 0);
          const inputEl = document.getElementById("record-input");
          if (inputEl) inputEl.value = String(state.recordPos);
          if (targetView) {
            setActiveView(targetView);
          } else {
            renderCurrentView();
          }
        },
      });
    } else if (state.currentView === "monitoring") {
      await renderMonitoringView(container, state);
    } else if (state.currentView === "causal") {
      await renderCausalView(container, state);
    } else if (state.currentView === "prediction") {
      await renderPredictionView(container, state);
    } else if (state.currentView === "whatif") {
      await renderWhatIfView(container, state);
    } else if (state.currentView === "decisions") {
      await renderDecisionsView(container, state);
    } else if (state.currentView === "benchmarking") {
      await renderBenchmarkingView(container, state);
    } else if (state.currentView === "assistant") {
      await renderAssistantView(container, state, {
        navigate: (viewName) => setActiveView(viewName),
      });
    }
    container.classList.remove("view-enter");
    void container.offsetWidth;
    container.classList.add("view-enter");
  } catch (err) {
    container.innerHTML = `
      <section class="card" style="max-width:680px;margin:24px auto;">
        <div class="card-header">
          <h2 class="card-title" style="color:var(--status-critical);">Unable to Load View</h2>
          <span class="badge status-critical">Error</span>
        </div>
        <p class="card-summary" style="color:var(--text-primary);">${escapeHtml(err.message)}</p>
        <div class="toolbar-group" style="margin-top:14px;">
          <button type="button" class="btn-secondary" id="err-back-onboarding">View Available Datasets</button>
        </div>
      </section>
    `;
    document.getElementById("err-back-onboarding")?.addEventListener("click", () => {
      state.datasetId = "";
      renderCurrentView();
    });
  }
}

function setActiveView(viewName) {
  state.currentView = viewName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
  });
  document.getElementById("sidebar")?.classList.remove("open");
  renderCurrentView();
}

let uiControlsBound = false;

function bindUiControls() {
  if (uiControlsBound) return;
  uiControlsBound = true;

  const shell = document.getElementById("app-shell");
  if (localStorage.getItem("causaltwin_sidebar_collapsed") === "1") {
    shell?.classList.add("sidebar-collapsed");
  }
  document.getElementById("sidebar-collapse-btn")?.addEventListener("click", () => {
    const collapsed = shell?.classList.toggle("sidebar-collapsed");
    localStorage.setItem("causaltwin_sidebar_collapsed", collapsed ? "1" : "0");
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setActiveView(btn.getAttribute("data-view")));
  });

  document.getElementById("dataset-select")?.addEventListener("change", (e) => {
    state.datasetId = e.target.value;
    state.recordPos = null;
    updateAuditSynthesisBadge(null);
    renderCurrentView();
  });

  document.getElementById("task-select")?.addEventListener("change", (e) => {
    state.taskName = e.target.value;
    renderCurrentView();
  });

  const recInput = document.getElementById("record-input");
  const updateRecord = (nextVal) => {
    const num = Math.max(0, Number.parseInt(nextVal, 10) || 0);
    state.recordPos = num;
    if (recInput) recInput.value = String(num);
    renderCurrentView();
  };
  recInput?.addEventListener("change", (e) => updateRecord(e.target.value));
  document.getElementById("record-prev-btn")?.addEventListener("click", () => {
    updateRecord((state.recordPos || 0) - 1);
  });
  document.getElementById("record-next-btn")?.addEventListener("click", () => {
    updateRecord((state.recordPos || 0) + 1);
  });

  // CSV Upload Modal Wiring
  const modal = document.getElementById("csv-upload-modal");
  const dropzone = document.getElementById("csv-dropzone");
  const dropTitle = document.getElementById("csv-dropzone-title");
  const dropCols = document.getElementById("csv-dropzone-cols");
  const fileInput = document.getElementById("csv-file-input");
  const fileMeta = document.getElementById("csv-file-meta");
  const nameInput = document.getElementById("csv-dataset-name");
  const targetSel = document.getElementById("csv-target-select");
  const timeSel = document.getElementById("csv-time-select");
  const statusBox = document.getElementById("csv-upload-status");
  const submitBtn = document.getElementById("csv-upload-submit-btn");
  let selectedCsvFile = null;

  const resetDropzoneUi = () => {
    selectedCsvFile = null;
    if (fileInput) fileInput.value = "";
    dropzone?.classList.remove("has-file", "drag-over");
    if (dropTitle) {
      dropTitle.innerHTML = `Drop your .csv file here, or <span style="color:var(--accent);text-decoration:underline;">browse files</span>`;
    }
    if (fileMeta) fileMeta.textContent = "Numeric sensor columns required (minimum 10 rows)";
    if (dropCols) {
      dropCols.innerHTML = "";
      dropCols.classList.add("hidden");
    }
  };

  const setModalStatus = (msg, kind = "info") => {
    if (!statusBox) return;
    if (!msg) {
      statusBox.textContent = "";
      statusBox.className = "modal-status hidden";
      return;
    }
    statusBox.textContent = msg;
    statusBox.className = `modal-status ${kind}`;
  };

  const closeModal = () => {
    modal?.classList.add("hidden");
    setModalStatus("");
  };

  const inspectChosenFile = async (file) => {
    if (!file) return;
    selectedCsvFile = file;
    setModalStatus("");
    if (nameInput && !nameInput.value.trim()) {
      nameInput.value = file.name.replace(/\.csv$/i, "");
    }
    dropzone?.classList.add("has-file");
    if (dropTitle) {
      dropTitle.innerHTML = `<strong>${escapeHtml(file.name)}</strong> <span style="color:var(--accent);font-weight:500;margin-left:6px;">(Replace)</span>`;
    }
    try {
      const sliceText = await file.slice(0, 65536).text();
      const firstLine = sliceText.split(/\r?\n/).find((l) => l.trim().length > 0) || "";
      const cols = parseCsvHeaderLine(firstLine);
      if (fileMeta) {
        fileMeta.textContent = `${(file.size / 1024).toFixed(1)} KB · ${cols.length} columns detected`;
      }
      if (dropCols && cols.length) {
        const previewCols = cols.slice(0, 6).map((c) => `<span class="col-chip">${escapeHtml(c)}</span>`);
        if (cols.length > 6) previewCols.push(`<span class="col-chip">+${cols.length - 6} more</span>`);
        dropCols.innerHTML = previewCols.join("");
        dropCols.classList.remove("hidden");
      }
      if (targetSel) {
        targetSel.innerHTML = [
          `<option value="auto" selected>Auto-detect binary target</option>`,
          `<option value="__none__">None (Unsupervised only)</option>`,
          ...cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`),
        ].join("");
      }
      if (timeSel) {
        timeSel.innerHTML = [
          `<option value="auto" selected>Auto-detect time or cycle index</option>`,
          `<option value="__none__">None (Row order only)</option>`,
          ...cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`),
        ].join("");
      }
    } catch (err) {
      if (fileMeta) fileMeta.textContent = `Could not inspect file header: ${err.message}`;
    }
  };

  document.getElementById("load-sample-csv-btn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Loading sample...";
    try {
      const csvText = await ApiClient.getSampleCsvText();
      const sampleFile = new File([csvText], "sample_pump_telemetry.csv", { type: "text/csv" });
      await inspectChosenFile(sampleFile);
      if (nameInput) nameInput.value = "Sample Hydraulic Pump Telemetry";
      setModalStatus("Loaded built-in sample CSV (90 rows). Click 'Upload & Analyze CSV' to ingest.", "info");
    } catch (err) {
      setModalStatus(`Could not load sample CSV: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  });

  const inviteEl = document.getElementById("demo-tour-invite");
  const dismissInvite = () => {
    inviteEl?.classList.add("hidden");
  };

  document.getElementById("dismiss-demo-tour-btn")?.addEventListener("click", dismissInvite);
  document.getElementById("dismiss-demo-tour-x")?.addEventListener("click", dismissInvite);
  inviteEl?.addEventListener("click", (e) => {
    if (e.target === inviteEl) dismissInvite();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && inviteEl && !inviteEl.classList.contains("hidden")) {
      dismissInvite();
    }
  });

  document.getElementById("start-demo-tour-btn")?.addEventListener("click", () => {
    dismissInvite();
    goToTourStep(0);
  });
  document.getElementById("tour-prev-btn")?.addEventListener("click", () => {
    goToTourStep(state.tourStep - 1);
  });
  document.getElementById("tour-next-btn")?.addEventListener("click", async () => {
    if (state.tourStep >= DEMO_TOUR_STEPS.length - 1) {
      state.tourActive = false;
      renderDemoTourBanner();
      showToast("Guided Demo Tour completed — returning to Operational Overview.");
      if (state.currentView !== "overview") {
        setActiveView("overview");
      }
    } else {
      await goToTourStep(state.tourStep + 1);
    }
  });
  document.getElementById("tour-close-btn")?.addEventListener("click", () => {
    state.tourActive = false;
    renderDemoTourBanner();
    showToast("Exited Demo Tour — returned to Operational Overview.");
    if (state.currentView !== "overview") {
      setActiveView("overview");
    }
  });

  window.addEventListener("hashchange", () => {
    if (applyHashToState(window.location.hash)) {
      renderCurrentView();
    }
  });

  document.getElementById("open-upload-modal-btn")?.addEventListener("click", () => {
    setModalStatus("");
    modal?.classList.remove("hidden");
  });
  document.getElementById("csv-upload-close-btn")?.addEventListener("click", closeModal);
  document.getElementById("csv-upload-cancel-btn")?.addEventListener("click", closeModal);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  fileInput?.addEventListener("change", () => inspectChosenFile(fileInput.files?.[0]));

  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone?.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });
  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) inspectChosenFile(dropped);
  });

  document.getElementById("csv-upload-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = selectedCsvFile || fileInput?.files?.[0];
    if (!file) {
      setModalStatus("Please choose or drop a .csv file first.", "error");
      showToast("Please choose a .csv file first.");
      return;
    }
    const origText = submitBtn ? submitBtn.textContent : "Upload & Analyze CSV";
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Processing CSV...";
    }
    setModalStatus(`Uploading and analyzing '${file.name}'...`, "info");
    try {
      const csvText = await file.text();
      if (!csvText.trim()) {
        throw new Error("The selected CSV file is empty.");
      }
      const resp = await ApiClient.uploadCsv({
        filename: file.name,
        csv_text: csvText,
        dataset_name: nameInput?.value.trim() || null,
        target_column: targetSel?.value || "auto",
        time_column: timeSel?.value || "auto",
        data_origin_type: document.getElementById("csv-origin-type")?.value || "user_uploaded_csv",
        baseline_mode: document.getElementById("csv-baseline-mode")?.value || "auto",
      });
      const dsResp = await ApiClient.listDatasets();
      state.datasets = dsResp.datasets || [];
      state.datasetId = resp.dataset_id;
      state.taskName = resp.default_task || "";
      state.recordPos = resp.default_record_pos ?? 0;
      populateDatasetSelector();
      closeModal();
      e.target.reset();
      resetDropzoneUi();
      showToast(`Uploaded '${resp.name}' (${resp.row_count} rows, ${resp.feature_count} signals).`);
      await renderCurrentView();
    } catch (err) {
      setModalStatus(`CSV upload failed: ${err.message}`, "error");
      showToast(`CSV upload failed: ${err.message}`);
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = origText;
      }
    }
  });

  document.getElementById("export-audit-btn")?.addEventListener("click", async (e) => {
    if (!state.datasetId) return;
    const url = ApiClient.getAuditExportUrl(
      state.datasetId,
      "pdf",
      state.taskName,
      state.recordPos,
      true,
      state.ollamaModel || null
    );
    await triggerAuditPdfDownload({
      btn: e.currentTarget,
      url,
      datasetId: state.datasetId,
    });
  });

  document.getElementById("delete-custom-ds-btn")?.addEventListener("click", async () => {
    const activeDs = state.datasets.find((d) => d.dataset_id === state.datasetId);
    if (!activeDs || !activeDs.is_custom) return;
    if (!window.confirm(`Delete uploaded dataset '${activeDs.name}'?`)) return;
    try {
      await ApiClient.deleteCustomDataset(activeDs.dataset_id);
      const dsResp = await ApiClient.listDatasets();
      state.datasets = dsResp.datasets || [];
      const firstLoaded = state.datasets.find((d) => d.is_loaded);
      state.datasetId = firstLoaded ? firstLoaded.dataset_id : "";
      state.recordPos = null;
      populateDatasetSelector();
      showToast(`Deleted '${activeDs.name}'.`);
      await renderCurrentView();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  });

  document.getElementById("mobile-menu-btn")?.addEventListener("click", () => {
    document.getElementById("sidebar")?.classList.add("open");
  });
  document.getElementById("sidebar-close-btn")?.addEventListener("click", () => {
    document.getElementById("sidebar")?.classList.remove("open");
  });
}

async function bootstrap() {
  bindUiControls();
  const healthPill = document.getElementById("backend-health-pill");
  try {
    const [health, dsResp] = await Promise.all([ApiClient.health(), ApiClient.listDatasets()]);
    state.datasets = dsResp.datasets || [];
    populateDatasetSelector();
    const dsSelect = document.getElementById("dataset-select");

    if (!state.datasets.some((d) => d.dataset_id === state.datasetId && d.is_loaded)) {
      const firstLoaded = state.datasets.find((d) => d.is_loaded);
      state.datasetId = firstLoaded ? firstLoaded.dataset_id : "";
      if (dsSelect) dsSelect.value = state.datasetId;
    }

    // Restore deep-linked state from URL hash when present
    applyHashToState(window.location.hash);

    if (healthPill) {
      const totalCount = state.datasets.filter((d) => d.is_loaded).length;
      healthPill.innerHTML = `<span class="pulse-dot"></span><span class="health-text">API Online &middot; ${totalCount} Loaded</span>`;
    }
  } catch (err) {
    if (healthPill) {
      healthPill.innerHTML = `<span class="pulse-dot offline"></span><span class="health-text">API Offline</span>`;
    }
    showToast(`Backend connection error: ${err.message}`);
  }

  await renderCurrentView();

  // Show startup Demo Tour notification card cleanly if datasets are loaded and tour isn't active
  if (!state.tourActive && state.datasets.some((d) => d.is_loaded)) {
    document.getElementById("demo-tour-invite")?.classList.remove("hidden");
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootstrap);
} else {
  bootstrap();
}
