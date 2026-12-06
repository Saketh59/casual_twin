/**
 * CausalTwin Frontend Application Controller (Section 11)
 */

import { ApiClient } from "./api.js?v=20261206e";
import {
  escapeHtml,
  originBadge,
  renderEmptyState,
  renderSkeleton,
  showToast,
} from "./components.js?v=20261206e";
import { renderOverviewView } from "./views/overview.js?v=20261206e";
import { renderMonitoringView } from "./views/monitoring.js?v=20261206e";
import { renderCausalView } from "./views/causal.js?v=20261206e";
import { renderPredictionView } from "./views/prediction.js?v=20261206e";
import { renderWhatIfView } from "./views/whatif.js?v=20261206e";
import { renderDecisionsView } from "./views/decisions.js?v=20261206e";
import { renderBenchmarkingView } from "./views/benchmarking.js?v=20261206e";
import { renderAssistantView } from "./views/assistant.js?v=20261206e";

const VIEW_HEADERS = {
  overview: {
    title: "Operational Overview",
    subtitle: "Don't just predict failures. Discover why they happen.",
  },
  monitoring: {
    title: "Machine Monitoring",
    subtitle: "Real sensor telemetry, baseline bounds, and temporal trends.",
  },
  causal: {
    title: "Interactive Causal Graph",
    subtitle: "Observational candidate temporal relationships with confidence and delays.",
  },
  prediction: {
    title: "Failure Prediction & Explainable AI",
    subtitle: "Leakage-free failure risk models and SHAP explanations.",
  },
  whatif: {
    title: "What-If Sensitivity Simulator",
    subtitle: "Model-based input sensitivity within observed dataset bounds.",
  },
  decisions: {
    title: "Interventions, Timing & Side Effects",
    subtitle: "Scientific evidence gating and missing experimental requirements.",
  },
  benchmarking: {
    title: "Stress Testing & Benchmarking",
    subtitle: "Reproducible noise curves, fault scenarios, and promotion decisions.",
  },
  assistant: {
    title: "Industrial AI Assistant",
    subtitle: "Answers strictly grounded in verified CausalTwin evidence.",
  },
};

const state = {
  datasets: [],
  datasetId: "uci_hydraulic_447",
  taskName: "cooler_severe",
  recordPos: null,
  currentView: "overview",
};

function updateHeaderCopy() {
  const meta = VIEW_HEADERS[state.currentView] || VIEW_HEADERS.overview;
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-subtitle").textContent = meta.subtitle;
}

function populateDatasetSelector() {
  const dsSelect = document.getElementById("dataset-select");
  if (!dsSelect) return;
  dsSelect.innerHTML = [
    `<option value="">No dataset active (Empty State)</option>`,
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
  if (delBtn) {
    delBtn.classList.toggle("hidden", !(activeDs && activeDs.is_custom));
  }
  if (expBtn) {
    expBtn.classList.toggle("hidden", !(activeDs && activeDs.is_loaded));
  }
  if (!activeDs) {
    originWrap.innerHTML = "";
    taskGroup.classList.add("hidden");
    recGroup.classList.add("hidden");
    return;
  }

  taskGroup.classList.remove("hidden");
  recGroup.classList.remove("hidden");
  originWrap.innerHTML = originBadge(activeDs.data_origin_type);
  const recInputEl = document.getElementById("record-input");
  if (recInputEl && state.recordPos !== null && state.recordPos !== undefined) {
    recInputEl.value = String(state.recordPos);
  }

  const tasks = activeDs.available_tasks || [];
  if (!tasks.includes(state.taskName)) {
    state.taskName = activeDs.default_task || tasks[0] || "";
  }
  taskSelect.innerHTML = tasks
    .map((t) => `<option value="${escapeHtml(t)}" ${t === state.taskName ? "selected" : ""}>${escapeHtml(t)}</option>`)
    .join("");
}

async function renderCurrentView() {
  const container = document.getElementById("view-container");
  updateHeaderCopy();
  syncSelectors();

  if (!state.datasetId) {
    renderEmptyState(state.datasets, (selectedId) => {
      state.datasetId = selectedId;
      state.recordPos = null;
      document.getElementById("dataset-select").value = selectedId;
      renderCurrentView();
    });
    return;
  }

  renderSkeleton(container);

  try {
    if (state.currentView === "overview") {
      const data = await ApiClient.getOverview(state.datasetId, state.taskName, state.recordPos);
      state.recordPos = data.record_pos;
      document.getElementById("record-input").value = String(data.record_pos);
      renderOverviewView(container, data, {
        navigate: (viewName) => setActiveView(viewName),
      });
      return;
    }

    if (state.currentView === "monitoring") {
      await renderMonitoringView(container, state);
      return;
    }

    if (state.currentView === "causal") {
      await renderCausalView(container, state);
      return;
    }

    if (state.currentView === "prediction") {
      await renderPredictionView(container, state);
      return;
    }

    if (state.currentView === "whatif") {
      await renderWhatIfView(container, state);
      return;
    }

    if (state.currentView === "decisions") {
      await renderDecisionsView(container, state);
      return;
    }

    if (state.currentView === "benchmarking") {
      await renderBenchmarkingView(container, state);
      return;
    }

    if (state.currentView === "assistant") {
      await renderAssistantView(container, state, {
        navigate: (viewName) => setActiveView(viewName),
      });
      return;
    }

    // Fallback to Overview if unknown route
    setActiveView("overview");
  } catch (err) {
    showToast(err.message || "Failed to load view data");
    container.innerHTML = `
      <section class="card">
        <h2 class="card-title">Unable to Load View</h2>
        <p class="card-summary" style="color:var(--status-critical);margin-top:8px;">${escapeHtml(err.message)}</p>
      </section>
    `;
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

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setActiveView(btn.getAttribute("data-view")));
  });

  document.getElementById("dataset-select")?.addEventListener("change", (e) => {
    state.datasetId = e.target.value;
    state.recordPos = null;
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

  // CSV Upload Modal Wiring (always bound immediately, never blocked on backend startup fetch)
  const modal = document.getElementById("csv-upload-modal");
  const fileInput = document.getElementById("csv-file-input");
  const fileMeta = document.getElementById("csv-file-meta");
  const nameInput = document.getElementById("csv-dataset-name");
  const targetSel = document.getElementById("csv-target-select");
  const timeSel = document.getElementById("csv-time-select");
  const statusBox = document.getElementById("csv-upload-status");
  const submitBtn = document.getElementById("csv-upload-submit-btn");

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

  document.getElementById("open-upload-modal-btn")?.addEventListener("click", () => {
    setModalStatus("");
    modal?.classList.remove("hidden");
  });
  document.getElementById("csv-upload-close-btn")?.addEventListener("click", closeModal);
  document.getElementById("csv-upload-cancel-btn")?.addEventListener("click", closeModal);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  fileInput?.addEventListener("change", async () => {
    setModalStatus("");
    const file = fileInput.files?.[0];
    if (!file) return;
    if (nameInput && !nameInput.value.trim()) {
      nameInput.value = file.name.replace(/\.csv$/i, "");
    }
    try {
      const sliceText = await file.slice(0, 65536).text();
      const firstLine = sliceText.split(/\r?\n/).find((l) => l.trim().length > 0) || "";
      const cols = parseCsvHeaderLine(firstLine);
      if (fileMeta) {
        fileMeta.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB) · ${cols.length} columns detected`;
      }
      if (targetSel) {
        targetSel.innerHTML = [
          `<option value="auto" selected>Auto-detect binary fault target (or Unsupervised)</option>`,
          `<option value="__none__">None (Unsupervised Anomaly Detection)</option>`,
          ...cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`),
        ].join("");
      }
      if (timeSel) {
        timeSel.innerHTML = [
          `<option value="auto" selected>Auto-detect timestamp or cycle index</option>`,
          `<option value="__none__">None (Treat rows as ordered)</option>`,
          ...cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`),
        ].join("");
      }
    } catch (err) {
      if (fileMeta) fileMeta.textContent = `Could not inspect file header: ${err.message}`;
    }
  });

  document.getElementById("csv-upload-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput?.files?.[0];
    if (!file) {
      setModalStatus("Please choose a .csv file first.", "error");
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
      if (fileMeta) fileMeta.textContent = "Select a CSV file with numeric sensor columns (minimum 10 rows).";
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

  document.getElementById("export-audit-btn")?.addEventListener("click", () => {
    if (!state.datasetId) return;
    const url = ApiClient.getAuditExportUrl(state.datasetId, "json", state.taskName, state.recordPos);
    window.open(url, "_blank");
    showToast("Exporting verified JSON audit record...");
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

    healthPill.innerHTML = `<span class="pulse-dot"></span><span>API Online &middot; ${health.loaded_datasets.length} Datasets</span>`;
  } catch (err) {
    healthPill.innerHTML = `<span style="color:var(--status-critical);">Backend Offline</span>`;
    showToast(`Backend connection error: ${err.message}`);
  }

  await renderCurrentView();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootstrap);
} else {
  bootstrap();
}
