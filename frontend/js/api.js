/**
 * CausalTwin REST API Client (Section 11)
 * Communicates strictly with the verified FastAPI backend.
 */

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      if (payload && payload.detail) {
        detail = payload.detail;
      }
    } catch (_) {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return response.json();
}

export const ApiClient = {
  health: () => requestJson("/api/health"),
  listDatasets: () => requestJson("/api/datasets"),
  uploadCsv: (body) =>
    requestJson("/api/datasets/upload", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deleteCustomDataset: (datasetId) =>
    requestJson(`/api/datasets/${encodeURIComponent(datasetId)}`, {
      method: "DELETE",
    }),
  getOverview: (datasetId, taskName, recordPos) => {
    const params = new URLSearchParams();
    if (taskName) params.set("task_name", taskName);
    if (recordPos !== null && recordPos !== undefined) {
      params.set("record_pos", String(recordPos));
    }
    const qs = params.toString();
    return requestJson(`/api/overview/${encodeURIComponent(datasetId)}${qs ? `?${qs}` : ""}`);
  },
  getMonitoringSummary: (datasetId) =>
    requestJson(`/api/monitoring/${encodeURIComponent(datasetId)}/summary`),
  getMonitoringQueue: (datasetId, taskName, limit = 12) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (taskName) params.set("task_name", taskName);
    return requestJson(`/api/monitoring/${encodeURIComponent(datasetId)}/queue?${params.toString()}`);
  },
  getMonitoringTrends: (datasetId, query = {}) => {
    const params = new URLSearchParams(query);
    const qs = params.toString();
    return requestJson(`/api/monitoring/${encodeURIComponent(datasetId)}/trends${qs ? `?${qs}` : ""}`);
  },
  getPrediction: (datasetId, taskName) =>
    requestJson(`/api/prediction/${encodeURIComponent(datasetId)}${taskName ? `?task_name=${encodeURIComponent(taskName)}` : ""}`),
  explainRecord: (datasetId, recordPos, taskName) =>
    requestJson(`/api/prediction/${encodeURIComponent(datasetId)}/explain/${recordPos}${taskName ? `?task_name=${encodeURIComponent(taskName)}` : ""}`),
  getShapVsCausal: (datasetId, taskName, recordPos) => {
    const params = new URLSearchParams();
    if (taskName) params.set("task_name", taskName);
    if (recordPos !== null && recordPos !== undefined) params.set("record_pos", String(recordPos));
    const qs = params.toString();
    return requestJson(`/api/analysis/${encodeURIComponent(datasetId)}/shap-vs-causal${qs ? `?${qs}` : ""}`);
  },
  getDiagnosis: (datasetId) =>
    requestJson(`/api/diagnosis/${encodeURIComponent(datasetId)}`),
  getCausal: (datasetId, query = {}) => {
    const params = new URLSearchParams(query);
    const qs = params.toString();
    return requestJson(`/api/causal/${encodeURIComponent(datasetId)}${qs ? `?${qs}` : ""}`);
  },
  runScmShock: (datasetId, body) =>
    requestJson(`/api/causal/${encodeURIComponent(datasetId)}/scm-shock`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getCrossMachineTransfer: () => requestJson("/api/causal/transfer"),
  getDrift: (datasetId, taskName) =>
    requestJson(`/api/drift/${encodeURIComponent(datasetId)}${taskName ? `?task_name=${encodeURIComponent(taskName)}` : ""}`),
  runFaultInjection: (datasetId, body) =>
    requestJson(`/api/fault-injection/${encodeURIComponent(datasetId)}/run`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getAuditExportUrl: (datasetId, format = "pdf", taskName = null, recordPos = null, useLlm = true, modelName = null) => {
    const params = new URLSearchParams({ format, use_llm: String(Boolean(useLlm)) });
    if (taskName) params.set("task_name", taskName);
    if (recordPos !== null && recordPos !== undefined) params.set("record_pos", String(recordPos));
    if (modelName) params.set("model_name", modelName);
    return `/api/audit/${encodeURIComponent(datasetId)}/export?${params.toString()}`;
  },
  getWhatIfControls: (datasetId, taskName, recordPos) => {
    const params = new URLSearchParams();
    if (taskName) params.set("task_name", taskName);
    if (recordPos !== null && recordPos !== undefined) {
      params.set("record_pos", String(recordPos));
    }
    const qs = params.toString();
    return requestJson(`/api/whatif/${encodeURIComponent(datasetId)}/controls${qs ? `?${qs}` : ""}`);
  },
  simulateWhatIf: (datasetId, body) =>
    requestJson(`/api/whatif/${encodeURIComponent(datasetId)}/simulate`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getDecisions: (datasetId) =>
    requestJson(`/api/decisions/${encodeURIComponent(datasetId)}`),
  getBenchmarking: (datasetId, taskName) =>
    requestJson(`/api/benchmarking/${encodeURIComponent(datasetId)}${taskName ? `?task_name=${encodeURIComponent(taskName)}` : ""}`),
  getAssistantModels: () => requestJson("/api/assistant/models"),
  askAssistant: (body) =>
    requestJson("/api/assistant/ask", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getSampleCsvText: async () => {
    const res = await fetch("/api/datasets/sample-csv");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.text();
  },
  askAssistantStream: async (body, { onMeta, onToken, onFinal } = {}) => {
    const response = await fetch("/api/assistant/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errJson = await response.json();
        if (errJson && errJson.detail) detail = errJson.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    if (!response.body || !response.body.getReader) {
      const fallback = await requestJson("/api/assistant/ask", {
        method: "POST",
        body: JSON.stringify(body),
      });
      if (onFinal) onFinal(fallback);
      return fallback;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalPayload = null;
    while (true) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = done ? "" : lines.pop();
      for (const rawLine of lines) {
        const trimmed = rawLine.trim();
        if (!trimmed) continue;
        const evt = JSON.parse(trimmed);
        if (evt.type === "meta" && onMeta) onMeta(evt);
        else if (evt.type === "token" && onToken) onToken(evt);
        else if (evt.type === "final") {
          finalPayload = evt;
          if (onFinal) onFinal(evt);
        }
      }
      if (done) break;
    }
    return finalPayload;
  },
};
