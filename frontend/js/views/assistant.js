/**
 * Grounded Industrial AI Assistant Chat View (Ollama + Verified Evidence)
 * Connects to local Ollama models strictly grounded in verified CausalTwin
 * evidence packets, with automatic fallback if Ollama is stopped.
 */

import { ApiClient } from "../api.js?v=20261206e";
import { escapeHtml, humanizeLabel, showToast } from "../components.js?v=20261206e";

const SUGGESTED = [
  "Why is this machine at risk?",
  "What is the pressure which causes failure?",
  "What is causing the temperature increase?",
  "Which variables are associated with this fault?",
  "Which corrective action can be supported by the available evidence?",
  "What happens if production load or operating conditions change?",
  "How reliable is this model under noisy sensors?",
  "What are the limitations of this analysis?",
];

function formatAssistantText(rawText) {
  // Safely escape HTML, then convert simple line breaks & **bold** cleanly.
  const escaped = escapeHtml(rawText);
  return escaped
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\n/g, "<br/>");
}

export async function renderAssistantView(container, state, handlers) {
  const history = state.chatHistory || [];
  if (history.length === 0) {
    history.push({
      role: "assistant",
      payload: {
        backend_used: "ready",
        model_name: state.ollamaModel || "auto",
        answer:
          `Ready to analyze '${state.datasetId}' (${humanizeLabel(state.taskName)}). ` +
          "Ask any question—such as pressure behavior, temperature shifts, causal pathways, or noise robustness—using your local Ollama model grounded in verified telemetry.",
        evidence_references: [],
        graph_links: [],
        analysis_links: [],
        limitations: [],
      },
    });
    state.chatHistory = history;
  }

  let ollamaInfo = { available: false, models: [], default_model: null };
  try {
    ollamaInfo = await ApiClient.getAssistantModels();
  } catch (_) {
    // fallback silently to unavailable indicator
  }

  if (!state.ollamaModel || (ollamaInfo.models.length && !ollamaInfo.models.includes(state.ollamaModel))) {
    state.ollamaModel = ollamaInfo.default_model || "";
  }

  const modelSelectHtml = ollamaInfo.available
    ? `
      <label class="control-group">
        <span class="control-label">Local Ollama Model</span>
        <select id="assistant-model-select" class="select-input">
          ${ollamaInfo.models
            .map(
              (m) =>
                `<option value="${escapeHtml(m)}" ${m === state.ollamaModel ? "selected" : ""}>${escapeHtml(m)}</option>`
            )
            .join("")}
        </select>
      </label>
    `
    : `<span class="badge status-attention">Ollama Offline (Fallback Active)</span>`;

  function renderMessages() {
    const msgContainer = document.getElementById("chat-messages");
    if (!msgContainer) return;

    msgContainer.innerHTML = history
      .map((entry) => {
        if (entry.role === "user") {
          return `<div class="chat-msg user">${escapeHtml(entry.text)}</div>`;
        }
        const p = entry.payload;
        const engineBadge =
          p.backend_used && p.backend_used.startsWith("ollama:")
            ? `<span class="badge status-healthy" style="margin-bottom:8px;">Ollama &middot; ${escapeHtml(p.model_name)}</span>`
            : p.backend_used === "deterministic_fallback"
            ? `<span class="badge status-attention" style="margin-bottom:8px;">Grounded Fallback</span>`
            : "";

        const refsHtml = (p.evidence_references || []).length
          ? `
            <details class="evidence-panel" style="margin-top:10px;">
              <summary class="evidence-toggle" style="list-style:none;cursor:pointer;">
                <span>Supporting Sources (${p.evidence_references.length})</span>
                <span>Show &#9662;</span>
              </summary>
              <div class="evidence-body">
                ${p.evidence_references
                  .map(
                    (r) => `
                      <div class="ref-item" style="margin-top:6px;">
                        <strong>${escapeHtml(r.module)}</strong> &middot;
                        <span style="color:var(--accent-cyan);">${escapeHtml(r.evidence_level)}</span><br/>
                        ${escapeHtml(r.detail)}
                      </div>
                    `
                  )
                  .join("")}
              </div>
            </details>
          `
          : "";

        const links = [...(p.graph_links || []), ...(p.analysis_links || [])]
          .map(
            (lnk) =>
              `<button type="button" class="pill-btn active" data-nav-view="${escapeHtml(lnk.view)}">${escapeHtml(lnk.label)}</button>`
          )
          .join("");

        return `
          <div class="chat-msg assistant">
            ${engineBadge ? `<div>${engineBadge}</div>` : ""}
            <div style="line-height:1.58;">${formatAssistantText(p.answer)}</div>
            ${refsHtml}
            ${links ? `<div class="toolbar-group" style="margin-top:10px;">${links}</div>` : ""}
          </div>
        `;
      })
      .join("");

    msgContainer.querySelectorAll("[data-nav-view]").forEach((btn) => {
      btn.addEventListener("click", () => handlers.navigate(btn.getAttribute("data-nav-view")));
    });
    msgContainer.scrollTop = msgContainer.scrollHeight;
  }

  const chipsHtml = SUGGESTED.map(
    (q) =>
      `<button type="button" class="pill-btn assistant-chip" data-question="${escapeHtml(q)}" style="text-align:left;">${escapeHtml(q)}</button>`
  ).join("");

  container.innerHTML = `
    <section class="chat-shell">
      <article class="card chat-window">
        <div class="card-header">
          <div>
            <h2 class="card-title">Evidence-Grounded Assistant</h2>
            <p class="card-summary">Active dataset: <span class="mono">${escapeHtml(state.datasetId)}</span> (${escapeHtml(humanizeLabel(state.taskName))})</p>
          </div>
          <div class="toolbar-group">
            ${modelSelectHtml}
            <button type="button" class="btn-secondary" id="chat-clear-btn">Clear Chat</button>
          </div>
        </div>

        <div class="chat-messages" id="chat-messages"></div>

        <form class="chat-input-row" id="chat-form">
          <input type="text" id="chat-input" class="text-input" placeholder="Ask about pressure, temperature, causal links, corrective actions, or limitations..." required />
          <button type="submit" class="btn-primary" id="chat-send-btn">Ask</button>
        </form>
      </article>

      <aside class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="card-header">
          <h2 class="card-title">Suggested Questions</h2>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          ${chipsHtml}
        </div>
        <div style="margin-top:auto;padding-top:10px;border-top:1px solid var(--border-subtle);">
          <p class="card-summary">
            Powered by your local Ollama model strictly grounded in verified telemetry, diagnostics, and stress benchmarks.
          </p>
        </div>
      </aside>
    </section>
  `;

  renderMessages();

  document.getElementById("assistant-model-select")?.addEventListener("change", (e) => {
    state.ollamaModel = e.target.value;
  });

  async function submitQuestion(qText) {
    const trimmed = qText.trim();
    if (!trimmed) return;

    const priorTurns = history
      .filter((h) => h.role === "user" || (h.role === "assistant" && h.payload?.backend_used !== "ready"))
      .slice(-6)
      .map((h) => ({
        role: h.role,
        content: h.role === "user" ? h.text : h.payload.answer,
      }));

    history.push({ role: "user", text: trimmed });
    renderMessages();

    const sendBtn = document.getElementById("chat-send-btn");
    if (sendBtn) {
      sendBtn.disabled = true;
      sendBtn.textContent = "Thinking...";
    }

    try {
      const resp = await ApiClient.askAssistant({
        dataset_id: state.datasetId,
        question: trimmed,
        task_name: state.taskName,
        record_pos: state.recordPos,
        model_name: state.ollamaModel || null,
        history: priorTurns,
        use_ollama: true,
      });
      history.push({ role: "assistant", payload: resp });
      renderMessages();
    } catch (err) {
      showToast(err.message);
      history.push({
        role: "assistant",
        payload: {
          backend_used: "error",
          answer: `Unable to query assistant: ${err.message}`,
          evidence_references: [],
          graph_links: [],
          analysis_links: [],
        },
      });
      renderMessages();
    } finally {
      if (sendBtn) {
        sendBtn.disabled = false;
        sendBtn.textContent = "Ask";
      }
    }
  }

  document.getElementById("chat-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("chat-input");
    const val = input.value;
    input.value = "";
    submitQuestion(val);
  });

  container.querySelectorAll(".assistant-chip").forEach((btn) => {
    btn.addEventListener("click", () => submitQuestion(btn.getAttribute("data-question")));
  });

  document.getElementById("chat-clear-btn")?.addEventListener("click", () => {
    state.chatHistory = [];
    renderAssistantView(container, state, handlers);
  });
}
