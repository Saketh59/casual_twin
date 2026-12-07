/**
 * Grounded Industrial AI Assistant Chat View
 * Light conversational workspace backed by Ollama + verified CausalTwin evidence citations.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import { escapeHtml, humanizeLabel, showToast } from "../components.js?v=20261207r6";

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

function formatInlineMarkdown(escapedLine) {
  const codeSpans = [];
  let text = escapedLine.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code class="chat-md-code">${code}</code>`);
    return `@@CODESPAN_${idx}@@`;
  });
  text = text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[\s(])\*([^*]+?)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
  // Highlight verified sensor identifiers outside placeholders/tags cleanly
  text = text.replace(
    /\b((?:PS|TS|FS|VS)[1-6]|EPS1|CP|CE|SE|XMEAS_\d+|XMV_\d+|[A-Za-z0-9]+_(?:mean|std|min|max))\b/g,
    '<span class="chat-sensor-token">$1</span>'
  );
  return text.replace(/@@CODESPAN_(\d+)@@/g, (_, idx) => codeSpans[Number(idx)] || "");
}

function formatAssistantText(rawText) {
  const escaped = escapeHtml(rawText || "");
  const lines = escaped.split(/\r?\n/);
  const out = [];
  let listType = null;

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      closeList();
      out.push(`<h4 class="chat-md-h">${formatInlineMarkdown(hMatch[2])}</h4>`);
      continue;
    }
    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        out.push('<ul class="chat-md-list">');
      }
      out.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
    if (olMatch) {
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        out.push('<ol class="chat-md-list">');
      }
      out.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p class="chat-md-p">${formatInlineMarkdown(trimmed)}</p>`);
  }
  closeList();
  return out.join("") || '<p class="chat-md-p"></p>';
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
          "Ask any question about sensor deviations, fault risk drivers, candidate causal pathways, noise robustness, or scientific limitations.",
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
    // fallback cleanly to deterministic indicator
  }

  if (!state.ollamaModel || (ollamaInfo.models.length && !ollamaInfo.models.includes(state.ollamaModel))) {
    state.ollamaModel = ollamaInfo.default_model || "";
  }

  const modelSelectHtml = ollamaInfo.available
    ? `
      <label class="control-group" style="flex-direction:row;align-items:center;gap:6px;">
        <span class="control-label">Ollama Model</span>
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
    : `<span class="badge status-attention">Ollama Offline (Grounded Fallback Active)</span>`;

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

        const gChk = p.grounding_check || null;
        const isStreaming = Boolean(p.streaming);
        const streamBadge = isStreaming
          ? `<span class="badge status-attention" style="margin-bottom:8px;">Streaming...</span>`
          : "";
        const groundingBadge = !isStreaming && gChk && p.backend_used !== "ready" && p.backend_used !== "error"
          ? gChk.grounding_guard_triggered
            ? `<span class="badge status-attention" style="margin-bottom:8px;">Grounding Guard Fallback (Rejected: ${escapeHtml((gChk.rejected_claims || []).join(", "))})</span>`
            : `<span class="badge badge-evidence" style="margin-bottom:8px;">Grounding Verified &middot; ${Number(gChk.packet_matched_count || 0)} packet + ${Number(gChk.derived_matched_count || 0)} derived</span>`
          : "";

        const traceRows = ((gChk && gChk.claim_trace) || []).slice(0, 6);
        const traceHtml = traceRows.length
          ? `<div class="ref-item" style="margin-top:8px;"><strong>Numeric &amp; Sensor Grounding Trace</strong><br/>${traceRows
              .map((t) => `<span class="mono">${escapeHtml(t.token)}</span> (${escapeHtml(t.category)})`)
              .join(" &middot; ")}</div>`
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
                        <span style="color:var(--accent);font-weight:600;">${escapeHtml(r.evidence_level)}</span><br/>
                        ${escapeHtml(r.detail)}
                      </div>
                    `
                  )
                  .join("")}
                ${traceHtml}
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
          <div class="chat-msg assistant" ${isStreaming ? 'data-streaming="1"' : ""}>
            ${(engineBadge || groundingBadge || streamBadge) ? `<div style="display:flex;gap:6px;flex-wrap:wrap;">${streamBadge}${engineBadge}${groundingBadge}</div>` : ""}
            <div ${isStreaming ? 'id="streaming-chat-body"' : ""} style="line-height:1.6;">${formatAssistantText(p.answer || (isStreaming ? "Querying verified telemetry..." : ""))}</div>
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
      `<button type="button" class="pill-btn assistant-chip" data-question="${escapeHtml(q)}" style="text-align:left;border-radius:var(--radius-sm);padding:8px 10px;">${escapeHtml(q)}</button>`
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
          <input type="text" id="chat-input" class="text-input" placeholder="Ask about pressure, temperature, causal pathways, or model limitations..." required />
          <button type="submit" class="btn-primary" id="chat-send-btn">Ask</button>
        </form>
      </article>

      <aside class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="card-header" style="margin-bottom:2px;">
          <h2 class="card-title">Suggested Prompts</h2>
        </div>
        <div style="display:flex;flex-direction:column;gap:7px;">
          ${chipsHtml}
        </div>
        <div style="margin-top:auto;padding-top:10px;border-top:1px solid var(--border);">
          <p class="card-summary">
            Every response is strictly grounded in observed telemetry, diagnostics, causal candidates, and scientific decision gates.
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
    const draftEntry = {
      role: "assistant",
      payload: {
        streaming: true,
        backend_used: "streaming",
        model_name: state.ollamaModel || "auto",
        answer: "",
        evidence_references: [],
        graph_links: [],
        analysis_links: [],
      },
    };
    history.push(draftEntry);
    renderMessages();

    const sendBtn = document.getElementById("chat-send-btn");
    if (sendBtn) {
      sendBtn.disabled = true;
      sendBtn.textContent = "Streaming...";
    }

    try {
      const resp = await ApiClient.askAssistantStream(
        {
          dataset_id: state.datasetId,
          question: trimmed,
          task_name: state.taskName,
          record_pos: state.recordPos,
          model_name: state.ollamaModel || null,
          history: priorTurns,
          use_ollama: true,
        },
        {
          onMeta: (meta) => {
            draftEntry.payload.evidence_references = meta.evidence_references || [];
            draftEntry.payload.graph_links = meta.graph_links || [];
            draftEntry.payload.analysis_links = meta.analysis_links || [];
          },
          onToken: (tok) => {
            draftEntry.payload.answer += tok.delta || "";
            const liveBody = document.getElementById("streaming-chat-body");
            if (liveBody) {
              liveBody.innerHTML = formatAssistantText(draftEntry.payload.answer);
              const msgContainer = document.getElementById("chat-messages");
              if (msgContainer) msgContainer.scrollTop = msgContainer.scrollHeight;
            }
          },
          onFinal: (finalEvt) => {
            draftEntry.payload = { ...finalEvt, streaming: false };
          },
        }
      );
      if (resp && draftEntry.payload.streaming) {
        draftEntry.payload = { ...resp, streaming: false };
      }
      renderMessages();
    } catch (err) {
      showToast(err.message);
      draftEntry.payload = {
        streaming: false,
        backend_used: "error",
        answer: `Unable to query assistant: ${err.message}`,
        evidence_references: [],
        graph_links: [],
        analysis_links: [],
      };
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
