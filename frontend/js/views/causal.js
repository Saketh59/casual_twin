/**
 * Interactive Causal Graph View using Cytoscape.js (Section 12)
 * Strictly displays Level 2 Candidate Temporal Causal Relationships when supported,
 * and an informative unavailable state when not supported (e.g., AI4I 2020).
 */

import { ApiClient } from "../api.js?v=20261206e";
import {
  bindEvidenceToggles,
  createEvidencePanel,
  escapeHtml,
  originBadge,
  statusBadge,
} from "../components.js?v=20261206e";

const ROLE_COLORS = {
  process_sensor: "#22d3ee",
  physical_sensor: "#22d3ee",
  control_valve: "#8b5cf6",
  virtual_efficiency: "#3b82f6",
};

function buildCytoscapeElements(causalData, tierFilter) {
  const edgesFiltered = (causalData.edges || []).filter((e) => {
    if (tierFilter === "ALL") return true;
    return e.confidence_tier === tierFilter;
  });

  const nodes = (causalData.nodes || []).map((n) => ({
    data: {
      id: n.id,
      label: n.id,
      fullLabel: n.label,
      unit: n.unit,
      category: n.category,
      role: n.role,
      meanValue: n.mean_value,
      stdValue: n.std_value,
      color: ROLE_COLORS[n.role] || "#22d3ee",
    },
  }));

  const edges = edgesFiltered.map((e) => ({
    data: {
      id: e.id,
      source: e.source,
      target: e.target,
      label: `${e.lag_label} (${e.effect_strength >= 0 ? "+" : ""}${Number(e.effect_strength).toFixed(2)})`,
      lagLabel: e.lag_label,
      effectStrength: e.effect_strength,
      qValue: e.q_value,
      pValue: e.p_value,
      grangerP: e.granger_p_value,
      grangerF: e.granger_f_stat,
      confidenceTier: e.confidence_tier,
      evidenceLevel: e.evidence_level,
      explanation: e.explanation,
      edgeColor: e.effect_strength >= 0 ? "#10b981" : "#f59e0b",
      width: Math.max(1.8, Math.min(6.0, Math.abs(e.effect_strength) * 7.5)),
    },
  }));

  return { elements: [...nodes, ...edges], edgesFiltered };
}

function renderUnsupportedCausal(container, causalData) {
  container.innerHTML = `
    <section class="empty-state">
      <div style="margin-bottom:10px;">${originBadge(causalData.data_origin_type)}</div>
      <h2>Temporal Causal Graph Unavailable</h2>
      <p>
        Compatibility status for <strong>${escapeHtml(causalData.dataset_id)}</strong> is
        <span class="badge status-critical">${escapeHtml(causalData.compatibility_status)}</span>.
        ${escapeHtml((causalData.limitations || [])[0] || "Temporal causal discovery is not supported.")}
      </p>
      <p class="card-summary" style="margin-top:8px;">
        CausalTwin refuses to fabricate causal nodes or edges where timestamps and empirical causal assumptions are absent.
      </p>
    </section>
  `;
}

export async function renderCausalView(container, state) {
  const query = {};
  if (state.datasetId === "uci_hydraulic_447") {
    query.regime = state.causalRegime || "cooler_degraded";
  } else if (state.datasetId === "tep_benchmark") {
    query.fault_id = String(state.causalFaultId ?? 4);
  }

  const [causalData, recordAssessment, transferData] = await Promise.all([
    ApiClient.getCausal(state.datasetId, query),
    state.recordPos !== null && state.recordPos !== undefined
      ? ApiClient.getOverview(state.datasetId, state.taskName, state.recordPos).catch(() => null)
      : Promise.resolve(null),
    ApiClient.getCrossMachineTransfer().catch(() => null),
  ]);

  if (causalData.status !== "completed") {
    renderUnsupportedCausal(container, causalData);
    return;
  }

  const readingsMap = {};
  const abnormalMap = {};
  if (recordAssessment && recordAssessment.machine_health) {
    Object.entries(recordAssessment.machine_health.primary_readings || {}).forEach(([k, v]) => {
      const baseKey = k.replace(/_mean$/, "");
      readingsMap[k] = v;
      readingsMap[baseKey] = v;
    });
    (recordAssessment.machine_health.abnormal_sensors || []).forEach((s) => {
      const baseKey = s.channel.replace(/_mean$/, "");
      abnormalMap[s.channel] = s;
      abnormalMap[baseKey] = s;
    });
  }

  const regimeControlsHtml =
    state.datasetId === "uci_hydraulic_447"
      ? `
        <label class="control-group">
          <span class="control-label">Hydraulic Regime (1 Hz Residuals)</span>
          <select id="causal-regime-select" class="select-input">
            <option value="cooler_degraded" ${query.regime === "cooler_degraded" ? "selected" : ""}>Cooler Degraded (cooler=3)</option>
            <option value="pump_leakage" ${query.regime === "pump_leakage" ? "selected" : ""}>Pump Leakage (leakage=2)</option>
            <option value="accumulator_degraded" ${query.regime === "accumulator_degraded" ? "selected" : ""}>Accumulator Loss (90 bar)</option>
          </select>
        </label>
      `
      : state.datasetId === "tep_benchmark"
      ? `
        <label class="control-group">
          <span class="control-label">TEP Scenario (3-min Trajectory)</span>
          <select id="causal-fault-select" class="select-input">
            <option value="0" ${String(query.fault_id) === "0" ? "selected" : ""}>Fault 0 (Normal Operation)</option>
            <option value="1" ${String(query.fault_id) === "1" ? "selected" : ""}>Fault 1 (A/C Feed Ratio Step)</option>
            <option value="4" ${String(query.fault_id) === "4" ? "selected" : ""}>Fault 4 (Reactor Cooling Water Temp)</option>
            <option value="6" ${String(query.fault_id) === "6" ? "selected" : ""}>Fault 6 (A Feed Loss)</option>
          </select>
        </label>
      `
      : "";

  const pathwaysHtml = (causalData.suspected_pathways || [])
    .map(
      (p, idx) => `
        <button type="button" class="pill-btn pathway-btn" data-pathway-idx="${idx}">
          ${escapeHtml(p.nodes.join(" → "))} (${escapeHtml(p.total_lag_seconds)}s)
        </button>
      `
    )
    .join("");

  container.innerHTML = `
    <section class="card">
      <div class="toolbar-row">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
            <span class="badge badge-evidence">Observational Candidate Graph</span>
            ${originBadge(causalData.data_origin_type)}
          </div>
          <p class="card-summary" style="color:var(--text-primary);">
            ${escapeHtml(causalData.regime_description)} &middot; ${escapeHtml(causalData.method)}
          </p>
        </div>
        <div class="toolbar-group">
          ${regimeControlsHtml}
        </div>
      </div>

      <div class="toolbar-row" style="margin-top:14px;">
        <div class="toolbar-group">
          <input type="search" id="causal-search-input" class="text-input" placeholder="Search sensor node..." aria-label="Search causal graph nodes" />
          <button type="button" class="pill-btn active" data-tier="ALL">All Tiers (${causalData.edges.length})</button>
          <button type="button" class="pill-btn" data-tier="High">High Confidence</button>
          <button type="button" class="pill-btn" data-tier="Moderate">Moderate</button>
        </div>
        <div class="toolbar-group">
          <select id="causal-layout-select" class="select-input" aria-label="Graph layout">
            <option value="breadthfirst">Hierarchical Layout</option>
            <option value="cose">Force-Directed Layout</option>
            <option value="circle">Circular Layout</option>
          </select>
          <button type="button" class="btn-secondary" id="causal-fit-btn">Fit Graph</button>
          <button type="button" class="btn-secondary" id="causal-clear-btn">Clear Highlight</button>
        </div>
      </div>

      ${
        pathwaysHtml
          ? `<div style="margin-top:12px;">
               <span class="control-label" style="display:block;margin-bottom:6px;">Suspected Failure Pathways (Click to Highlight)</span>
               <div class="toolbar-group">${pathwaysHtml}</div>
             </div>`
          : ""
      }
    </section>

    <section class="causal-layout">
      <article class="card" style="padding:12px;">
        <div id="cy-graph" class="cy-container" aria-label="Interactive candidate causal graph"></div>
        <div class="toolbar-row" style="margin-top:10px;font-size:12px;color:var(--text-secondary);">
          <span>Green arrows: positive lagged effect &middot; Amber arrows: negative lagged effect &middot; Cyan: sensors &middot; Violet: valves</span>
          <span>Zoom, pan, or click any node/edge to inspect evidence</span>
        </div>
      </article>

      <aside class="card inspector-card" id="causal-inspector">
        <div class="card-header">
          <h2 class="card-title">Variable &amp; Link Inspector</h2>
          <span class="badge badge-evidence">Observational Candidate</span>
        </div>
        <p class="card-summary">
          Click any variable node or directed arrow in the causal graph to inspect its lag time, statistical confidence, current reading, and scientific limitations.
        </p>
        ${createEvidencePanel("Assumptions & Scientific Limitations", [
          ...(causalData.assumptions || []),
          ...(causalData.limitations || []),
        ])}
      </aside>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Observational Lagged Structural Equations (SCM)</h2>
            <p class="card-summary">${escapeHtml((causalData.structural_equations || {}).scientific_note || "Linear lagged regression fitted observationally over discovered parents.")}</p>
          </div>
          <span class="badge badge-evidence">${escapeHtml(((causalData.structural_equations || {}).equations || []).length)} Equations</span>
        </div>
        ${
          ((causalData.structural_equations || {}).equations || []).length
            ? `<div class="data-table-wrap">
                 <table class="data-table">
                   <thead>
                     <tr>
                       <th>Target</th>
                       <th>Fitted Lagged Equation</th>
                       <th>R&sup2;</th>
                       <th>Resid Std</th>
                     </tr>
                   </thead>
                   <tbody>
                     ${causalData.structural_equations.equations
                       .slice(0, 8)
                       .map(
                         (eq) => `
                           <tr>
                             <td><strong>${escapeHtml(eq.target)}</strong></td>
                             <td class="mono" style="font-size:11.5px;">${escapeHtml(eq.equation)}</td>
                             <td class="mono">${Number(eq.r2).toFixed(3)}</td>
                             <td class="mono">${Number(eq.residual_std).toFixed(3)}</td>
                           </tr>
                         `
                       )
                       .join("")}
                   </tbody>
                 </table>
               </div>`
            : `<p class="card-summary">No lagged structural equations available for this view.</p>`
        }
      </article>

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Multi-Machine Physical-Domain Causal Alignment</h2>
            <p class="card-summary">Cross-asset comparison across loaded temporal machines (${escapeHtml(transferData?.compared_machine_count || 0)} machines &middot; ${escapeHtml(transferData?.domain_motif_overlap_pct ?? 0)}% motif overlap)</p>
          </div>
          <span class="badge badge-evidence">Transfer Hypotheses</span>
        </div>
        ${
          transferData && (transferData.shared_domain_motifs || []).length
            ? `<div class="sensor-list">
                 ${transferData.shared_domain_motifs
                   .slice(0, 6)
                   .map(
                     (m) => `
                       <div class="sensor-row">
                         <span class="sensor-name"><strong>${escapeHtml(m.motif)}</strong> (${escapeHtml(m.machines.join(", "))})</span>
                         <span class="sensor-val">${m.machine_count} assets</span>
                       </div>
                     `
                   )
                   .join("")}
               </div>`
            : `<p class="card-summary">At least two temporal machines with cross-domain causal links are needed to display shared motifs (${escapeHtml((transferData?.machine_specific_motifs || []).length)} asset-specific motifs detected).</p>`
        }
        <p class="card-summary" style="margin-top:10px;font-size:12px;">
          ${escapeHtml(((transferData?.limitations || [])[1]) || "Shared domain motifs represent candidate analogies; parameters do not transfer zero-shot across plants.")}
        </p>
      </article>
    </section>
  `;

  bindEvidenceToggles(container);

  let activeTier = "ALL";
  let cy = null;

  function renderGraph(layoutName = "breadthfirst") {
    if (!window.cytoscape) return;
    const { elements } = buildCytoscapeElements(causalData, activeTier);
    if (cy) cy.destroy();

    cy = window.cytoscape({
      container: document.getElementById("cy-graph"),
      elements,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)",
            label: "data(label)",
            color: "#f8fafc",
            "font-size": "12px",
            "font-weight": 600,
            "text-valign": "bottom",
            "text-margin-y": 6,
            width: 34,
            height: 34,
            "border-width": 2,
            "border-color": "#0b1322",
          },
        },
        {
          selector: "edge",
          style: {
            width: "data(width)",
            "line-color": "data(edgeColor)",
            "target-arrow-color": "data(edgeColor)",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            label: "data(label)",
            "font-size": "10px",
            color: "#cbd5e1",
            "text-background-color": "#090f1d",
            "text-background-opacity": 0.85,
            "text-background-padding": "2px",
            opacity: 0.88,
          },
        },
        {
          selector: ".dimmed",
          style: { opacity: 0.14 },
        },
        {
          selector: ".highlighted",
          style: {
            opacity: 1,
            "border-width": 3.5,
            "border-color": "#ffffff",
            "z-index": 20,
          },
        },
      ],
      layout: {
        name: layoutName,
        directed: true,
        padding: 28,
        animate: false,
      },
    });

    cy.on("tap", "node", (evt) => {
      const node = evt.target;
      const d = node.data();
      cy.elements().removeClass("highlighted dimmed");
      const hood = node.closedNeighborhood();
      cy.elements().difference(hood).addClass("dimmed");
      hood.addClass("highlighted");

      const live = readingsMap[d.id];
      const abn = abnormalMap[d.id];
      const currentVal = live ? `${live.value} ${live.unit || ""}` : `${d.meanValue} ${d.unit || ""} (regime mean)`;
      const healthHtml = live ? statusBadge(live.severity === "Normal" ? "Healthy" : live.severity) : `<span class="badge badge-evidence">${escapeHtml(d.category)}</span>`;
      const incoming = node.incomers("edge").map((e) => `${e.data("source")} (${e.data("lagLabel")}, r=${e.data("effectStrength")})`);
      const outgoing = node.outgoers("edge").map((e) => `${e.data("target")} (${e.data("lagLabel")}, r=${e.data("effectStrength")})`);

      const inspector = document.getElementById("causal-inspector");
      inspector.innerHTML = `
        <div class="card-header">
          <div>
            <h2 class="card-title">Selected Variable</h2>
            <div style="font-size:18px;font-weight:700;margin-top:4px;">${escapeHtml(d.fullLabel)} (${escapeHtml(d.id)})</div>
          </div>
          ${healthHtml}
        </div>
        <div class="kv-grid">
          <div class="kv-item">
            <div class="kv-label">Observed Value</div>
            <div class="kv-value mono">${escapeHtml(currentVal)}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Regime Mean &plusmn; Std</div>
            <div class="kv-value mono">${escapeHtml(d.meanValue)} &plusmn; ${escapeHtml(d.stdValue)} ${escapeHtml(d.unit || "")}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Role</div>
            <div class="kv-value">${escapeHtml(d.role.replace("_", " "))}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Connected Edges</div>
            <div class="kv-value mono">${incoming.length} in / ${outgoing.length} out</div>
          </div>
        </div>
        ${abn ? `<p class="card-summary" style="color:var(--status-attention);">Active deviation in selected sample: z = ${escapeHtml(abn.z_score)}</p>` : ""}
        <div>
          <div class="kv-label" style="margin-bottom:4px;">Upstream Drivers (Incoming)</div>
          <p class="card-summary">${escapeHtml(incoming.join(" | ") || "No incoming temporal links in this filter")}</p>
        </div>
        <div>
          <div class="kv-label" style="margin-bottom:4px;">Downstream Effects (Outgoing)</div>
          <p class="card-summary">${escapeHtml(outgoing.join(" | ") || "No outgoing temporal links in this filter")}</p>
        </div>
        ${createEvidencePanel("Why This Variable Matters & Limitations", [
          `Category: ${d.category}. Monitored within ${causalData.regime_description}.`,
          ...(causalData.limitations || []),
        ])}
      `;
      bindEvidenceToggles(inspector);
    });

    cy.on("tap", "edge", (evt) => {
      const edge = evt.target;
      const d = edge.data();
      cy.elements().removeClass("highlighted dimmed");
      cy.elements().addClass("dimmed");
      edge.removeClass("dimmed").addClass("highlighted");
      edge.connectedNodes().removeClass("dimmed").addClass("highlighted");

      const inspector = document.getElementById("causal-inspector");
      inspector.innerHTML = `
        <div class="card-header">
          <div>
            <h2 class="card-title">Selected Relationship</h2>
            <div style="font-size:17px;font-weight:700;margin-top:4px;">${escapeHtml(d.source)} &rarr; ${escapeHtml(d.target)}</div>
          </div>
          <span class="badge badge-evidence">${escapeHtml(d.confidenceTier)} Confidence</span>
        </div>
        <p class="card-summary" style="color:var(--text-primary);">${escapeHtml(d.explanation)}</p>
        <div class="kv-grid">
          <div class="kv-item">
            <div class="kv-label">Time Delay</div>
            <div class="kv-value mono">${escapeHtml(d.lagLabel)}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Partial Correlation</div>
            <div class="kv-value mono">${escapeHtml(d.effectStrength)}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">FDR q-value</div>
            <div class="kv-value mono">${escapeHtml(d.qValue)}</div>
          </div>
          <div class="kv-item">
            <div class="kv-label">Granger p-value</div>
            <div class="kv-value mono">${d.grangerP !== null && d.grangerP !== undefined ? escapeHtml(d.grangerP) : "N/A"}</div>
          </div>
        </div>
        <div>
          <span class="badge status-attention">Observational Candidate (Requires Experimental Validation)</span>
        </div>
        ${createEvidencePanel("Important Limitations", causalData.limitations || [])}
      `;
      bindEvidenceToggles(inspector);
    });
  }

  renderGraph("breadthfirst");

  document.getElementById("causal-regime-select")?.addEventListener("change", (e) => {
    state.causalRegime = e.target.value;
    renderCausalView(container, state);
  });
  document.getElementById("causal-fault-select")?.addEventListener("change", (e) => {
    state.causalFaultId = Number(e.target.value);
    renderCausalView(container, state);
  });
  document.getElementById("causal-layout-select")?.addEventListener("change", (e) => {
    renderGraph(e.target.value);
  });
  document.getElementById("causal-fit-btn")?.addEventListener("click", () => {
    if (cy) cy.fit(undefined, 28);
  });
  document.getElementById("causal-clear-btn")?.addEventListener("click", () => {
    if (cy) cy.elements().removeClass("highlighted dimmed");
    container.querySelectorAll(".pathway-btn").forEach((b) => b.classList.remove("active"));
  });

  container.querySelectorAll("[data-tier]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTier = btn.getAttribute("data-tier");
      container.querySelectorAll("[data-tier]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const layoutName = document.getElementById("causal-layout-select")?.value || "breadthfirst";
      renderGraph(layoutName);
    });
  });

  document.getElementById("causal-search-input")?.addEventListener("input", (e) => {
    if (!cy) return;
    const term = e.target.value.trim().toLowerCase();
    cy.elements().removeClass("highlighted dimmed");
    if (!term) return;
    const matched = cy.nodes().filter((n) => {
      return n.id().toLowerCase().includes(term) || (n.data("fullLabel") || "").toLowerCase().includes(term);
    });
    cy.elements().addClass("dimmed");
    matched.closedNeighborhood().removeClass("dimmed").addClass("highlighted");
  });

  container.querySelectorAll(".pathway-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!cy) return;
      const idx = Number(btn.getAttribute("data-pathway-idx"));
      const pathway = (causalData.suspected_pathways || [])[idx];
      if (!pathway) return;
      container.querySelectorAll(".pathway-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      cy.elements().removeClass("highlighted dimmed").addClass("dimmed");
      (pathway.nodes || []).forEach((nid) => {
        cy.getElementById(nid).removeClass("dimmed").addClass("highlighted");
      });
      (pathway.edge_ids || []).forEach((eid) => {
        cy.getElementById(eid).removeClass("dimmed").addClass("highlighted");
      });
    });
  });
}
