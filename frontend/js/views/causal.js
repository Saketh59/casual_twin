/**
 * Interactive Causal Graph, Structural Equations (SCM) & Cross-Machine Alignment View
 * Light-canvas Cytoscape.js visualization with high-contrast engineering styling.
 */

import { ApiClient } from "../api.js?v=20261207r6";
import {
  bindEvidenceToggles,
  CHART_COLORS,
  createEvidencePanel,
  createPlotlyLayout,
  escapeHtml,
  originBadge,
  statusBadge,
} from "../components.js?v=20261207r6";

const ROLE_COLORS = {
  process_sensor: "#315CFF",
  physical_sensor: "#315CFF",
  control_valve: "#4F46E5",
  virtual_efficiency: "#0284C7",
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
      color: ROLE_COLORS[n.role] || "#315CFF",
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
      edgeColor: e.effect_strength >= 0 ? "#15803D" : "#D97706",
      width: Math.max(1.8, Math.min(5.5, Math.abs(e.effect_strength) * 7.0)),
    },
  }));

  return { elements: [...nodes, ...edges], edgesFiltered };
}

function renderUnsupportedCausal(container, causalData) {
  container.innerHTML = `
    <section class="onboarding-hero" style="flex-direction:column;align-items:flex-start;">
      <div class="toolbar-group">
        ${originBadge(causalData.data_origin_type)}
        <span class="badge status-critical">${escapeHtml(causalData.compatibility_status)}</span>
      </div>
      <h2 style="margin:6px 0 4px;">Temporal Causal Graph Unavailable</h2>
      <p>
        Temporal causal discovery is unsupported for <strong>${escapeHtml(causalData.dataset_id)}</strong>:
        ${escapeHtml((causalData.limitations || [])[0] || "Sequential timestamps or cycle ordering are absent.")}
      </p>
      <p class="card-summary" style="margin-top:4px;">
        CausalTwin refuses to fabricate causal arrows where temporal assumptions do not hold. Inspect statistical feature attributions under <strong>Prediction &amp; XAI</strong>.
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

  const scmData = causalData.structural_equations || {};
  const scmEqs = scmData.equations || [];
  const shockNodeSet = new Set();
  scmEqs.forEach((eq) => {
    (eq.terms || []).forEach((t) => shockNodeSet.add(t.parent));
  });
  const shockChannels = Array.from(shockNodeSet);
  if (!shockChannels.length) {
    scmEqs.forEach((eq) => shockChannels.push(eq.target));
  }
  const shockOptsHtml = shockChannels
    .map((ch) => `<option value="${escapeHtml(ch)}">${escapeHtml(ch)}</option>`)
    .join("");
  const eqTargetOptsHtml = scmEqs
    .map((eq, idx) => `<option value="${escapeHtml(eq.target)}" ${idx === 0 ? "selected" : ""}>${escapeHtml(eq.target)} (R²=${Number(eq.r2).toFixed(3)})</option>`)
    .join("");

  container.innerHTML = `
    <section class="card">
      <div class="toolbar-row">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
            <span class="badge badge-evidence">Observational Candidate Graph</span>
            ${originBadge(causalData.data_origin_type)}
          </div>
          <p class="card-summary" style="color:var(--text-primary);font-weight:500;">
            ${escapeHtml(causalData.regime_description)} &middot; <span style="color:var(--text-secondary);">${escapeHtml(causalData.method)}</span>
          </p>
        </div>
        <div class="toolbar-group">
          ${regimeControlsHtml}
        </div>
      </div>

      <div class="toolbar-row" style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);">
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
      <article class="card" style="padding:14px;">
        <div id="cy-graph" class="cy-container" aria-label="Interactive candidate causal graph"></div>
        <div class="toolbar-row" style="margin-top:10px;font-size:12px;color:var(--text-secondary);">
          <span>Green arrows: positive lagged effect &middot; Amber arrows: negative lagged effect &middot; Cobalt: sensors &middot; Indigo: valves</span>
          <span>Zoom, pan, or click any node/edge to inspect</span>
        </div>
      </article>

      <aside class="card inspector-card" id="causal-inspector">
        <div class="card-header">
          <h2 class="card-title">Variable &amp; Link Inspector</h2>
          <span class="badge badge-evidence">Observational Candidate</span>
        </div>
        <p class="card-summary">
          Click any variable node or directed arrow in the causal graph to inspect its lag delay, statistical confidence, current reading, and assumptions.
        </p>
        ${createEvidencePanel("Assumptions & Scientific Limitations", [
          ...(causalData.assumptions || []),
          ...(causalData.limitations || []),
        ])}
      </aside>
    </section>

    <section class="two-col-grid">
      <article class="card" id="scm-shock-explorer-card">
        <div class="card-header">
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
              <span class="badge badge-evidence">Level 2 Observational VAR Regression</span>
              <span class="badge status-attention">Non-Interventional Propagation</span>
            </div>
            <h2 class="card-title">Interactive Observational SCM Shock Propagation</h2>
            <p class="card-summary">
              Trace how a standardized impulse (&Delta;&sigma;) propagates over fitted lagged VAR weights—kept strictly separate from What-If bounds and causal do-interventions.
            </p>
          </div>
        </div>
        ${
          shockChannels.length
            ? `<div class="scm-controls-grid" style="margin-top:6px;">
                 <label class="control-group">
                   <span class="control-label">Impulse Origin Sensor</span>
                   <select id="scm-shock-channel" class="select-input">${shockOptsHtml}</select>
                 </label>
                 <div class="control-group">
                   <span class="control-label">Shock Magnitude (&sigma;)</span>
                   <div class="slider-control-row">
                     <input type="range" id="scm-shock-sigma-range" class="range-input" min="-3.0" max="3.0" step="0.25" value="1.5" />
                     <input type="number" id="scm-shock-sigma-num" class="whatif-num-input mono" min="-4.0" max="4.0" step="0.25" value="1.5" />
                   </div>
                 </div>
                 <label class="control-group">
                   <span class="control-label">Horizon Steps</span>
                   <input type="number" id="scm-shock-horizon" class="text-input mono" min="3" max="12" value="8" style="min-width:90px;" />
                 </label>
                 <button type="button" class="btn-primary" id="scm-shock-run-btn">Propagate Shock</button>
               </div>
               <div id="scm-shock-plot" class="plot-box" style="height:290px;min-height:260px;margin-top:10px;"></div>
               <div id="scm-shock-impact-list" style="margin-top:8px;"></div>`
            : `<p class="card-summary" style="margin-top:8px;">No fitted Level 2 structural equations available for shock propagation in this filter.</p>`
        }
      </article>

      <article class="card" id="scm-residual-fit-card">
        <div class="card-header">
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
              <span class="badge badge-evidence">Level 2 Observational VAR Regression</span>
            </div>
            <h2 class="card-title">SCM Residual-Fit &amp; R&sup2; Diagnostics</h2>
            <p class="card-summary">Explained variance (R&sup2;) vs. unexplained residual spread across discovered observational equations.</p>
          </div>
          ${scmEqs.length ? `<select id="scm-residual-target-select" class="select-input" aria-label="Select SCM target equation">${eqTargetOptsHtml}</select>` : ""}
        </div>
        ${
          scmEqs.length
            ? `<div id="scm-r2-bar-plot" class="plot-box" style="height:215px;min-height:200px;"></div>
               <div id="scm-residual-scatter-plot" class="plot-box" style="height:235px;min-height:220px;margin-top:8px;"></div>
               <div id="scm-residual-meta" class="info-note-banner" style="margin-top:8px;"></div>`
            : `<p class="card-summary" style="margin-top:8px;">No regression residuals available for this regime.</p>`
        }
      </article>
    </section>

    <section class="two-col-grid">
      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Observational Lagged Structural Equations (SCM)</h2>
            <p class="card-summary">${escapeHtml(scmData.scientific_note || "Linear lagged regression fitted observationally over discovered parents (Level 2 observational VAR regression).")}</p>
          </div>
          <span class="badge badge-evidence">${escapeHtml(scmEqs.length)} VAR Equations</span>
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
            <p class="card-summary">Cross-asset motif comparison across loaded temporal machines (${escapeHtml(transferData?.compared_machine_count || 0)} machines &middot; ${escapeHtml(transferData?.domain_motif_overlap_pct ?? 0)}% overlap)</p>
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
            : `<p class="card-summary">At least two temporal machines with cross-domain links are needed to identify shared motifs (${escapeHtml((transferData?.machine_specific_motifs || []).length)} asset-specific motifs detected).</p>`
        }
        <p class="card-summary" style="margin-top:10px;font-size:12px;">
          ${escapeHtml(((transferData?.limitations || [])[1]) || "Shared domain motifs indicate structural hypotheses rather than zero-shot parameter transfer.")}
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
            color: "#17232F",
            "font-family": "Inter, sans-serif",
            "font-size": "12px",
            "font-weight": 600,
            "text-valign": "bottom",
            "text-margin-y": 6,
            "text-background-color": "#FFFFFF",
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            width: 34,
            height: 34,
            "border-width": 2,
            "border-color": "#FFFFFF",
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
            "font-weight": 600,
            color: "#17232F",
            "text-background-color": "#FFFFFF",
            "text-background-opacity": 0.92,
            "text-background-padding": "2px",
            opacity: 0.9,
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
            "border-color": "#17232F",
            "z-index": 20,
          },
        },
      ],
      layout: {
        name: layoutName,
        directed: true,
        padding: 30,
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
      const healthHtml = live
        ? statusBadge(live.severity === "Normal" ? "Healthy" : live.severity)
        : `<span class="badge badge-evidence">${escapeHtml(d.category)}</span>`;
      const incoming = node.incomers("edge").map((e) => `${e.data("source")} (${e.data("lagLabel")}, r=${e.data("effectStrength")})`);
      const outgoing = node.outgoers("edge").map((e) => `${e.data("target")} (${e.data("lagLabel")}, r=${e.data("effectStrength")})`);

      const inspector = document.getElementById("causal-inspector");
      inspector.innerHTML = `
        <div class="card-header">
          <div>
            <h2 class="card-title">Selected Variable</h2>
            <div style="font-size:17px;font-weight:700;margin-top:4px;color:var(--text-primary);">${escapeHtml(d.fullLabel)} (${escapeHtml(d.id)})</div>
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
        ${abn ? `<p class="card-summary" style="color:var(--status-attention);font-weight:600;">Active deviation in selected sample: z = ${escapeHtml(abn.z_score)}</p>` : ""}
        <div>
          <div class="kv-label" style="margin-bottom:4px;">Upstream Drivers (Incoming)</div>
          <p class="card-summary">${escapeHtml(incoming.join(" | ") || "No incoming temporal links in this filter")}</p>
        </div>
        <div>
          <div class="kv-label" style="margin-bottom:4px;">Downstream Effects (Outgoing)</div>
          <p class="card-summary">${escapeHtml(outgoing.join(" | ") || "No outgoing temporal links in this filter")}</p>
        </div>
        ${createEvidencePanel("Variable Context & Limitations", [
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
            <div style="font-size:17px;font-weight:700;margin-top:4px;color:var(--text-primary);">${escapeHtml(d.source)} &rarr; ${escapeHtml(d.target)}</div>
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

  // Render Level 2 Observational VAR R^2 & Residual Fit Diagnostics
  function drawScmR2Chart() {
    const barEl = document.getElementById("scm-r2-bar-plot");
    if (!barEl || !window.Plotly || !scmEqs.length) return;
    const revEqs = [...scmEqs].slice(0, 8).reverse();
    window.Plotly.newPlot(
      barEl,
      [
        {
          y: revEqs.map((e) => e.target),
          x: revEqs.map((e) => Number(e.explained_variance_pct ?? Math.max(0, Number(e.r2)) * 100)),
          name: "Explained Fit (R² %)",
          type: "bar",
          orientation: "h",
          marker: { color: "#315CFF" },
        },
        {
          y: revEqs.map((e) => e.target),
          x: revEqs.map((e) => Number(e.residual_variance_pct ?? Math.max(0, 100 - Math.max(0, Number(e.r2)) * 100))),
          name: "Unexplained Residual (%)",
          type: "bar",
          orientation: "h",
          marker: { color: "#CBD5E1" },
        },
      ],
      createPlotlyLayout({
        barmode: "stack",
        margin: { t: 28, r: 16, b: 36, l: 74 },
        xaxis: { title: "Variance Share (%) — Level 2 Observational VAR", range: [0, 100] },
        yaxis: { type: "category", automargin: true },
        legend: { orientation: "h", y: 1.05, yanchor: "bottom", x: 0 },
      }),
      { responsive: true, displayModeBar: false }
    );
  }

  function drawScmResidualScatter(targetName) {
    const scatEl = document.getElementById("scm-residual-scatter-plot");
    const metaEl = document.getElementById("scm-residual-meta");
    if (!scatEl || !window.Plotly || !scmEqs.length) return;
    const eq = scmEqs.find((e) => e.target === targetName) || scmEqs[0];
    const pts = eq.residual_points || [];
    if (!pts.length) return;
    const vals = pts.flatMap((p) => [Number(p.actual), Number(p.predicted)]);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    window.Plotly.newPlot(
      scatEl,
      [
        {
          x: pts.map((p) => p.predicted),
          y: pts.map((p) => p.actual),
          customdata: pts.map((p) => p.residual),
          mode: "markers",
          type: "scatter",
          name: `${eq.target} samples`,
          marker: { color: "#315CFF", size: 7, opacity: 0.78 },
          hovertemplate: `<b>${escapeHtml(eq.target)}</b><br>Fitted: %{x:.3f}<br>Actual: %{y:.3f}<br>Residual: %{customdata:+.3f}<extra></extra>`,
        },
        {
          x: [minV, maxV],
          y: [minV, maxV],
          mode: "lines",
          type: "scatter",
          name: "Perfect Fit (y = ŷ)",
          line: { color: "#15803D", dash: "dash", width: 1.8 },
        },
      ],
      createPlotlyLayout({
        margin: { t: 24, r: 16, b: 42, l: 58 },
        xaxis: { title: `VAR Fitted ${eq.target}(t)` },
        yaxis: { title: `Actual ${eq.target}(t)` },
        legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0 },
      }),
      { responsive: true, displayModeBar: false }
    );
    if (metaEl) {
      metaEl.innerHTML = `<strong>Level 2 Observational VAR Fit (${escapeHtml(eq.target)}):</strong> R&sup2; = <span class="mono">${Number(eq.r2).toFixed(4)}</span> &middot; Residual Std = <span class="mono">${Number(eq.residual_std).toFixed(4)}</span> (n = ${eq.sample_count} lagged observations). Does not validate interventional efficacy.`;
    }
  }

  drawScmR2Chart();
  if (scmEqs.length) {
    drawScmResidualScatter(scmEqs[0].target);
  }
  document.getElementById("scm-residual-target-select")?.addEventListener("change", (e) => {
    drawScmResidualScatter(e.target.value);
  });

  // Interactive Level 2 Observational Shock Propagation
  const shockRange = document.getElementById("scm-shock-sigma-range");
  const shockNum = document.getElementById("scm-shock-sigma-num");
  shockRange?.addEventListener("input", (e) => {
    if (shockNum) shockNum.value = e.target.value;
  });
  shockNum?.addEventListener("input", (e) => {
    if (shockRange && e.target.value !== "" && Number.isFinite(Number(e.target.value))) {
      shockRange.value = String(Math.max(-3, Math.min(3, Number(e.target.value))));
    }
  });

  async function executeScmShock() {
    const chEl = document.getElementById("scm-shock-channel");
    const horEl = document.getElementById("scm-shock-horizon");
    const plotEl = document.getElementById("scm-shock-plot");
    const listEl = document.getElementById("scm-shock-impact-list");
    const runBtn = document.getElementById("scm-shock-run-btn");
    if (!chEl || !plotEl) return;

    const shockChannel = chEl.value;
    const shockSigma = Math.max(-4, Math.min(4, Number(shockNum?.value ?? 1.5) || 1.5));
    const horizonSteps = Math.max(3, Math.min(12, Number.parseInt(horEl?.value || "8", 10) || 8));

    if (runBtn) {
      runBtn.disabled = true;
      runBtn.textContent = "Propagating...";
    }
    try {
      const shockBody = {
        shock_channel: shockChannel,
        shock_sigma: shockSigma,
        horizon_steps: horizonSteps,
      };
      if (state.datasetId === "uci_hydraulic_447") shockBody.regime = query.regime;
      if (state.datasetId === "tep_benchmark") shockBody.fault_id = Number(query.fault_id ?? 4);

      const res = await ApiClient.runScmShock(state.datasetId, shockBody);
      if (window.Plotly) {
        const traces = Object.entries(res.series || {})
          .slice(0, 7)
          .map(([ch, vals], idx) => ({
            x: res.steps,
            y: vals,
            type: "scatter",
            mode: "lines+markers",
            name: ch === res.shock_channel ? `${ch} (Impulse)` : ch,
            line: {
              width: ch === res.shock_channel ? 2.8 : 2.1,
              dash: ch === res.shock_channel ? "dot" : "solid",
              color: CHART_COLORS[idx % CHART_COLORS.length],
            },
            marker: { size: 5 },
          }));
        window.Plotly.newPlot(
          plotEl,
          traces,
          createPlotlyLayout({
            margin: { t: 48, r: 20, b: 44, l: 58 },
            xaxis: { title: "Lag Horizon Step (t)", dtick: 1 },
            yaxis: { title: "Standardized Response (Δσ)", zeroline: true, zerolinecolor: "#94A3B8" },
            legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0 },
          }),
          { responsive: true, displayModeBar: false }
        );
      }
      if (listEl) {
        const impactRows = (res.node_impacts || [])
          .slice(0, 6)
          .map(
            (n) => `
              <div class="sensor-row">
                <span class="sensor-name"><strong>${escapeHtml(n.channel)}</strong> <span style="font-size:11px;color:var(--text-muted);">(${escapeHtml(n.role)})</span></span>
                <span class="sensor-val">${n.peak_delta_sigma >= 0 ? "+" : ""}${n.peak_delta_sigma}&sigma; at t=${n.peak_step}${n.r2 !== null ? ` (R²=${Number(n.r2).toFixed(2)})` : ""}</span>
              </div>
            `
          )
          .join("");
        listEl.innerHTML = `<div class="sensor-list">${impactRows}</div><p class="card-summary" style="margin-top:6px;">${escapeHtml(res.scientific_note)}</p>`;
      }
    } catch (err) {
      if (listEl) listEl.innerHTML = `<p class="card-summary" style="color:var(--status-critical);">${escapeHtml(err.message)}</p>`;
    } finally {
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = "Propagate Shock";
      }
    }
  }

  if (shockChannels.length) {
    document.getElementById("scm-shock-run-btn")?.addEventListener("click", executeScmShock);
    document.getElementById("scm-shock-channel")?.addEventListener("change", executeScmShock);
    executeScmShock();
  }
}
