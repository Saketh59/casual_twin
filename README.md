# CausalTwin — Evidence-Grounded Industrial Failure Intelligence

CausalTwin is an industrial predictive maintenance and causal decision-support platform built to eliminate three common failures in industrial AI: mistaking statistical correlation for root cause, hiding cycle/time data leakage, and trusting ungrounded What-If extrapolations or hallucinated LLM outputs.

It combines **leakage-free failure prediction**, **SHAP explainability**, **PCMCI+ temporal causal discovery**, **observational VAR shock propagation**, **calibrated Out-of-Distribution (OOD) safety gates**, **noise/drift stress benchmarking**, and an **offline Ollama-backed AI Assistant + PDF Audit exporter** protected by an automated numeric and sensor grounding verifier.

---

## Key Capabilities

- **Operational Overview & Triage Queue**: Summarizes asset status, Anomaly Index, holdout model status, recent monitoring alerts, and a **Flagged & High-Risk Samples Quick-Jump Queue** ranking critical records alongside healthy baseline anchors.
- **Machine Monitoring & Signal Trust** (`src/causaltwin/monitoring/`): Tracks multivariate baseline deviations and scores per-sensor empirical trust (missingness, flatline/stuck behavior, and extreme outlier rates).
- **Leakage-Free Prediction & SHAP XAI** (`src/causaltwin/prediction/`, `src/causaltwin/explainability/`): Evaluates `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` using block-grouped, chronological, or trajectory-separated splits (with `IsolationForest` fallback for unlabeled CSV uploads), paired with Cohen's $d$ fault diagnosis (`src/causaltwin/diagnosis/`).
- **SHAP vs. PCMCI+ Alignment & Temporal Causal Graph** (`src/causaltwin/causal/`): Contrasts Level 1 statistical SHAP predictors against Level 2 multi-episode **Tigramite PCMCI+** (`ParCorr` + Benjamini–Hochberg FDR + Granger cross-check) temporal parents in an interactive Cytoscape graph, alongside an **Observational VAR Shock Propagation** explorer and $R^2$ residual-fit diagnostics.
- **Calibrated What-If Simulator** (`src/causaltwin/decisions/what_if.py`): Provides synchronized slider and numeric controls, scenario presets (`Nominal Healthy`, `Boundary Stress`, `Trigger OOD Safety Gate`), and Leave-One-Out calibrated RMS + `max |dz|` distance bounds to flag unreliable extrapolations (`Unreliable · Out of Distribution`).
- **Scientifically Gated Interventions** (`src/causaltwin/decisions/interventions.py`): Enforces dataset compatibility matrices—withholding maintenance prescriptions, repair costs, timing windows, and side-effect claims whenever controlled treatment records are absent.
- **Stress Testing, Drift & Fault Injection** (`src/causaltwin/benchmarking/`, `src/causaltwin/robustness/`): Runs paired Gaussian noise stress curves ($\sigma = 0.0..1.0$), sensor-dropout fragility tests, PSI / KS dynamic drift monitoring, interactive on-demand fault injection, and audited candidate promotion (`KEEP_BASELINE`, `PROMOTE_ENHANCED_CANDIDATE`).
- **Grounded Local AI Assistant & Executive PDF Audit** (`src/causaltwin/assistant/`, `src/causaltwin/api/audit_pdf.py`): Streams Markdown responses from local **Ollama** (`qwen2.5:7b`, `llama3.2:latest`, `qwen2.5:1.5b`) constrained to verified evidence packets, runs an automated **Numeric & Sensor Grounding Check** (`grounding.py`) with automatic model/deterministic fallback, and exports structured A4 PDF compliance reports (`X-Audit-Synthesis-Mode`, `X-Audit-Grounding-Status`).
- **Custom CSV Onboarding & Guided Tour**: Supports drag-and-drop CSV telemetry upload with automatic target/timestamp detection, a built-in sample pump CSV loader (`/api/datasets/sample-csv`), URL hash deep-linking (`#view=...&dataset=...&task=...&pos=...`), and a 5-step Guided Demo Tour.

---

## Verified Datasets & Provenance Hygiene

CausalTwin strictly separates **real physical hardware measurements**, **process simulations**, **synthetic benchmarks**, and **user-uploaded CSVs** (detailed in [docs/DATASET_VERIFICATION.md](docs/DATASET_VERIFICATION.md)):

| Dataset ID | Origin Classification | Scale & Structure | Causal Discovery Support |
| :--- | :--- | :--- | :--- |
| `uci_hydraulic_447` | `real_physical_sensor_telemetry` | 2,205 cycles across 194 blocks; 17 sensor channels (68 summary features + 1 Hz within-cycle data) | **Partially supported** (1 Hz de-seasonalized within-cycle residuals; not cycle-to-cycle) |
| `tep_benchmark` | `process_simulation_benchmark` | 31,700 rows (10,580 train / 21,120 test across 44 files); 52 process variables (`XMEAS_1..41`, `XMV_1..11`) | **Partially supported** (closed-loop feedback regimes) |
| `ai4i_2020` | `synthetic_benchmark` | 10,000 rows (7,500 train / 2,500 chronological holdout) | **Not supported** (intentionally disabled—no time ordering) |
| Custom CSV Upload | `user_uploaded_csv` *(configurable)* | Arbitrary numeric CSV (min 10 rows); bundled sample in [data/samples/sample_pump_telemetry.csv](data/samples/sample_pump_telemetry.csv) | Adaptive (enabled when time/sequence ordering holds and stationary residuals exist) |

---

## Tech Stack

- **Backend & REST/NDJSON API:** Python `>=3.11`, FastAPI, Uvicorn, Pydantic
- **ML, XAI & Numerics:** `scikit-learn`, `shap`, `joblib`, `pandas`, `numpy`
- **Causal Discovery & Statistics:** `tigramite` (`PCMCI+`, `ParCorr`), `statsmodels` (`fdrcorrection`, `adfuller`, `grangercausalitytests`), `scipy`
- **Local GenAI & Reporting:** Local Ollama HTTP API (`/api/chat`) + pure-Python `zlib` PDF writer (`src/causaltwin/api/audit_pdf.py`)
- **Frontend UI:** Vanilla ES6 Modules, Light Enterprise HTML5/CSS3, Plotly.js (`2.35.2`), Cytoscape.js (`3.30.2`)

---

## Repository Structure

```text
.
├── docs/
│   ├── DATASET_VERIFICATION.md     # 15-point dataset audit & compatibility matrix
│   └── WHATIF_SIMULATOR.md         # Frozen What-If & calibrated OOD specification
├── data/
│   ├── dataset_registry.json       # Verified dataset provenance registry
│   ├── raw/ & processed/           # UCI Hydraulic 447, TEP, AI4I 2020 assets
│   └── samples/sample_pump_telemetry.csv
├── frontend/
│   ├── index.html                  # App shell, navigation sidebar, CSV modal, tour UI
│   ├── css/styles.css              # Light enterprise theme design system
│   └── js/                         # api.js, app.js, components.js, views/*.js (8 views)
├── models/                         # Saved Module 4, 5, & 13 predictors (.joblib)
├── reports/                        # Audited Module 3–13 JSON & Markdown reports
├── scripts/
│   ├── run_server.py               # Launch FastAPI + static frontend server
│   └── run_module*.py              # Offline reproducible benchmark & causal scripts
├── src/causaltwin/
│   ├── api/                        # FastAPI endpoints, service orchestration, PDF synthesis
│   ├── assistant/                  # Ollama client, streaming engine & grounding verifier
│   ├── benchmarking/               # Module 12 paired stress & dropout benchmarks
│   ├── causal/                     # PCMCI+ discovery & Level 2 observational VAR SCM
│   ├── datasets/                   # Data loaders, quality audits & custom CSV engine
│   ├── decisions/                  # What-If sensitivity & scientific intervention gates
│   ├── diagnosis/                  # Cohen's d / PCA fault signatures
│   ├── explainability/             # Global & local SHAP attribution
│   ├── monitoring/                 # Baselines, Anomaly Index, PSI/KS drift & trust
│   ├── prediction/                 # Leakage-free training & evaluation splits
│   └── robustness/                 # Noise augmentation, promotion guardrails & fault lab
└── tests/                          # Automated regression & integration test suites
```

---

## Running Locally

### 1. Create / Activate Python Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### 2. *(Optional)* Start Local Ollama for AI Chat & LLM-Structured PDF Audits
Install [Ollama](https://ollama.com/) and pull a local model (`qwen2.5:1.5b` fits comfortably inside 4 GB VRAM for low-latency streaming; `llama3.2:latest` and `qwen2.5:7b` are also supported):
```powershell
ollama pull qwen2.5:1.5b
```
If Ollama is offline or unavailable, CausalTwin automatically uses its verified deterministic fallback engine without crashing or inventing telemetry.

### 3. Launch the Server
```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_server.py
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## Core API Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health`, `/api/datasets` | `GET` | Service status, promotion decisions & dataset registry |
| `/api/datasets/sample-csv`, `/api/datasets/upload` | `GET`, `POST` | Download built-in pump CSV or ingest custom CSV telemetry |
| `/api/overview/{dataset_id}` | `GET` | Operational summary, health, prediction & causal snapshot |
| `/api/monitoring/{dataset_id}/queue` | `GET` | Flagged & high-risk priority triage queue |
| `/api/prediction/{dataset_id}`, `/api/analysis/{dataset_id}/shap-vs-causal` | `GET` | Holdout validation, SHAP drivers & SHAP vs. PCMCI+ alignment |
| `/api/causal/{dataset_id}`, `/api/causal/{dataset_id}/scm-shock` | `GET`, `POST` | Candidate temporal causal graph, VAR equations & shock propagation |
| `/api/whatif/{dataset_id}/controls`, `/api/whatif/{dataset_id}/simulate` | `GET`, `POST` | Calibrated presets, sliders & Out-of-Distribution reliability gating |
| `/api/decisions/{dataset_id}` | `GET` | Scientific intervention, timing & side-effect gates |
| `/api/benchmarking/{dataset_id}`, `/api/drift/{dataset_id}`, `/api/fault-injection/{dataset_id}/run` | `GET`, `POST` | Noise robustness curves, PSI/KS drift & live fault injection |
| `/api/assistant/ask`, `/api/assistant/ask/stream` | `POST` | Grounded Q&A & NDJSON streaming with numeric/sensor checks |
| `/api/audit/{dataset_id}/export?format=pdf\|json\|md` | `GET` | Export grounded PDF/JSON/Markdown compliance audit report |

---

## Documentation & Verification

- **Dataset Verification & Compatibility Matrix:** [docs/DATASET_VERIFICATION.md](docs/DATASET_VERIFICATION.md)
- **What-If & OOD Specification:** [docs/WHATIF_SIMULATOR.md](docs/WHATIF_SIMULATOR.md)
- **Module 13 Promotion Audit:** [reports/module13/module13_final_verification_audit.md](reports/module13/module13_final_verification_audit.md)

Run the full automated regression suite and JavaScript syntax check:
```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Get-ChildItem -Path "frontend\js" -Recurse -Filter "*.js" | ForEach-Object { node --check $_.FullName }
```
