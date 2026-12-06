# CausalTwin — Evidence-Grounded Industrial Failure Intelligence

CausalTwin combines leakage-free failure prediction, SHAP attribution, fault diagnosis, temporal causal discovery, noise-resilience stress benchmarking, a scientifically gated What-If sensitivity simulator, and an Ollama-grounded AI assistant over verified industrial benchmarks.

## Verified Datasets

Strict dataset provenance and compatibility rules are documented in [DATASET_VERIFICATION.md](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/docs/DATASET_VERIFICATION.md):

- **`uci_hydraulic_447`** (`real_physical_sensor_telemetry`): Condition Monitoring of Hydraulic Systems (2,205 cycles across 194 condition blocks, with 1 Hz within-cycle telemetry).
- **`tep_benchmark`** (`process_simulation_benchmark`): Tennessee Eastman Process fault simulation benchmark (52 process measurements/manipulated variables, official train/test fault trajectories).
- **`ai4i_2020`** (`synthetic_benchmark`): AI4I 2020 Predictive Maintenance synthetic benchmark (10,000 samples, chronological UDI split, temporal causal discovery disabled).

## Key Capabilities & Documentation

- **Monitoring & Fault Diagnosis** (`src/causaltwin/monitoring/`, `src/causaltwin/diagnosis/`): Multivariate baseline deviation indices and Cohen's $d$ / PCA fault signatures.
- **Leakage-Free Prediction & SHAP XAI** (`src/causaltwin/prediction/`, `src/causaltwin/explainability/`): Block-grouped / chronological / trajectory-separated splits with local & global SHAP drivers.
- **Temporal Causal Discovery** (`src/causaltwin/causal/`): Multi-episode PCMCI+ on 1 Hz de-seasonalized residuals + FDR + Granger cross-check (strictly tagged as observational Level 2 candidates where valid).
- **Noise Resilience & Robustness** (`src/causaltwin/benchmarking/`, `src/causaltwin/robustness/`): Paired Gaussian stress curves, sensor-group dropout fragility, fault scenarios, and audited promotion governance.
- **What-If Sensitivity Simulator (Frozen Specification):** See [WHATIF_SIMULATOR.md](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/docs/WHATIF_SIMULATOR.md) and [whatif_closure_report.json](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/reports/module8_11/whatif_closure_report.json) for experiment modes (`baseline_unchanged`, `independent_single_variable`, `coordinated_multi_variable`), dataset-calibrated dual RMS + `max |dz|` OOD thresholds, reliability gating, and promoted `pump_severe` model configuration.
- **Scientifically Gated Decisions** (`src/causaltwin/decisions/interventions.py`): Automated repair policies, costs, and safe windows remain withheld whenever controlled maintenance trial records are absent.
- **Ollama-Grounded Industrial AI Assistant** (`src/causaltwin/assistant/engine.py`): Connects to local Ollama models (e.g., `qwen2.5:7b`, `llama3.2:latest`) constrained strictly to verified telemetry/analysis packets, with an automatic sensor-aware fallback when offline.

## Running Locally

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_server.py
```

Open `http://127.0.0.1:8000` in a browser.

## Verification

Run all 40 automated tests across data integrity, monitoring, prediction, causal gating, decision boundaries, What-If sensitivity, robustness, API, AI assistant, and frontend serving:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
