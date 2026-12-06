# CausalTwin What-If Sensitivity Simulator (Frozen Specification)

This document records the frozen, verified implementation and scientific guardrails of the CausalTwin **What-If Sensitivity Simulator** ([what_if.py](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/src/causaltwin/decisions/what_if.py), [whatif.js](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/frontend/js/views/whatif.js), [service.py](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/src/causaltwin/api/service.py)).

---

## 1. Core Guarantees & Data Flow

- **Exact sample initialization:** `GET /api/whatif/{dataset_id}/controls?task_name=...&record_pos=...` returns exact per-sample `current_value` directly from the processed dataset bundle (`bundle.df`), eliminating fallback to dataset medians.
- **Safe dataset bounds:** Empirical slider extrema floor `min_value` and ceil `max_value` at 4 decimal places (`math.floor(v_min * 1e4) / 1e4`, `math.ceil(v_max * 1e4) / 1e4`) with `1e-9` floating tolerance so genuine dataset extrema are never falsely rejected.
- **No phantom slider modifications:** Range inputs use `step="any"`, and the UI tracks `touchedFeatures` so untouched sliders stay at their exact original sample values and are omitted from `proposed_values`.
- **Coherent cycle envelope updates without cross-sensor auto-mutation:** Modifying a hydraulic cycle-average `*_mean` control coherently shifts its sibling `<BASE>_min` and `<BASE>_max` envelope columns by the same delta (clipped to observed dataset bounds) so a cycle mean never contradicts its own min/max. **Unrelated correlated cross-sensors (such as `CP_mean`, `TS4_mean`, `TS1_mean`, `PS5_mean`, `PS6_mean`) are never automatically altered based solely on correlation.**
- **Clean Reset:** Clicking **Reset to Actual Values** clears `touchedFeatures`, restores exact `baselineValues`, and resets the output panel to `Ready`.

---

## 2. The Three Experiment Modes & How to Interpret Them

| `experiment_mode` | UI Badge | Meaning & Interpretation |
|---|---|---|
| `baseline_unchanged` | **Baseline Snapshot** | Zero controls modified (`proposed_values` empty). Reports the baseline sample failure risk and baseline training support distances. |
| `independent_single_variable` | **Independent Single-Variable Sensitivity** | Exactly one control adjusted while all other operating controls stay fixed at sample baseline. Probes marginal predictive sensitivity. When statistically within in-domain distance bounds while correlated variables remain fixed, displays `"In-domain model sensitivity; correlated operating variables were held constant."` alongside calm empirical co-variation notes. |
| `coordinated_multi_variable` | **Coordinated Multi-Variable Scenario** | Two or more controls adjusted together to explore multi-variable operating changes under calibrated empirical distance and co-variation checks. |

---

## 3. Dataset-Calibrated OOD Thresholds & Reliability Classifications

Every adjustment is checked using leave-one-out (`X_train`) standardized training distances matching scikit-learn `StandardScaler` (`ddof=0`, zero-variance columns scaled by `1.0`):

1. **Nearest-neighbor RMS distance (`nearest_training_distance`)** across all numeric model features.
2. **Maximum single-feature standardized gap (`max_feature_z_distance`, `max_feature_z_name`)** so extreme deviations on 1–2 channels are never diluted inside high-dimensional RMS averages (e.g., 68-feature hydraulic telemetry).

| Dataset / Task | Numeric Cols | RMS `(caution, unreliable)` | `max \|dz\|` `(caution, unreliable)` |
|---|---:|---|---|
| `uci_hydraulic_447/cooler_severe` | 68 | `(0.2500, 0.7400)` | `(1.1386, 2.7985)` |
| `uci_hydraulic_447/pump_severe` | 68 | `(0.2500, 0.5500)` | `(1.0897, 2.1058)` |
| `ai4i_2020/machine_failure` | 5 | `(0.2500, 0.5500)` | `(0.5000, 1.2500)` |
| `tep_benchmark/fault_active` | 52 | `(0.5295, 1.0590)` | `(2.1270, 3.1905)` |

### Reliability States (`prediction_reliability`)
- **`in_domain`**: Within caution bounds (`nn_rms <= empirical_rms_caution` and `max_feature_z <= empirical_max_z_caution`) with no unadjusted strong-correlation divergences.
- **`caution_partial_shift`**:
  - *In-domain isolated sensitivity (`extrapolation_warning = False`)*: Distance metrics are in-domain, while correlated variables (`|train r| >= 0.78`) stayed fixed. Rendered calmly via `.info-note-banner` (`"In-domain model sensitivity; correlated operating variables were held constant."`) and cyan `[Isolated Sensitivity]` styling.
  - *Near boundary (`extrapolation_warning = True`)*: Exceeds `caution` cutoffs while staying below `unreliable` cutoffs; styled in amber with a boundary notice.
- **`unreliable_out_of_distribution`**: Exceeds `empirical_rms_unreliable` or `empirical_max_z_unreliable`. Gated with a red `Unreliable · Out of Distribution` badge, prominent `Unreliable Prediction Gated` warning banner, and amber (`#f59e0b`) readout/bar labeled `Extrapolated (Unreliable)`. **Decreases in predicted probability under OOD extrapolation are never presented as trustworthy green improvements.**

---

## 4. Promoted Model Identity & Preprocessing Configuration

For **`uci_hydraulic_447/pump_severe`**, `CausalTwinService.get_simulator` loads the audited noise-resilient model (`PROMOTE_ENHANCED_CANDIDATE`) instead of the clean baseline (`hist_gradient_boosting`):

- **Promoted Artifact:** `models/module13/uci_hydraulic_447/pump_severe/robust_predictor.joblib`
- **Classifier / Model Name:** `RandomForestClassifier` (`best_model_name = "random_forest"`, `is_promoted_model = True`)
- **Noise Augmentation Config:** `clean_plus_multi_sigma`, Gaussian `sigmas = [0.1, 0.25, 0.5]`, `copies_per_sigma = 1`, `augmentation_strength = 1.0`, `include_clean_original = True`, `random_seed = 42`
- **Preprocessing & Features:** `ColumnTransformer([('num', StandardScaler(), ...)])` across the exact 68 numeric features matching baseline `feature_columns`.

All other baseline tasks (`uci_hydraulic_447/cooler_severe`, `uci_hydraulic_447/valve_severe`, `uci_hydraulic_447/accumulator_severe`, `ai4i_2020/machine_failure`, `tep_benchmark/fault_active`) retain their verified baseline `TrainedPredictor` pipelines.

---

## 5. Preserved Scientific Limitations

- **Non-causal sensitivity:** Outputs reflect statistical behavior of trained predictive models, never causal root-cause effects, maintenance ROI, or guarantees of physical machine safety.
- **Stepwise tree responses:** Tree ensembles (`RandomForest`, `HistGradientBoosting`) change in discrete step plateaus across split thresholds rather than smooth physical curves.
- **Decoupled subsystems:** Independent slider moves hold other subsystems constant; domain engineering judgment is required whenever coupled thermal/pressure dynamics apply.

---

## 6. Frozen Verification Record

Saved machine-readable closure snapshot: [whatif_closure_report.json](file:///c:/Users/saisa/OneDrive/Documents/casual_twin/reports/module8_11/whatif_closure_report.json)  
Complete regression verification: `python -m unittest discover -s tests -v` — **`Ran 40 tests in 573.744s`, `OK`** (`ALL_JS_OK`).
