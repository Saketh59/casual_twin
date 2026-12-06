# CausalTwin Module 13 — Final Verification, Scientific Audit, and Acceptance Report

**Audit Status:** `PASS_WITH_WARNINGS` — **Module 13 is ready to close** (no implementation bugs found; two scientific/operational warnings documented transparently below).

---

## 1. Executive Summary of Audit Checks (Checks 1–12)

| Check | Audit Area | Status | Key Verified Finding |
| :--- | :--- | :--- | :--- |
| **Check 1** | Data Leakage & Split Integrity | **PASS** | `0` overlapping indices/blocks across all 6 tasks; strict group-block (`UCI 447`), chronological `UDI` (`AI4I`), and `train/test` (`TEP`) splits. |
| **Check 2** | Fair Paired Comparison | **PASS** | Baseline & enhanced models evaluated on identical `X_test`, `y_test`, feature order, and paired Gaussian noise tensors (`seed=42`). |
| **Check 3** | Noise Augmentation Correctness | **PASS** | Training-only `std`, original data untouched, exact `1x/3x/4x/5x` multipliers preserving exact class balance (`0.037867` on AI4I). |
| **Check 4** | Model Selection Guardrail | **PASS** | Guardrail & composite formula verified exact; `valve_severe` & `ai4i` test drops traced to legitimate validation-vs-test generalization differences. |
| **Check 5** | Metric & Module 12 Audit | **PASS** | 100% recalculation match across all 6 tasks × 5 severities; Module 12 reports preserved untouched (`mean` over `0.1, 0.25, 0.5`). |
| **Check 6** | Threshold & False Alarm Audit | **WARNING** | `cooler_severe` `F1=0.6709` explained (`104` TPs in `[0.20, 0.50)` recovered at `val` threshold `0.20 → F1=0.9976`); TEP `77.41%` FAR flags non-deployability. |
| **Check 7** | Multi-Seed Reproducibility | **PASS** | 5 paired seeds (`42, 101, 202, 303, 404`) across all 6 tasks confirm consistent gains on `pump_severe` (`+0.159` / `+0.171`) and `tep` (`+0.040` / `+0.078`). |
| **Check 8** | Sensor Fault Scenarios | **PASS** | 5 independent scenarios verified; `LogisticRegression` NaN incompatibility honestly reported as `partially_supported`. |
| **Check 9** | Temporal Filtering Verification | **PASS** | Causal EMA strictly future-blind and resets at trajectory boundaries; blocked as `not_supported` on AI4I & Hydraulic cycles. |
| **Check 10** | Saved Model Compatibility | **WARNING** | All 6 `.joblib` models load cleanly, match feature order, and reject missing columns; minor note: methodology metadata lives in JSON rather than `.joblib`. |
| **Check 11** | Final Model Promotion Decisions | **PASS** | `pump_severe` → `PROMOTE_ENHANCED_CANDIDATE`; `tep_benchmark` → `NEEDS_MORE_VALIDATION`; other 4 tasks → `KEEP_BASELINE`. |
| **Check 12** | Full Regression Testing | **PASS** | All 32 project tests passed without modifying Modules 3–12 or historical reports. |

---

## 2. Check 1 — Split Integrity & Anti-Leakage Table

| Dataset (`Origin`) | Task | Inner Train (`Pos`) | Validation (`Pos`) | Final Test (`Pos`) | Overlap / Leakage Check |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `uci_hydraulic_447` (`real_physical`) | `cooler_severe` | `1,085` (`348`) | `542` (`174`) | `578` (`210`) | `idx_overlap=0`, `block_overlap=0` |
| `uci_hydraulic_447` (`real_physical`) | `valve_severe` | `1,102` (`180`) | `551` (`90`) | `552` (`90`) | `idx_overlap=0`, `block_overlap=0` |
| `uci_hydraulic_447` (`real_physical`) | `pump_severe` | `1,103` (`246`) | `551` (`123`) | `551` (`123`) | `idx_overlap=0`, `block_overlap=0` |
| `uci_hydraulic_447` (`real_physical`) | `accumulator_severe` | `1,103` (`404`) | `551` (`202`) | `551` (`202`) | `idx_overlap=0`, `block_overlap=0` |
| `ai4i_2020` (`synthetic_benchmark`) | `machine_failure` | `5,625` (`250`) | `1,875` (`34`) | `2,500` (`55`) | `udi_train_max=7500 < 7501`, all modes/IDs excluded |
| `tep_benchmark` (`process_simulation`) | `fault_active` | `7,935` (`7,560`) | `2,645` (`2,520`) | `21,120` (`16,800`) | Strict `split='train'` vs `split='test'` (`0` overlap) |

---

## 3. Check 4 & Check 6 — Key Forensic Findings

- **Why `valve_severe` Dropped (`0.9845 → 0.7976`):** On inner validation, all noise-augmented candidates failed the clean guardrail (`val_clean` `0.695–0.788 < 0.9683`). Clean `logistic_regression` (`val_clean=0.9752`, `comp=0.6567`) edged out `hist_gradient_boosting` (`val_clean=0.9933`, `comp=0.6476`) by `0.0091` on noisy validation, then generalized much worse on the untouched test fold (`0.7976` vs `0.9845`).
- **Why `cooler_severe` Baseline Had `PR-AUC=1.0` and `F1=0.6709`:** `RandomForest` ranked all `210` positives cleanly above all `368` negatives (`0` FP), but `104` positives scored probabilities in `[0.20, 0.50)`. At the validation-tuned threshold `0.20`, TP jumps `106 → 209` (`F1 = 0.9976`, `FAR = 0.0000`).
- **Why TEP `FAR` Remained `77.41%` at $\sigma=0.50$:** The `d00..d21` training split is `95.27%` positive (`10,080` faulty vs `500` normal), whereas `d00_te..d21_te` has `4,320` normal/pre-fault rows and subtle faults (`IDV 3, 9, 15`). While noise augmentation cut clean FAR (`76.7% → 26.9%`) and $\sigma=0.50$ FAR (`100.0% → 77.4%`), `77.4%` false alarms remain operationally unusable without causal EMA + PCA/balanced multi-run training.

---

## 4. Check 7 — 5-Seed Paired Reproducibility Results (`Seeds: 42, 101, 202, 303, 404`)

| Task | $\sigma=0.0$ PR-AUC (Base → Enh) | $\sigma=0.25$ PR-AUC (Base → Enh) | $\sigma=0.50$ PR-AUC (Base → Enh) | $\sigma=1.00$ PR-AUC (Base → Enh) | $\sigma=0.50$ FAR (Base → Enh) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cooler_severe` | `1.0000 → 0.9999±0.0001` | `0.9989 → 0.9996±0.0004` | `0.9952 → 0.9895±0.0028` | `0.9516 → 0.9632±0.0054` | `0.0000 → 0.0000` |
| `valve_severe` | `0.9845 → 0.7976±0.0000` | `0.3812 → 0.3718±0.0817` | `0.2759 → 0.2787±0.0195` | `0.2033 → 0.2123±0.0236` | `0.1593 → 0.3974` |
| **`pump_severe`** | `0.9991 → 0.9866±0.0019` | **`0.7048 → 0.8639±0.0309`** | **`0.5072 → 0.6783±0.0340`** | **`0.3742 → 0.4331±0.0271`** | **`0.1000 → 0.0350`** |
| `accumulator_severe` | `0.9885 → 0.9840±0.0000` | `0.8483 → 0.7200±0.0214` | `0.6597 → 0.5526±0.0154` | `0.4999 → 0.4464±0.0158` | `0.2092 → 0.3129` |
| `ai4i / machine_failure` | `0.7360 → 0.7091±0.0160` | `0.5428 → 0.5770±0.0279` | `0.3240 → 0.3533±0.0479` | `0.1552 → 0.1641±0.0321` | `0.0138 → 0.0707` |
| **`tep / fault_active`** | `0.9614 → 0.9508±0.0017` | **`0.8991 → 0.9391±0.0008`** | **`0.8498 → 0.9273±0.0007`** | **`0.8112 → 0.8860±0.0006`** | **`1.0000 → 0.7548`** |

---

## 5. Check 11 — Final Promotion Decisions

| Task | Final Decision | Rationale |
| :--- | :--- | :--- |
| `uci_hydraulic_447 / cooler_severe` | **`KEEP_BASELINE`** | Clean RandomForest is already saturated (`1.0000` clean, `0.9952` at $\sigma=0.50$, `0.0000` FAR). |
| `uci_hydraulic_447 / valve_severe` | **`KEEP_BASELINE`** | Enhanced candidate failed clean preservation on test (`0.9845 → 0.7976`); retain clean HGB. |
| `uci_hydraulic_447 / pump_severe` | **`PROMOTE_ENHANCED_CANDIDATE`** | Consistent `+0.159` / `+0.171` PR-AUC gain and lower FAR (`0.100 → 0.035`) across 5 seeds with `-0.0125` clean difference. |
| `uci_hydraulic_447 / accumulator_severe` | **`KEEP_BASELINE`** | Standard clean LogisticRegression outperforms `robust_scaler` across all noise severities. |
| `ai4i_2020 / machine_failure` | **`KEEP_BASELINE`** | Enhanced model hurts clean PR-AUC (`-0.0269`) and inflates clean FAR `35x` (`0.0008 → 0.0285`). |
| `tep_benchmark / fault_active` | **`NEEDS_MORE_VALIDATION`** | Beats clean HGB across 5 seeds, but `28.6%` clean / `75.5%` noisy FAR makes standalone deployment unsafe without causal EMA + PCA/balanced multi-run training. |

---

## 6. Recommendation
**Module 13 is ready to close** with no unauthorized edits to historical modules or reports, and CausalTwin is ready to proceed to **Section 10 (Backend REST API & Grounded Industrial AI Assistant)** once confirmed.
