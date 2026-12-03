# CausalTwin — Module 1 & Module 2 Audited Dataset Verification Report

This document records the audited origin classification, provenance, structure, limitations, and scientific feature compatibility of the datasets in CausalTwin.

---

## 1. Strict Origin Classification

CausalTwin explicitly separates **real physical hardware measurements** from **synthetic/simulation benchmarks** so benchmark behavior is never misrepresented as real factory machine telemetry:

1. **Condition Monitoring of Hydraulic Systems (UCI ID 447)** — **`real_physical_sensor_telemetry`**  
   Genuine physical multi-rate sensor recordings from the ZeMA hydraulic test rig (Helwig et al., 2015).
2. **AI4I 2020 Predictive Maintenance Dataset (UCI ID 601)** — **`synthetic_benchmark`**  
   Stochastic equation-generated milling machine proxy (Matzka, 2020). Used strictly for algorithmic benchmarking and XAI consistency checks.
3. **Tennessee Eastman Process — TEP (UIUC Chiang/Russell/Braatz Archive)** — **`process_simulation_benchmark`**  
   Fortran/Simulink closed-loop chemical plant simulation (Downs & Vogel, 1993). Used strictly as a methodological benchmark for multivariate monitoring, fault detection/diagnosis, and closed-loop candidate causal discovery.

---

## 2. Mandatory 15-Point Verification Summary (Audited)

| # | Verification Dimension | AI4I 2020 (UCI ID 601) | Tennessee Eastman Process (TEP) | Hydraulic Systems (UCI ID 447) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Data origin type** | `synthetic_benchmark` | `process_simulation_benchmark` | `real_physical_sensor_telemetry` |
| 2 | **Original source** | Stephan Matzka (IEEE AI4I 2020) | Downs & Vogel (1993); Chiang, Russell & Braatz (UIUC 1998–2002) | Helwig, Pignanelli & Schütze (2015), ZeMA gGmbH |
| 3 | **Official download** | `https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset` | `https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master` | `https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems` |
| 4 | **Variables & meanings** | 14 cols: `UDI`, `Product ID`, `Type`, Air/Process temp [K], Speed [rpm], Torque [Nm], Tool wear [min], `Machine failure`, 5 modes | 52 simulation vars (`XMEAS_1..41`, `XMV_1..11`) + 5 metadata cols (`split`, `fault_id`, `sample_idx`, `elapsed_minutes`, `fault_active`) | 17 sensor channels (`PS1..6` bar, `EPS1` W, `FS1..2` l/min, `TS1..4` °C, `VS1` mm/s, `CE` %, `CP` kW, `SE` %) + 5 `profile.txt` targets → 74 processed summary cols |
| 5 | **Sampling frequency** | None (snapshot index `UDI`) | Uniform **3 minutes** (180 s) | Within cycle: **100 Hz / 10 Hz / 1 Hz** over 60 s. Across cycles: no guaranteed wall-clock interval |
| 6 | **Timestamp availability** | No timestamps (`UDI` 1..10,000) | Relative `sample_idx` (`elapsed_minutes = sample_idx * 3.0`); no wall-clock dates | Within-cycle `0..59 s` + `cycle_id` `1..2,205`; no wall-clock cycle timeline |
| 7 | **Observations** | 10,000 rows × 14 cols | 31,700 rows (10,580 train across 22 files; 21,120 test across 22 files) | 2,205 cycles (43,680 raw points/cycle; 74 summary cols) |
| 8 | **Failure labels** | `Machine failure` (339); note 9 untagged rows & 18 `RNF=1` rows with `Machine failure=0` | Process disturbance labels (`fault_id`, `fault_active`), not hardware RUL | 4 component degradation grades in `profile.txt` (factorial design: only 21/2,205 all-optimal) |
| 9 | **Fault labels** | `TWF` (46), `HDF` (115), `PWF` (95), `OSF` (98), `RNF` (19) | Fault `0` (normal) and Faults `1..21` (test faults start after sample 160) | `cooler_condition`, `valve_condition`, `pump_leakage`, `accumulator_bar`, `stable_flag` |
| 10 | **Missing values** | 0 | 0 | 0 |
| 11 | **Data quality** | Class imbalance (3.39% failure); synthetic label quirks documented | Raw `d00.dat` stored transposed `(52, 500)`; closed-loop feedback | Organized into 194 contiguous factorial blocks; requires block-grouped splits |
| 12 | **Structure** | Flat CSV (`ai4i2020.csv`) | 44 ASCII `.dat` trajectory matrices | 17 tab-delimited matrices + `profile.txt` |
| 13 | **License** | CC BY 4.0 | University of Illinois open license (`readme.txt`) | CC BY 4.0 |
| 14 | **Known limitations** | Synthetic equations; no timestamps; no intervention logs | Simulation benchmark; closed-loop feedback; 1 run/fault; no intervention logs | Repeating 60 s test-rig cycle; factorial block schedule (`cycle_id` is not natural degradation time); no intervention logs |
| 15 | **Suitability** | Algorithmic tabular benchmark & XAI only | Simulation FDD & closed-loop Level 2 causal benchmark | Real-sensor monitoring, per-component fault diagnosis, benchmarking |

---

## 3. Audited Dataset-to-Feature Compatibility Matrix

| CausalTwin Feature | AI4I 2020 (`synthetic_benchmark`) | TEP (`process_simulation_benchmark`) | Hydraulic Systems (`real_physical_sensor_telemetry`) |
| :--- | :--- | :--- | :--- |
| **Failure prediction** | **Supported** *(algorithmic benchmark)* | **Partially supported** *(simulated disturbances, not RUL)* | **Supported** *(per-component targets, block-grouped splits)* |
| **Fault detection** | **Supported** | **Supported** | **Supported** |
| **Fault diagnosis** | **Supported** *(with 9/18 mode caveat)* | **Supported** | **Supported** *(4 physical subsystems)* |
| **Temporal causal discovery** | **Not supported** | **Partially supported** *(closed-loop feedback & non-stationarity)* | **Partially supported** *(within-cycle 1 Hz residuals only; NOT cycle-to-cycle)* |
| **Candidate causal graph construction** | **Not supported** *(hardcoded equations)* | **Partially supported** *(closed-loop bidirectional feedback)* | **Partially supported** *(Level 1–2 observational physical couplings)* |
| **Intervention effectiveness assessment** | **Requires additional experimental evidence** | **Requires additional experimental evidence** | **Requires additional experimental evidence** |
| **Intervention optimization** | **Not supported** | **Not supported** | **Not supported** |
| **Intervention timing** | **Not supported** | **Not supported** *(sample 160 is fault onset, not safe repair timing)* | **Not supported** |
| **Side-effect analysis** | **Not supported** | **Not supported** | **Not supported** |
| **Stress testing** | **Supported** | **Supported** | **Supported** |
| **Benchmarking** | **Supported** | **Supported** | **Supported** |
