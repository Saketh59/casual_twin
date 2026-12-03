# CausalTwin — Module 1: Mandatory Dataset Verification & Compatibility Report

This document records the verified provenance, structure, limitations, and scientific feature compatibility of the datasets evaluated for CausalTwin. Every entry traces to an official repository and peer-reviewed documentation.

---

## 1. Datasets Evaluated

1. **AI4I 2020 Predictive Maintenance Dataset** *(Initial Dataset B)* — Tabular milling machine benchmark (UCI ID 601).
2. **Tennessee Eastman Process (TEP)** *(Initial Dataset A)* — Multivariate 3-minute chemical process time-series benchmark (Downs & Vogel 1993; Chiang/Russell/Braatz; Rieth et al. 2017 Harvard Dataverse `10.7910/DVN/6C3JR1`).
3. **Condition Monitoring of Hydraulic Systems** *(Additional Dataset C, UCI ID 447)* — Real physical hydraulic test-rig sensor telemetry (Helwig et al., ZeMA gGmbH). Selected because neither AI4I 2020 (synthetic tabular snapshot) nor TEP (chemical plant simulation) provides physical hardware sensor logs (pressures, temperatures, vibration, cooling efficiency, motor power) across degradation states.

---

## 2. Mandatory 15-Point Verification Summary

| # | Verification Dimension | AI4I 2020 (UCI ID 601) | Tennessee Eastman Process (TEP) | Hydraulic Systems (UCI ID 447) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Original source** | Stephan Matzka (IEEE AI4I 2020) | Downs & Vogel (1993); Chiang et al. (2001); Rieth et al. (2017) | Helwig, Pignanelli & Schütze (2015), ZeMA gGmbH |
| 2 | **Official download** | `https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset` | `https://doi.org/10.7910/DVN/6C3JR1` (Harvard Dataverse) | `https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems` |
| 3 | **Documentation** | UCI ID 601 page + Matzka (2020) paper | Downs & Vogel (1993) + Dataverse metadata | UCI ID 447 page + Helwig et al. (2015) paper |
| 4 | **Variables & meanings** | 14 cols: `UID`, `Product ID`, `Type` (L/M/H), Air/Process temp [K], Speed [rpm], Torque [Nm], Tool wear [min], `Machine failure`, 5 modes | 52 process vars (`XMEAS 1..41` measured, `XMV 1..11` manipulated) + metadata (`faultNumber`, `simulationRun`, `sample`) | 17 sensor/virtual files (`PS1..6` bar, `EPS1` W, `FS1..2` l/min, `TS1..4` °C, `VS1` mm/s, `CE` %, `CP` kW, `SE` %) + 5 targets in `profile.txt` |
| 5 | **Sampling frequency** | None (discrete UID snapshot index) | Uniform **3 minutes** (20 samples/hour) | Multi-rate: **100 Hz** (PS1–6, EPS1), **10 Hz** (FS1–2), **1 Hz** (TS1–4, VS1, CE, CP, SE) |
| 6 | **Timestamp availability** | No wall-clock timestamps (integer UID 1..10,000) | Relative sample index (`1..500` train, `1..960` test) at 3-min steps; no wall-clock dates | Relative 60 s cycle time axis + cycle index `1..2,205`; no wall-clock dates |
| 7 | **Observations** | 10,000 rows × 14 columns | Classic: 500 train / 960 test per fault. Rieth: 250k normal + 5M faulty train rows (500 runs × 500 steps) | 2,205 cycles (60 s each; 6,000 / 600 / 60 samples per cycle by rate) |
| 8 | **Failure labels** | Binary `Machine failure` (~339 failures, 3.39%) | Process fault disturbance labels (`faultNumber`), not RUL/breakdown logs | Multi-level near-failure grades across 4 subsystems in `profile.txt` |
| 9 | **Fault labels** | 5 modes: `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Fault `0` (normal) and Faults `1..20` (Rieth) / `1..21` (classic) | Cooler (`3/20/100`), Valve (`100/90/80/73`), Pump leakage (`0/1/2`), Accumulator (`130/115/100/90`), `stable_flag` |
| 10 | **Missing values** | 0 | 0 | 0 |
| 11 | **Data quality** | Complete, severe class imbalance (~3.4% failure) | Complete, closed-loop controller feedback, requires run-level split | Complete real test-rig telemetry (~73.1 MB zip), repeating 60 s cycle profile |
| 12 | **Structure** | Single flat CSV (`ai4i2020.csv`) | Multi-run multivariate time-series panels (`.RData` / `.dat`) | 17 tab-delimited sensor matrices + `profile.txt` |
| 13 | **License** | CC BY 4.0 | CC0 Public Domain Dedication (Rieth et al. Dataverse) | CC BY 4.0 |
| 14 | **Known limitations** | Synthetic milling equation benchmark; no timestamps; mixed L/M/H rows; no intervention logs | Chemical plant simulation benchmark; feedback loops confound naive lags; no repair/cost logs | Fixed 60 s test-rig cycle profile; periodicity confounds naive 1 Hz causality; no repair/cost logs |
| 15 | **Suitability** | Failure prediction, failure-mode diagnosis, XAI, benchmarking | Process monitoring, fault detection/diagnosis, temporal causal discovery | Real-sensor monitoring, multi-component diagnosis, cycle-level causal exploration |

---

## 3. Dataset-to-Feature Compatibility Matrix

| CausalTwin Feature | AI4I 2020 (UCI 601) | Tennessee Eastman Process (TEP) | Hydraulic Systems (UCI 447) |
| :--- | :--- | :--- | :--- |
| **Failure prediction** | **Supported** | **Partially supported** *(disturbance faults, not hardware RUL)* | **Supported** |
| **Fault detection** | **Supported** | **Supported** | **Supported** |
| **Fault diagnosis** | **Supported** | **Supported** | **Supported** |
| **Temporal causal discovery** | **Not supported** *(no timestamps)* | **Supported** *(3-min multivariate runs)* | **Partially supported** *(requires cycle-level / de-seasonalized control)* |
| **Candidate causal graph construction** | **Partially supported** *(static snapshot only)* | **Supported** | **Partially supported** *(Level 1–2 observational)* |
| **Intervention effectiveness assessment** | **Requires additional experimental evidence** | **Requires additional experimental evidence** | **Requires additional experimental evidence** |
| **Intervention optimization** | **Not supported** | **Not supported** | **Not supported** |
| **Intervention timing** | **Not supported** | **Partially supported** *(detection delay only, not safe repair window)* | **Not supported** |
| **Side-effect analysis** | **Not supported** | **Partially supported** *(observational coupling only)* | **Partially supported** *(observational power/cooling trade-off only)* |
| **Stress testing** | **Supported** | **Supported** | **Supported** |
| **Benchmarking** | **Supported** | **Supported** | **Supported** |

> **Scientific Integrity Note:** Because none of these three public datasets contain controlled maintenance intervention logs, downtime records, or operational cost matrices, CausalTwin will **explicitly surface unavailable/experimental-evidence states** for Intervention Effectiveness, Optimization, and Safe Intervention Timing rather than fabricating recommendations.
