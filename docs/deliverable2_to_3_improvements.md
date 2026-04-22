# Deliverable 2 -> Deliverable 3 Improvements (Full Summary)

## Overview

This document summarizes the end-to-end improvements made from **Project Deliverable 2** to **Project Deliverable 3** for DeepOptions.

Deliverable 2 established a working RL pipeline and prototype interfaces.
Deliverable 3 focused on making the system more stable, reproducible, usable, and evidence-driven.

---

## 1) Training Pipeline and Model Evaluation Improvements

### What changed

- Unified train/eval flow around the same daily-series data representation (`get_target_dte_series`).
- Added reproducibility controls in `src/train.py`:
  - `--seed`
  - `--run_name`
  - `--eval_episodes`
  - `--baseline_metrics`
- Added run-archived artifacts under `results/runs/<run_id>/`.
- Standardized outputs for each run:
  - metrics JSON
  - equity series JSON
  - action summary JSON
  - latest trade log JSON
  - run summary JSON
- Added automatic D2 vs D3 comparison artifact generation.
- Corrected DQN evaluation behavior to use deterministic Q-policy inference during evaluation.

### Why this matters

- Results are now traceable and repeatable.
- Every evaluation run can be compared consistently.
- Reporting is stronger because outputs are machine-readable and archived by run ID.

---

## 2) Backend/API Improvements

### What changed

- Reworked `/api/training` router to support:
  - start/stop controls
  - live status/progress updates
  - run metadata exposure for UI
- Reworked `/api/portfolio` router to serve file-backed outputs from `results/`:
  - `/metrics`
  - `/equity`
  - `/trades`
  - `/comparison`
- Updated `/api/data/summary` to align with canonical daily-series logic.

### Why this matters

- The dashboard now reflects actual run artifacts, not stubs.
- API response shapes are more consistent for frontend consumption.

---

## 3) Interface (Next.js) Improvements

### What changed

- Replaced placeholder values in dashboard with live API-backed data.
- Added polling flow for live training status.
- Added config controls to start/stop training from UI.
- Added robust loading/error/empty states.
- Improved chart readability by plotting return percentage (and tooltip PnL details), reducing the “flat line” effect seen with raw portfolio-value scale.

### Why this matters

- Interface is now an actual operations view for training + evaluation.
- Usability and interpretability are substantially improved versus D2.

### Screenshot Gallery

![Dashboard Overview](screenshots/d3_dashboard_overview.png)
![Dashboard Trades](screenshots/d3_dashboard_trades.png)
![Dashboard Config](screenshots/d3_dashboard_config.png)

---

## 4) Results and Evidence Improvements

### New/updated evidence artifacts

- `results/comparison_d2_vs_d3.json`
- `results/run_summary.json`
- `results/equity_curve_data.json`
- `results/trade_log_latest.json`
- `results/action_summary.json`
- `results/runs/d3_dqn_refined/...`

### D2 vs D3 comparison (current refined DQN run)

- Mean episode return: **-0.0015 -> -0.0001**
- Sharpe ratio: **-1.681 -> -0.199**
- Max drawdown: **-0.0078 -> -0.0050**
- Win rate: **0.26 -> 0.40**
- Excess return vs B&H: **-0.0570 -> -0.0556**

### Interpretation

- Risk/stability metrics improved compared to D2.
- Raw benchmark outperformance vs buy-and-hold was not achieved yet on held-out 2023 data.

---

## 5) Notebook and Documentation Improvements

### Notebook

- Added `notebooks/deliverable3_refinement.ipynb` with:
  - baseline snapshot flow
  - D3 run command flow
  - optional PPO command path
  - D2 vs D3 comparison loading
  - plots for key metrics and action distribution

### Documentation

- Updated `README.md` with:
  - refined run/launch instructions
  - updated metrics summary
  - known issues/warnings
  - embedded evidence gallery
- Augmented IEEE report in `docs/deliverable2_report.tex` instead of creating a disconnected report stream.

---

## 6) Known Limitations (Post-D3)

- PPO execution can be runtime-sensitive in constrained sandbox environments.
- Strategy still trails buy-and-hold on the 2023 held-out window.
- Additional refinement is needed for benchmark-level performance (reward shaping, policy regularization, broader validation).

---

## 7) Deliverable 3 Readiness Mapping

This D2->D3 upgrade now demonstrates:

- stronger pipeline reproducibility and traceability,
- improved interface usability and clarity,
- concrete before/after evidence and artifacts,
- explicit reflection on current limitations.

