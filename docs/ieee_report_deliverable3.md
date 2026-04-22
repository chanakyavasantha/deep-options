# DeepOptions — Deliverable 3 Report (Draft Content)

*Applied Deep Learning — Project Deliverable 3 · April 22, 2026*

## A. Project Summary

DeepOptions is an RL-based SPY options trading research system with a custom Gymnasium environment, Dueling DQN/PPO agents, and a web interface for training and evaluation.  
Since Deliverable 2, the project was refined in three areas:
- pipeline stability/reproducibility
- interface usability and live backend integration
- extended evaluation artifacts with explicit D2-vs-D3 comparison.

## B. Updated Architecture and Pipeline

Updated data/training flow:
1. Load OptionsDX range via `load_range`
2. Build canonical daily series via `get_target_dte_series` (one row per trading day)
3. Train RL policy (DQN or PPO path)
4. Evaluate on held-out 2023 set with deterministic policy
5. Save run-labeled artifacts under `results/runs/<run_id>/`
6. Expose latest metrics/equity/trades through FastAPI for Next.js dashboard rendering.

Key maturity upgrades:
- reproducible seeds (`--seed`)
- explicit run IDs (`--run_name`)
- archived run artifacts and metadata (`run_summary.json`, `latest_run.json`)
- standardized metrics schema for all runs.

## C. Refinements Since Deliverable 2

### Pipeline / Modeling
- Fixed evaluation policy behavior for DQN to avoid exploration-time action selection during evaluation.
- Added action distribution and trade/equity artifact outputs to support stronger analysis.
- Added D2 baseline snapshot and generated `comparison_d2_vs_d3.json`.
- Added callback-friendly training flow to support backend progress updates.

### Interface / Backend
- Replaced placeholder dashboard content with real API-backed data.
- Added status polling, training controls, and robust loading/error/empty states.
- Normalized backend responses for metrics, equity, and trades.

## D. Interface Usability Improvements

Usability upgrades in Deliverable 3:
- clear training state visibility (`idle/running/done/error`)
- single dashboard for start -> monitor -> review workflow
- fewer context switches (metrics, equity, and trades in one place)
- explicit fallback messages when data is unavailable.

Reference: `docs/deliverable2_to_3_improvements.md`.

## E. Extended Evaluation and Results

Baseline (D2): `results/d2_baseline_metrics.json`  
Refined run (D3): `results/runs/d3_dqn_refined/eval_metrics.json`  
Comparison: `results/comparison_d2_vs_d3.json`

Observed changes (D2 -> D3 DQN):
- Sharpe ratio: -1.681 -> -0.199 (improved)
- Max drawdown: -0.0078 -> -0.0050 (improved)
- Win rate: 0.26 -> 0.40 (improved)
- Mean episode return: -0.0015 -> -0.0001 (improved)
- Excess return vs buy-and-hold: still negative (-0.0556), but slightly improved.

Interpretation:
- Refinements improved stability and risk characteristics.
- Strategy still does not beat buy-and-hold on 2023 holdout, indicating further reward/policy improvements are required.

## F. Responsible AI Reflection

- **Transparency:** every run now has traceable artifacts and run metadata.
- **Trust:** UI exposes metrics/trades directly from saved artifacts, reducing ambiguity.
- **Financial caution:** system remains research-only and not connected to live execution.
- **Bias/fairness/privacy:** no personal data is used; dataset is public market data.

## G. Limitations and Next Steps

- PPO training execution is environment-sensitive in constrained sandbox runtime; code path remains implemented for local/full-run use.
- Next step priorities:
  - improve reward shaping and position management
  - robust PPO execution and tuned comparison
  - expand benchmark set beyond buy-and-hold.
