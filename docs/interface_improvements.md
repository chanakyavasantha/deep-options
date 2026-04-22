# Deliverable 3 Interface Improvements (Next.js + FastAPI)

## Summary

Deliverable 2 UI used static placeholders.  
Deliverable 3 UI is API-driven and supports live training/evaluation workflows.

## Before (Deliverable 2)

- Metric cards showed placeholders (`—`)
- Equity chart used mock synthetic data
- Trades tab showed static fake rows
- No training controls in Next.js dashboard

## After (Deliverable 3)

- Metric cards load from `GET /api/portfolio/metrics`
- Equity chart loads from `GET /api/portfolio/equity`
- Trades table loads from `GET /api/portfolio/trades`
- Config tab can start/stop training via:
  - `POST /api/training/start`
  - `POST /api/training/stop`
- Status pill reflects live training state from `GET /api/training/status`
- Added loading/error/empty states for usability and clarity

## Evidence Paths

- `results/equity_curve.png` (latest evaluated equity output)
- `results/training_curve.png` (latest training output)
- `results/comparison_d2_vs_d3.json` (D2 vs D3 numeric comparison)

## Screenshot Gallery

### Dashboard Overview

![Dashboard Overview](screenshots/d3_dashboard_overview.png)

### Dashboard Trades

![Dashboard Trades](screenshots/d3_dashboard_trades.png)

### Dashboard Config

![Dashboard Config](screenshots/d3_dashboard_config.png)

### Notebook Metrics and Action Distribution

![Notebook Metrics](screenshots/d3_notebook_metrics_action.png)

### Saved Curves

![Training Curve](screenshots/d3_training_curve.png)
![Equity Curve](screenshots/d3_equity_curve.png)
