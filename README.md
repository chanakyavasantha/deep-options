# DeepOptions (Deliverable 3)

DeepOptions is an end-to-end Deep Reinforcement Learning system for SPY options trading research.  
It includes:
- a reproducible training/evaluation pipeline (`src/`)
- a FastAPI backend (`backend/`)
- a Next.js dashboard (primary D3 interface in `ui/`)
- saved run artifacts and comparison outputs (`results/`)

All outputs are for academic use only and are not financial advice.

## Repository Structure

```text
quant-learning/
├── data/                    # OptionsDX source data and processed subsets
├── notebooks/               # setup + training + D3 refinement notebook
├── src/                     # loader, env, models, training pipeline
├── backend/                 # FastAPI endpoints for data/training/portfolio
├── ui/                      # Next.js dashboard + Streamlit app
├── results/                 # latest artifacts + run archives + comparisons
└── docs/                    # reports, diagrams, usability evidence
```

## Setup

### Option A: Conda (recommended)

```bash
conda env create -f environment.yml
conda activate deepoptions
```

### Option B: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Refined Pipeline

### DQN run (D3 refined)

```bash
python src/train.py \
  --algo dqn \
  --episodes 180 \
  --eval_episodes 60 \
  --seed 42 \
  --run_name d3_dqn_refined \
  --baseline_metrics results/d2_baseline_metrics.json
```

### PPO run (comparison path)

```bash
python src/train.py \
  --algo ppo \
  --timesteps 120000 \
  --eval_episodes 60 \
  --seed 42 \
  --run_name d3_ppo_refined \
  --baseline_metrics results/d2_baseline_metrics.json
```

### Outputs

Latest outputs:
- `results/eval_metrics.json`
- `results/equity_curve.png`
- `results/training_curve.png`
- `results/trade_log_latest.json`
- `results/comparison_d2_vs_d3.json`

Run-specific outputs:
- `results/runs/<run_id>/...`

## Launch the Refined Interface (Primary D3 UI)

### 1) Start FastAPI backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 2) Start Next.js dashboard

```bash
cd ui
npm install
npm run dev
```

Open `http://localhost:3000`.

## API Endpoints Used by UI

- `GET /api/training/status`
- `POST /api/training/start`
- `POST /api/training/stop`
- `GET /api/portfolio/metrics`
- `GET /api/portfolio/equity`
- `GET /api/portfolio/trades`
- `GET /api/portfolio/comparison`

## Updated Performance Snapshot

From `results/comparison_d2_vs_d3.json` (D2 baseline vs D3 DQN refined):

| Metric | D2 | D3 | Delta (D3-D2) |
|---|---:|---:|---:|
| Mean episode return | -0.0015 | -0.0001 | +0.0014 |
| Sharpe ratio | -1.681 | -0.199 | +1.482 |
| Max drawdown | -0.0078 | -0.0050 | +0.0028 |
| Win rate | 0.26 | 0.40 | +0.14 |
| Excess return vs B&H | -0.0570 | -0.0556 | +0.0014 |

## Known Issues and Warnings

- The sandbox environment may block local port binding and some production build steps; run backend/UI locally for full validation.
- PPO execution can be environment-sensitive (threading/runtime dependencies). DQN path is stable and fully validated in this repo.
- Current strategy still underperforms buy-and-hold on held-out 2023 data; refinements improved stability and risk metrics but not benchmark outperformance yet.

## Report + Evidence Files

- `docs/deliverable2_report.tex` (augmented with Deliverable 3 refinements/results)
- `docs/deliverable2_to_3_improvements.md`
- `notebooks/deliverable3_refinement.ipynb`

## Interface Gallery

### Next.js Dashboard — Overview

![Deliverable 3 Dashboard Overview](docs/screenshots/d3_dashboard_overview.png)

### Next.js Dashboard — Trades

![Deliverable 3 Dashboard Trades](docs/screenshots/d3_dashboard_trades.png)

### Next.js Dashboard — Config

![Deliverable 3 Dashboard Config](docs/screenshots/d3_dashboard_config.png)

### Notebook Evaluation Evidence

![Deliverable 3 Notebook Metrics and Action Distribution](docs/screenshots/d3_notebook_metrics_action.png)

### Training/Evaluation Curves

![Deliverable 3 Training Curve](docs/screenshots/d3_training_curve.png)
![Deliverable 3 Equity Curve](docs/screenshots/d3_equity_curve.png)

## Contact

Chanakya Vasantha  
University of Florida · Applied Deep Learning (Spring 2026)  
Email: chanakyavasantha@ufl.edu
