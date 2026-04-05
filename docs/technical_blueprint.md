# DeepOptions: Technical Blueprint Report
**Applied Deep Learning — Project Deliverable 1.2**
**Author:** Chanakya Vasantha · University of Florida · Spring 2026

---

## a. Problem Context and Project Summary

Options markets are among the most complex environments in quantitative finance. Unlike equities, options involve multi-dimensional state spaces — underlying price, implied volatility (IV), time to expiration, strike, and Greeks — that evolve nonlinearly and are highly sensitive to macro events and volatility regime shifts. Classical strategies such as delta hedging or Black-Scholes-based pricing rely on assumptions (constant volatility, frictionless markets) that consistently break down in practice.

**DeepOptions** is an end-to-end Deep Reinforcement Learning (DRL) system that trains an autonomous agent to trade SPY equity options by interacting with a historically-grounded market simulation. The agent observes a rich state representation — including underlying price dynamics, implied volatility rank, days-to-expiration, full Greeks, and bid-ask spread — and outputs discrete trading decisions: *buy call*, *buy put*, *sell-to-close*, or *hold*. Two complementary RL algorithms, **Dueling DQN** and **PPO**, are trained and benchmarked under identical environment conditions. The reward function is shaped around risk-adjusted returns (Sharpe ratio-weighted PnL) rather than raw profit, discouraging high-variance strategies. The system is designed to be interpretable, modular, and extensible — serving as a research platform for studying learned options trading policies.

---

## b. Dataset

### Source
**OptionsDX** (optionsdx.com) — Historical SPY end-of-day (EOD) options data, downloaded as monthly `.txt` files and supplemented with underlying equity prices from **yfinance**.

### Coverage and Scale
| Property | Value |
|---|---|
| Underlying | SPY (S&P 500 ETF) |
| Date range | January 2016 – December 2023 |
| Granularity | End-of-day (EOD), one snapshot per trading day |
| Files | 96 monthly `.txt` files (~350MB uncompressed) |
| Rows (unfiltered) | ~8–10 million option contract rows |
| Rows (filtered, ATM 7–60 DTE) | ~500K–800K rows |

### Format and Access
Each row represents one option contract (a specific strike × expiry pair) for a given quote date. Key columns:

```
QUOTE_DATE, UNDERLYING_LAST, EXPIRE_DATE, DTE,
C_DELTA, C_GAMMA, C_VEGA, C_THETA, C_IV, C_BID, C_ASK, C_VOLUME,
STRIKE, P_BID, P_ASK, P_DELTA, P_GAMMA, P_VEGA, P_THETA, P_IV,
STRIKE_DISTANCE_PCT
```

Data is loaded via `src/data/loader.py` which:
1. Globs all `spy_eod_*.txt` files recursively under `data/`
2. Filters to 7–60 DTE and within 10% of ATM by strike distance
3. Collapses to one ATM snapshot per (date, expiry) pair
4. Computes mid-prices and mid-IV

### Preprocessing Challenges
- **Missing Greeks:** Deep ITM/OTM contracts often have missing or zero IV and Greeks. Mitigated by a Black-Scholes fallback in `src/utils/greeks.py` using a Newton-Raphson IV solver.
- **String-formatted size columns:** `C_SIZE` / `P_SIZE` are stored as `"11 x 23"` strings — parsed to extract the bid-side quantity.
- **Regime diversity:** Data spans bull markets (2016–2019, 2021), a crash (March 2020), and a high-inflation bear market (2022), providing the regime diversity the RL agent needs to generalize.
- **Train/test split:** 2016–2022 used for training and validation; 2023 held out as a strictly unseen test set.

### Ethical and Privacy Considerations
All data is historical market data for a public ETF (SPY) sourced from a licensed data provider. There are no personal data, user privacy, or fairness concerns related to the dataset itself. The project is purely academic and does not involve live trading or real capital.

---

## c. Planned Architecture

### Data Flow

```
┌─────────────────────────────────────────────────────────┐
│                        DATA LAYER                       │
│  OptionsDX .txt files  ──►  loader.py  ──►  ATM snap   │
│  yfinance OHLCV        ──►  ta library ──►  tech inds  │
└───────────────────────────────┬─────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────┐
│                    ENVIRONMENT LAYER                    │
│           OptionsEnv (gymnasium.Env)                    │
│  State:  [ret_5d, ret_20d, iv_rank, dte_norm,           │
│           c_delta, c_gamma, c_theta, c_vega,            │
│           bid_ask_spread, position]                     │
│  Actions: Hold | Buy Call | Buy Put | Sell-to-Close     │
│  Reward:  Sharpe-weighted PnL over rolling 20-step win  │
└───────────────────────────────┬─────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
     ┌──────────────────────┐   ┌──────────────────────┐
     │    Dueling DQN       │   │        PPO           │
     │  (PyTorch, custom)   │   │ (Stable-Baselines3)  │
     │  - MLP feature ext.  │   │  - MlpPolicy         │
     │  - Value + Advantage │   │  - Actor-Critic       │
     │  - Prioritised replay│   │  - GAE advantage      │
     │  - Double DQN target │   │  - Clipped objective  │
     └──────────┬───────────┘   └──────────┬───────────┘
                └───────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────┐
│                    EVALUATION LAYER                     │
│  Metrics: Cumulative PnL, Sharpe Ratio,                 │
│           Max Drawdown, Win Rate                        │
│  Baselines: Buy-and-hold SPY, BS delta-hedge            │
└───────────────────────────────┬─────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────┐
│                    INFERENCE + UI LAYER                 │
│  FastAPI backend  ──►  /api/training, /api/portfolio    │
│  Next.js dashboard ──►  Equity curve, metrics, trades  │
└─────────────────────────────────────────────────────────┘
```

### Models and Frameworks

| Component | Technology |
|---|---|
| DQN agent | PyTorch — custom Dueling DQN + Double DQN + prioritised replay |
| PPO agent | Stable-Baselines3 `PPO` with `MlpPolicy` |
| Temporal encoding (planned) | 1D-CNN or LSTM prepended to the policy head |
| Environment | Custom `gymnasium.Env` (`OptionsEnv`) |
| Data pipeline | Pandas, NumPy, `ta` (technical indicators) |
| Backend API | FastAPI + Uvicorn |
| Frontend | Next.js 15, TypeScript, Tailwind CSS, Recharts |
| Experiment tracking | TensorBoard |

---

## d. User Interface Plan

### Overview
The interface is a **Next.js web dashboard** connected to a **FastAPI backend**. It serves two audiences: the researcher monitoring training, and a reviewer who wants to understand agent behavior without reading code.

### User Inputs
| Input | Where |
|---|---|
| Select algorithm (DQN or PPO) | Config tab → dropdown |
| Set training date range | Config tab → date pickers |
| Set number of episodes | Config tab → numeric input |
| Trigger training start/stop | Config tab → buttons |

### Outputs and Feedback
| Output | Component |
|---|---|
| Equity curve vs buy-and-hold benchmark | Line chart (Recharts) |
| Sharpe ratio, max drawdown, win rate, cumulative PnL | Metric cards (auto-refresh) |
| Per-step reward during training | Live training status panel |
| Full trade history (action, strike, DTE, entry, exit, PnL) | Trade log table |
| Agent config summary | Info table |

### Wireframe

```
┌──────────────────────────────────────────────────────────────┐
│  DeepOptions                          ● Training: running    │
├──────────────────────────────────────────────────────────────┤
│  [Overview]  [Trades]  [Config]                              │
├──────────────────────────────────────────────────────────────┤
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐        │
│  │ PnL      │ │ Sharpe   │ │ Drawdown │ │ Win Rate │        │
│  │ +$4,230  │ │  1.42    │ │  -8.1%   │ │  61.3%   │        │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘        │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         Equity Curve — DQN vs Buy & Hold               │  │
│  │                                          /‾\           │  │
│  │                               /\/\/\___/   \___        │  │
│  │  __ _ _ _ _ _ _ _ _ _ _ _ _ /  benchmark (dashed)     │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────────┐  ┌──────────────────────────────┐  │
│  │  Agent Config        │  │  Data Summary                │  │
│  │  Algo: Dueling DQN   │  │  Source: OptionsDX           │  │
│  │  State dim: 10       │  │  Range: 2016–2023            │  │
│  │  Actions: 4          │  │  Train/Test: 2016–22 / 2023  │  │
│  └──────────────────────┘  └──────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Usability and Interpretability
The dashboard makes the agent's behavior interpretable to a non-RL audience: the equity curve shows whether it outperforms a passive benchmark, the trade log explains *what* decisions the agent made and *when*, and the metric cards translate raw reward signals into familiar financial metrics (Sharpe ratio, drawdown, win rate).

---

## e. Innovation and Anticipated Challenges

### What Makes This Unique
1. **Options-specific state space:** Unlike most RL trading papers that operate on raw prices, the agent's observation vector includes full Greeks (Δ, Γ, Θ, V) and IV rank — features that encode the option's nonlinear payoff profile directly.
2. **Risk-adjusted reward shaping:** The reward is Sharpe-weighted PnL over a rolling window, not raw profit. This trains agents that are capital-efficient rather than return-maximizing at any risk level.
3. **Head-to-head DQN vs PPO comparison:** Both algorithms are trained on the identical `OptionsEnv` under identical data splits, enabling a clean architectural comparison in this specific domain.

### Key Technical Risks and Mitigations

| Risk | Mitigation |
|---|---|
| **Training instability** — RL in financial environments is notoriously noisy due to sparse and delayed rewards | Reward normalisation, DQN target network freezing, clipped PPO objective, curriculum learning (start on low-volatility 2016–2019 before exposing to 2020 crash) |
| **Overfitting to historical regimes** — Agent memorises specific bull/bear patterns and fails out-of-sample | Randomised episode start points across all years; strictly held-out 2023 test window never seen during training or validation |
| **Data quality gaps** — Missing Greeks for deep ITM/OTM contracts, string-formatted size columns | Black-Scholes fallback in `greeks.py`; IV solver with Newton-Raphson convergence; ATM filter (within 10% of spot) reduces exposure to low-quality rows |

---

## f. Implementation Timeline

| Dates | Focus | Expected Outcome |
|---|---|---|
| **April 1–5** | Data pipeline, repo setup, environment build | `setup.ipynb` runs cleanly; `OptionsEnv` instantiates; initial commit pushed |
| **April 5–12** | DQN baseline training, FastAPI skeleton, UI prototype | DQN trains end-to-end on 2020–2022 data; dashboard shows live training status |
| **April 12–19** | PPO training, hyperparameter tuning, reward shaping experiments | Both agents trained; Sharpe and drawdown metrics computed on validation set |
| **April 19–26** | Evaluation, interpretability, UI integration + Demo | Full comparison table (DQN vs PPO vs baselines); dashboard populated with real metrics; demo-ready |
| **April 26–29** | Final report, cleanup, presentation prep | Completed project, reproducible repo, written report submitted |

---

## g. Responsible AI Reflection

### Fairness
This system trades a highly liquid public ETF (SPY) using only publicly available market data. There are no demographic variables, no user data, and no decisions that affect individuals differentially. Fairness concerns in the traditional ML sense do not apply. However, if deployed at scale, such agents could contribute to market microstructure effects — a concern noted but outside the scope of this academic project.

### Transparency
The dashboard is designed explicitly for interpretability: the trade log records every agent decision with its context (strike, DTE, entry/exit price, PnL), the equity curve provides a visual performance narrative, and all training code is open and reproducible. TensorBoard logs capture reward curves and loss trajectories throughout training.

### Environmental Impact
Training runs on CPU or a single consumer GPU (or Google Colab). Episodes are short (60 steps), and the total compute budget is modest — well under the threshold where carbon footprint becomes a meaningful concern. No large pre-trained foundation models are used; all networks are small MLPs trained from scratch.

### Financial Risk Disclaimer
All trading strategies described in this project are for academic research purposes only and do not constitute financial advice. The system does not connect to any live brokerage or real capital.
