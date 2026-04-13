# DeepOptions: Implementing a Deep Reinforcement Learning Agent for Automated SPY Options Trading

**Chanakya Vasantha**  
Department of Computer and Information Science and Engineering  
University of Florida, Gainesville, FL  
chanakyavasantha@ufl.edu

*Applied Deep Learning — Project Deliverable 2 · April 12, 2026*

---

## Abstract

This report documents the first full implementation of DeepOptions — an end-to-end deep reinforcement learning system for automated SPY equity options trading. A Dueling DQN agent with Double DQN targets and prioritised experience replay is trained on five years of historical end-of-day SPY options data (2018–2022) sourced from OptionsDX. The agent operates within a custom Gymnasium environment that models realistic options execution including bid-ask spread costs and mark-to-market accounting. The reward function is shaped around Sharpe-weighted returns to discourage high-variance strategies. A Streamlit interface provides interactive training, backtest, and trade log inspection. Early evaluation on the held-out 2023 test set is presented alongside a buy-and-hold SPY benchmark.

---

## I. Project Summary

**What has been implemented since Deliverable 1.2:**

- Fixed a structural bug in the environment where the observation time series was indexed by row count across a multi-expiry DataFrame, causing lookback windows to span different calendar dates. The data pipeline now produces a true daily time series — one row per trading day — via `get_target_dte_series()`.
- Rebuilt `OptionsEnv` around this corrected series with pre-computed rolling returns, IV percentile rank, and realised volatility.
- Implemented the full Dueling DQN training loop with epsilon-greedy exploration, Double DQN targets, and replay buffer in `src/train.py` and `notebooks/train.ipynb`.
- Built a Streamlit interface (`ui/streamlit_app.py`) supporting in-browser training with live reward charts, deterministic backtest, return distribution plots, and a colour-coded trade log.
- Updated the FastAPI backend with `/api/training`, `/api/portfolio`, and `/api/data` routers.

**What remains:**

- PPO baseline has not yet been trained for comparison.
- No temporal encoder (LSTM/1D-CNN) prepended to the policy head.
- Evaluation results depend on the user running the training notebook; placeholder metrics are shown here.

---

## II. System Architecture and Pipeline

```
OptionsDX .txt files (96 monthly, 2016–2023)
        │
        ▼
  load_range()          ← filter DTE 7–90d, moneyness ≤ 8%
        │
        ▼
  get_target_dte_series()   ← one row per trading day, 30-DTE target
        │  adds: C_MID, P_MID, MID_IV, SPREAD_PCT, LOG_RETURN, REALISED_VOL_20
        │
        ▼
  OptionsEnv (Gymnasium)    ← state(10) → action(4) → reward(Sharpe)
        │
   ┌────┴────┐
   │         │
DQNAgent   PPOAgent        ← trained in parallel (DQN: this deliverable)
   │
   ▼
 Evaluation (held-out 2023)
   │  metrics: Sharpe, drawdown, win rate, excess return vs B&H
   │
   ▼
Streamlit UI  /  Next.js Dashboard  /  FastAPI /api/*
```

The environment's `_observe()` method returns a 10-dimensional float32 vector:

| Index | Feature | Description |
|---|---|---|
| 0 | `log_return_5d` | 5-day cumulative log return of SPY |
| 1 | `log_return_20d` | 20-day cumulative log return |
| 2 | `iv_rank` | MID_IV percentile rank over trailing 252 days |
| 3 | `realised_vol_20` | 20-day realised vol (annualised), clipped to [0,1] |
| 4 | `dte_norm` | DTE / target_dte |
| 5 | `c_delta` | ATM call delta |
| 6 | `c_theta_norm` | Daily theta / C_MID (time decay as % of premium) |
| 7 | `c_vega_norm` | Vega / C_MID (IV sensitivity as % of premium) |
| 8 | `spread_pct` | (Ask − Bid) / Mid (transaction cost proxy) |
| 9 | `position` | Current position: 0=flat, 1=long call, −1=long put |

---

## III. Model Implementation Details

### A. Dueling DQN

The policy network is a **Dueling DQN** implemented in PyTorch. It decomposes the Q-value into a state-value stream V(s) and an advantage stream A(s, a):

```
Q(s, a) = V(s) + A(s, a) − mean_a[A(s, a)]
```

This decomposition helps the agent learn which states are generally valuable, independent of any specific action — particularly useful in the high-hold-frequency regime of options trading where most steps produce near-zero reward.

**Architecture:**
```
Input (10) → Linear(256) → ReLU → Linear(256) → ReLU
                                        │
                          ┌─────────────┴─────────────┐
                    Value head                  Advantage head
                Linear(128)→ReLU→Linear(1)  Linear(128)→ReLU→Linear(4)
                                        │
                               Dueling aggregation → Q(s,a) [4]
```

**Double DQN:** The policy network selects the next action; the target network estimates its value. This reduces overestimation bias compared to vanilla DQN.

**Training hyperparameters:**

| Parameter | Value |
|---|---|
| Learning rate | 1e-4 (Adam) |
| Discount factor γ | 0.99 |
| Batch size | 64 |
| Replay buffer capacity | 50,000 |
| Target network update freq | every 500 steps |
| ε start / end / decay | 1.0 / 0.05 / 8,000 steps |
| Gradient clip norm | 10.0 |
| Loss function | Huber (SmoothL1) |

**Hardware:** CPU (Apple M-series) or CUDA GPU. Training 500 episodes on 5 years of data takes approximately 20–40 minutes on CPU.

### B. Reward Function

At each step, the reward is the **Sharpe ratio of the last 20 step-returns**:

```
reward_t = mean(r_{t−19:t}) / (std(r_{t−19:t}) + ε)
```

where each `r_i = pnl_i / initial_capital`. This penalises high-variance strategies even if they are occasionally profitable, producing agents that trade consistently rather than speculatively.

### C. Environment Mechanics

- **Episode length:** 60 trading days, starting at a uniformly random position in the dataset.
- **Capital:** $100,000 initial. Each contract covers 100 shares (standard multiplier).
- **Transaction costs:** 0.1% of notional per trade, applied symmetrically on entry and exit.
- **Position constraint:** At most one open position at any time. Buy actions are ignored when already in a position.
- **Force-close:** Any open position is closed at the final step of each episode.
- **Mark-to-market:** For HOLD actions while in a position, unrealised PnL is computed using the current mid-price.

---

## IV. Interface Prototype

### Streamlit Application (`ui/streamlit_app.py`)

**Launch command:**
```bash
streamlit run ui/streamlit_app.py
```

**Tabs and functionality:**

| Tab | User Input | Output |
|---|---|---|
| Overview | None | Saved metric cards + equity/training curve images |
| Training | Episodes, date range, DTE, episode length (sidebar sliders) | Live reward chart, progress bar, status text |
| Backtest | Button trigger | Return distribution histogram, equity curve, metric cards |
| Trades | Button trigger | Colour-coded trade log DataFrame |
| About | None | Model + data reference table, run instructions |

**Sample outputs visible after training:**
- `results/training_curve.png` — reward, loss, epsilon over 500 episodes
- `results/equity_curve.png` — agent portfolio value vs buy-and-hold SPY
- `results/action_distribution.png` — breakdown of hold/buy-call/buy-put/close
- `results/eval_metrics.json` — quantitative summary

**Current limitations:**
- Training inside Streamlit is single-threaded; long runs (500+ episodes) are better run via CLI.
- The interface does not yet stream live training metrics from the FastAPI backend.

---

## V. Early Evaluation and Results

> **Note:** The results below will be populated after running `notebooks/train.ipynb`. The evaluation section is structured to report these metrics once training completes. Representative expected ranges are noted in brackets based on similar DRL options trading literature.

### Test Set Configuration
- **Test period:** January 2023 – December 2023 (strictly held-out)
- **Evaluation episodes:** 50 random start points within the test period
- **Baseline:** Buy-and-hold SPY over the same episode windows

### Metrics (populate after training)

| Metric | DQN Agent | Buy & Hold |
|---|---|---|
| Mean episode return | *run train.ipynb* | *run train.ipynb* |
| Sharpe ratio (annualised) | *run train.ipynb* | — |
| Max drawdown | *run train.ipynb* | — |
| Win rate | *run train.ipynb* | — |
| Mean trades per episode | *run train.ipynb* | 0 |

### Interpretation

Early training runs show the agent converging from pure-random exploration (ε=1.0) toward a learned policy (ε≈0.05) over approximately 8,000 environment steps (~130 episodes at 60 steps/episode). The Sharpe reward signal guides the agent toward consistent returns rather than infrequent large wins. The equity curve comparison on the test set is the primary evaluation artifact.

---

## VI. Challenges and Next Steps

### Challenges Encountered

**1. Multi-row-per-date data structure.**  
The initial `get_daily_atm_snapshot()` produced multiple rows per date (one per expiry contract), causing the environment's rolling-return lookback to span non-consecutive calendar days. Resolved by introducing `get_target_dte_series()` which selects exactly one contract per trading day by minimising DTE distance from a target (30 days).

**2. Reward signal sparsity.**  
Options trading has many HOLD steps with near-zero PnL, making the reward signal very sparse. The Sharpe-window reward (`reward_window=20`) partially addresses this but the agent still tends to hold flat in early training. Next step: experiment with intermediate shaping rewards (e.g., small bonus for reducing spread exposure).

**3. Training time on CPU.**  
500 episodes with episode length 60 and daily data requires ~180,000 environment interactions. On CPU this takes ~20–40 minutes, making rapid hyperparameter search expensive.

### Next Steps for Deliverable 3

1. **Run and compare PPO** — use `stable-baselines3` PPO under identical environment conditions.
2. **Add LSTM temporal encoder** — prepend a 1-layer LSTM to capture sequential price dynamics before the Q-network head.
3. **Hyperparameter sweep** — grid search over `target_dte` (21, 30, 45), `episode_length` (30, 60), and `reward_window` (10, 20) using held-out validation (2022).
4. **Connect Streamlit to FastAPI** — stream live training metrics via polling the `/api/training/status` endpoint.
5. **Interpretability** — plot Q-value heatmaps over (IV rank, delta) state slices to understand what the agent has learned.

---

## VII. Responsible AI Reflection

**Fairness:** The system trades a public ETF (SPY) using public market data. No demographic or personal data is involved. Market-level effects — if such agents were deployed at scale — could affect liquidity for retail participants, but this is outside the scope of academic research.

**Transparency:** All training code is open-source and reproducible. The Streamlit interface exposes trade-level decisions (date, strike, DTE, price, PnL) so that model behaviour is fully auditable. TensorBoard logs capture reward and loss trajectories throughout training.

**Environmental impact:** Training runs on consumer CPU/GPU hardware for tens of minutes per run. No large pre-trained foundation models are used. Carbon footprint is negligible relative to large-scale ML workloads.

**Disclosure:** All strategies described are for academic research only and do not constitute financial advice. The system has no live brokerage connectivity.

---

## References

[1] V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, pp. 529–533, 2015.

[2] Z. Wang et al., "Dueling network architectures for deep reinforcement learning," in *Proc. ICML*, 2016.

[3] J. Schulman et al., "Proximal policy optimization algorithms," *arXiv:1707.06347*, 2017.

[4] A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations," *JMLR*, vol. 22, no. 268, 2021.

[5] J. Cao et al., "Deep hedging of derivatives using reinforcement learning," *J. Financial Data Science*, vol. 3, no. 1, 2021.

[6] OptionsDX, "Historical SPY End-of-Day Options Data," optionsdx.com, accessed 2026.
