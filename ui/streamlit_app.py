"""
DeepOptions — Streamlit Interface
Run with: streamlit run ui/streamlit_app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

RESULTS = Path(__file__).resolve().parent.parent / "results"

# -----------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="DeepOptions",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 DeepOptions")
st.caption("Deep Reinforcement Learning Agent for SPY Options Trading · Applied Deep Learning · UF Spring 2026")

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
st.sidebar.header("Configuration")

target_dte    = st.sidebar.slider("Target DTE (days to expiry)", 7, 60, 30)
episode_len   = st.sidebar.slider("Episode length (trading days)", 20, 120, 60)
moneyness_pct = st.sidebar.slider("Moneyness filter (% from ATM)", 1, 15, 8) / 100
n_episodes    = st.sidebar.slider("Training episodes", 50, 1000, 300, step=50)

st.sidebar.markdown("---")
st.sidebar.subheader("Date Ranges")
train_start = st.sidebar.text_input("Train start", "2018-01-01")
train_end   = st.sidebar.text_input("Train end",   "2022-12-31")
test_start  = st.sidebar.text_input("Test start",  "2023-01-01")
test_end    = st.sidebar.text_input("Test end",    "2023-12-31")

st.sidebar.markdown("---")
run_training = st.sidebar.button("🚀 Train DQN Agent", type="primary")
load_results = st.sidebar.button("📂 Load Saved Results")

# -----------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------
tab_overview, tab_train, tab_backtest, tab_trades, tab_about = st.tabs([
    "Overview", "Training", "Backtest", "Trades", "About"
])

# -----------------------------------------------------------------------
# Helper: load saved metrics
# -----------------------------------------------------------------------
def load_saved_metrics():
    metrics_path = RESULTS / "eval_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return None

def load_npy(name):
    p = RESULTS / name
    return np.load(p) if p.exists() else None

# -----------------------------------------------------------------------
# Tab: Overview
# -----------------------------------------------------------------------
with tab_overview:
    metrics = load_saved_metrics()

    if metrics:
        st.subheader("Latest Evaluation Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Return",    f"{metrics.get('mean_return', metrics.get('mean_episode_return', 0))*100:.2f}%",
                  f"vs B&H {metrics.get('buy_and_hold', 0)*100:.2f}%")
        c2.metric("Sharpe Ratio",   f"{metrics.get('sharpe_ratio', 0):.3f}")
        c3.metric("Max Drawdown",   f"{metrics.get('max_drawdown', 0)*100:.2f}%")
        c4.metric("Win Rate",       f"{metrics.get('win_rate', 0)*100:.1f}%")

        st.markdown("---")
        col1, col2 = st.columns(2)

        eq_path = RESULTS / "equity_curve.png"
        if eq_path.exists():
            col1.image(str(eq_path), caption="Equity Curve — Agent vs Buy & Hold", use_container_width=True)

        tc_path = RESULTS / "training_curve.png"
        if tc_path.exists():
            col2.image(str(tc_path), caption="Training Curves (Reward / Loss / Epsilon)", use_container_width=True)

        ad_path = RESULTS / "action_distribution.png"
        if ad_path.exists():
            st.image(str(ad_path), caption="Action Distribution", width=400)
    else:
        st.info("No results found yet. Run training from the sidebar or use the **Training** tab.")
        st.markdown("""
        **Getting started:**
        1. Adjust hyperparameters in the sidebar
        2. Click **Train DQN Agent** to start training
        3. Results will appear here when training completes

        Or run from terminal:
        ```bash
        python src/train.py --episodes 500 --algo dqn
        ```
        """)

# -----------------------------------------------------------------------
# Tab: Training
# -----------------------------------------------------------------------
with tab_train:
    st.subheader("Train DQN Agent")

    if run_training:
        try:
            from src.data.loader import load_range, get_target_dte_series
            from src.env.options_env import OptionsEnv
            from src.models.dqn import DQNAgent

            # --- Load data ---
            with st.spinner(f"Loading training data {train_start} → {train_end}..."):
                df_raw = load_range(start=train_start, end=train_end,
                                    dte_min=7, dte_max=90, moneyness_pct=moneyness_pct)
                df_daily = get_target_dte_series(df_raw, target_dte=target_dte)

            st.success(f"Loaded {len(df_daily)} trading days")

            env = OptionsEnv(df_daily, episode_length=episode_len, target_dte=target_dte, seed=42)
            agent = DQNAgent(obs_dim=10, n_actions=4)

            # --- Training loop with live Streamlit updates ---
            progress_bar  = st.progress(0)
            reward_chart  = st.empty()
            status_text   = st.empty()

            ep_rewards, ep_losses = [], []
            RESULTS.mkdir(exist_ok=True)

            for ep in range(1, n_episodes + 1):
                obs, _ = env.reset()
                done, ep_reward, ep_loss_vals = False, 0.0, []
                while not done:
                    action = agent.select_action(obs)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    agent.buffer.push(obs, action, reward, next_obs, terminated or truncated)
                    loss = agent.update()
                    if loss: ep_loss_vals.append(loss)
                    obs = next_obs
                    ep_reward += reward
                    done = terminated or truncated

                ep_rewards.append(ep_reward)
                ep_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)
                progress_bar.progress(ep / n_episodes)

                if ep % 20 == 0 or ep == n_episodes:
                    status_text.markdown(
                        f"**Episode {ep}/{n_episodes}** | "
                        f"Avg reward (last 50): `{np.mean(ep_rewards[-50:]):+.4f}` | "
                        f"ε: `{agent.epsilon:.3f}` | "
                        f"Portfolio: `${env.portfolio_value():,.0f}`"
                    )
                    fig, ax = plt.subplots(figsize=(8, 3))
                    ax.plot(pd.Series(ep_rewards).rolling(20, min_periods=1).mean(),
                            color='steelblue', lw=2)
                    ax.axhline(0, color='gray', ls='--', alpha=0.5)
                    ax.set_title("Episode Reward (20-ep moving avg)")
                    ax.set_xlabel("Episode")
                    reward_chart.pyplot(fig)
                    plt.close(fig)

            # --- Save ---
            np.save(RESULTS / "dqn_rewards.npy",   np.array(ep_rewards))
            np.save(RESULTS / "dqn_losses.npy",    np.array(ep_losses))
            agent.save(str(RESULTS / "dqn_checkpoint.pt"))
            st.success("Training complete! Checkpoint saved to results/dqn_checkpoint.pt")
            st.info("Switch to the **Backtest** tab to evaluate on test data.")

        except Exception as e:
            st.error(f"Training failed: {e}")
            st.exception(e)

    else:
        st.markdown("""
        Configure hyperparameters in the sidebar, then click **Train DQN Agent**.

        Training will run in-browser with a live reward chart.
        For longer runs (500+ episodes), use the terminal instead:
        ```bash
        python src/train.py --episodes 500 --train_start 2018-01-01 --train_end 2022-12-31
        ```
        """)

        rewards = load_npy("dqn_rewards.npy")
        if rewards is not None:
            st.markdown(f"**Previous training run:** {len(rewards)} episodes")
            fig, ax = plt.subplots(figsize=(9, 3))
            ax.plot(rewards, alpha=0.3, color='steelblue')
            ax.plot(pd.Series(rewards).rolling(50, min_periods=1).mean(),
                    color='steelblue', lw=2, label='50-ep avg')
            ax.axhline(0, color='gray', ls='--', alpha=0.5)
            ax.set_title("Saved Training Reward History")
            ax.set_xlabel("Episode")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

# -----------------------------------------------------------------------
# Tab: Backtest
# -----------------------------------------------------------------------
with tab_backtest:
    st.subheader("Backtest on Test Set")

    checkpoint = RESULTS / "dqn_checkpoint.pt"

    if not checkpoint.exists():
        st.warning("No trained model found. Train the agent first.")
    else:
        run_backtest = st.button("▶ Run Backtest")

        if run_backtest or load_results:
            try:
                import torch
                from src.data.loader import load_range, get_target_dte_series
                from src.env.options_env import OptionsEnv
                from src.models.dqn import DQNAgent

                with st.spinner("Loading test data..."):
                    df_raw_test = load_range(start=test_start, end=test_end,
                                             dte_min=7, dte_max=90, moneyness_pct=moneyness_pct)
                    df_test = get_target_dte_series(df_raw_test, target_dte=target_dte)

                env_test = OptionsEnv(df_test, episode_length=episode_len, target_dte=target_dte, seed=0)

                agent = DQNAgent(obs_dim=10, n_actions=4)
                agent.load(str(checkpoint))
                agent.epsilon = 0.0

                # Evaluation
                final_vals, trade_counts, all_rets = [], [], []
                N_EVAL = 30

                for _ in range(N_EVAL):
                    obs, _ = env_test.reset()
                    done = False
                    while not done:
                        state_t = torch.FloatTensor(obs).unsqueeze(0)
                        with torch.no_grad():
                            action = int(agent.policy_net(state_t).argmax(dim=1).item())
                        obs, _, terminated, truncated, _ = env_test.step(action)
                        done = terminated or truncated
                    final_vals.append(env_test.portfolio_value())
                    trade_counts.append(len(env_test.trade_log))

                rets = np.array(final_vals) / env_test.initial_capital - 1
                sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8)) * np.sqrt(252 / episode_len)

                # B&H
                prices = df_test["UNDERLYING_LAST"].values
                bnh = []
                for i in range(0, len(prices) - episode_len, episode_len):
                    bnh.append(prices[i + episode_len - 1] / prices[i] - 1)
                bnh_mean = float(np.mean(bnh)) if bnh else 0.0

                # Metrics
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Mean Return",   f"{np.mean(rets)*100:.2f}%", f"B&H: {bnh_mean*100:.2f}%")
                c2.metric("Sharpe",        f"{sharpe:.3f}")
                c3.metric("Max Drawdown",  f"{float(np.min((1+rets)/np.maximum.accumulate(1+rets)-1))*100:.2f}%")
                c4.metric("Win Rate",      f"{np.mean(rets > 0)*100:.1f}%")
                c5.metric("Avg Trades/Ep", f"{np.mean(trade_counts):.1f}")

                # Return distribution
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                axes[0].hist(rets * 100, bins=20, color='steelblue', edgecolor='white')
                axes[0].axvline(bnh_mean * 100, color='red', ls='--', label=f'B&H avg: {bnh_mean*100:.2f}%')
                axes[0].set_xlabel("Episode Return (%)")
                axes[0].set_title("Return Distribution")
                axes[0].legend()

                axes[1].hist(trade_counts, bins=15, color='darkorange', edgecolor='white')
                axes[1].set_xlabel("Trades per Episode")
                axes[1].set_title("Trade Frequency")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # Single deterministic equity curve
                obs, _ = env_test.reset()
                done = False
                pvals = [env_test.initial_capital]
                while not done:
                    state_t = torch.FloatTensor(obs).unsqueeze(0)
                    with torch.no_grad():
                        action = int(agent.policy_net(state_t).argmax(dim=1).item())
                    obs, _, terminated, truncated, info = env_test.step(action)
                    pvals.append(env_test.portfolio_value())
                    done = terminated or truncated

                start_i = env_test._cursor - len(pvals)
                spy = env_test.df["UNDERLYING_LAST"].values
                bnh_curve = [
                    env_test.initial_capital * spy[min(start_i + i, len(spy)-1)] / spy[start_i]
                    for i in range(len(pvals))
                ]

                fig2, ax2 = plt.subplots(figsize=(10, 4))
                ax2.plot(pvals,     label='DQN Agent', color='steelblue', lw=2)
                ax2.plot(bnh_curve, label='Buy & Hold SPY', color='gray', lw=1.5, ls='--')
                ax2.axhline(env_test.initial_capital, color='red', ls=':', alpha=0.5, label='Initial capital')
                ax2.set_title("Equity Curve — Single Deterministic Rollout (Test 2023)")
                ax2.set_xlabel("Trading Steps")
                ax2.set_ylabel("Portfolio Value ($)")
                ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
                ax2.legend()
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

            except Exception as e:
                st.error(f"Backtest failed: {e}")
                st.exception(e)

# -----------------------------------------------------------------------
# Tab: Trades
# -----------------------------------------------------------------------
with tab_trades:
    st.subheader("Trade Log — Last Backtest Episode")

    checkpoint = RESULTS / "dqn_checkpoint.pt"
    if not checkpoint.exists():
        st.warning("Run backtest first.")
    else:
        show_trades = st.button("▶ Show Trade Log")
        if show_trades:
            try:
                import torch
                from src.data.loader import load_range, get_target_dte_series
                from src.env.options_env import OptionsEnv
                from src.models.dqn import DQNAgent

                with st.spinner("Running single episode..."):
                    df_raw_test = load_range(start=test_start, end=test_end,
                                             dte_min=7, dte_max=90, moneyness_pct=moneyness_pct)
                    df_test = get_target_dte_series(df_raw_test, target_dte=target_dte)
                    env_test = OptionsEnv(df_test, episode_length=episode_len, target_dte=target_dte, seed=7)
                    agent = DQNAgent(obs_dim=10, n_actions=4)
                    agent.load(str(checkpoint))
                    agent.epsilon = 0.0

                    obs, _ = env_test.reset()
                    done = False
                    while not done:
                        state_t = torch.FloatTensor(obs).unsqueeze(0)
                        with torch.no_grad():
                            action = int(agent.policy_net(state_t).argmax(dim=1).item())
                        obs, _, terminated, truncated, _ = env_test.step(action)
                        done = terminated or truncated

                trades_df = pd.DataFrame(env_test.trade_log)
                if len(trades_df) > 0:
                    st.metric("Total Trades", len(trades_df))
                    st.metric("Final Portfolio", f"${env_test.portfolio_value():,.2f}")

                    def color_action(val):
                        if val == "BUY_CALL":  return "background-color: #1a3d2e; color: #4ade80"
                        if val == "BUY_PUT":   return "background-color: #3d1a1a; color: #f87171"
                        return "background-color: #1e293b; color: #94a3b8"

                    def color_pnl(val):
                        if pd.isna(val): return ""
                        return "color: #4ade80" if val > 0 else "color: #f87171"

                    styled = trades_df.style.applymap(color_action, subset=["action"])
                    if "pnl" in trades_df.columns:
                        styled = styled.applymap(color_pnl, subset=["pnl"])
                    st.dataframe(styled, use_container_width=True)
                else:
                    st.info("No trades executed — agent held flat throughout the episode.")

            except Exception as e:
                st.error(f"Error: {e}")
                st.exception(e)

# -----------------------------------------------------------------------
# Tab: About
# -----------------------------------------------------------------------
with tab_about:
    st.subheader("About DeepOptions")
    st.markdown("""
    **DeepOptions** is an end-to-end Deep Reinforcement Learning system that trains an autonomous agent
    to trade SPY equity options using historical end-of-day data.

    ---

    ### Model
    | Component | Detail |
    |---|---|
    | Algorithm | Dueling DQN + Double DQN + Replay Buffer |
    | State dim | 10 (returns, IV rank, Greeks, spread, position) |
    | Actions | Hold / Buy Call / Buy Put / Sell-to-Close |
    | Reward | Sharpe-weighted PnL (rolling 20-step window) |
    | Framework | PyTorch |

    ### Data
    | Field | Value |
    |---|---|
    | Source | OptionsDX EOD |
    | Underlying | SPY |
    | Coverage | 2016–2023 |
    | Train split | 2018–2022 |
    | Test split | 2023 (held-out) |

    ### How to Run
    ```bash
    # Terminal training (recommended for long runs)
    python src/train.py --episodes 500 --algo dqn

    # This interface
    streamlit run ui/streamlit_app.py
    ```

    ---
    *Applied Deep Learning · University of Florida · Spring 2026*
    *All strategies are for academic research only and do not constitute financial advice.*
    """)
