"""
DeepOptions — DQN training script.

Usage
-----
    python src/train.py                         # default settings
    python src/train.py --episodes 1000 --algo dqn
    python src/train.py --algo ppo --timesteps 300000

Outputs saved to results/:
    dqn_rewards.npy          per-episode reward history
    dqn_equity.npy           per-episode final portfolio value
    dqn_checkpoint.pt        trained model weights
    eval_metrics.json        test-set evaluation summary
    training_curve.png       reward + loss curve plot
    equity_curve.png         agent vs buy-and-hold on test set
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_env(start: str, end: str, target_dte: int = 30, episode_length: int = 60):
    from src.data.loader import load_range, get_target_dte_series
    from src.env.options_env import OptionsEnv

    print(f"  Loading data {start} → {end} ...")
    df_raw = load_range(start=start, end=end, dte_min=7, dte_max=90, moneyness_pct=0.08)
    df_daily = get_target_dte_series(df_raw, target_dte=target_dte)
    print(f"  Daily series: {len(df_daily)} trading days")
    env = OptionsEnv(df_daily, episode_length=episode_length, target_dte=target_dte)
    return env, df_daily


def evaluate(agent_or_model, env, n_episodes: int = 50, algo: str = "dqn") -> dict:
    """Run agent on env for n_episodes; return performance dict."""
    episode_returns, final_values, n_trades = [], [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done, ep_ret = False, 0.0
        while not done:
            if algo == "dqn":
                action = agent_or_model.select_action(obs)
                # Force greedy during eval
                import random, torch
                agent_or_model.epsilon = 0.0
            else:
                action, _ = agent_or_model.predict(obs, deterministic=True)
                action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += reward
            done = terminated or truncated
        episode_returns.append(ep_ret)
        final_values.append(env.portfolio_value())
        n_trades.append(len(env.trade_log))

    rets = np.array(final_values) / env.initial_capital - 1
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8)) * np.sqrt(252 / env.episode_length)
    cum_rets = np.cumprod(1 + rets) - 1
    running_max = np.maximum.accumulate(1 + rets)
    drawdowns = (1 + rets) / running_max - 1
    max_dd = float(np.min(drawdowns))

    return {
        "mean_episode_return": round(float(np.mean(rets)), 4),
        "std_episode_return":  round(float(np.std(rets)), 4),
        "sharpe_ratio":        round(sharpe, 3),
        "max_drawdown":        round(max_dd, 4),
        "win_rate":            round(float(np.mean(rets > 0)), 3),
        "mean_trades_per_ep":  round(float(np.mean(n_trades)), 1),
        "n_episodes":          n_episodes,
    }


def buy_and_hold_return(df_daily, episode_length: int = 60) -> float:
    """Average return of simply holding SPY for episode_length days."""
    prices = df_daily["UNDERLYING_LAST"].values
    returns = []
    for i in range(0, len(prices) - episode_length, episode_length):
        r = prices[i + episode_length - 1] / prices[i] - 1
        returns.append(r)
    return float(np.mean(returns)) if returns else 0.0


# ---------------------------------------------------------------------------
# DQN training loop
# ---------------------------------------------------------------------------

def train_dqn(
    train_start: str,
    train_end: str,
    n_episodes: int,
    target_dte: int,
    episode_length: int,
) -> dict:
    from src.models.dqn import DQNAgent

    print("\n[DQN] Building training environment...")
    env, df_train = build_env(train_start, train_end, target_dte, episode_length)
    agent = DQNAgent(obs_dim=10, n_actions=4)

    rewards, losses, epsilons, portfolio_values = [], [], [], []
    t0 = time.time()

    print(f"[DQN] Training for {n_episodes} episodes...\n")
    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        done, ep_reward, ep_losses = False, 0.0, []

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.buffer.push(obs, action, reward, next_obs, terminated or truncated)
            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)
            obs = next_obs
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        epsilons.append(agent.epsilon)
        portfolio_values.append(env.portfolio_value())

        if ep % 50 == 0 or ep == 1:
            elapsed = time.time() - t0
            print(
                f"  Ep {ep:4d}/{n_episodes} | "
                f"reward={np.mean(rewards[-50:]):+.4f} | "
                f"loss={np.mean(losses[-50:]):.5f} | "
                f"ε={agent.epsilon:.3f} | "
                f"portfolio=${portfolio_values[-1]:,.0f} | "
                f"{elapsed:.0f}s"
            )

    # Save weights + arrays
    agent.save(str(RESULTS / "dqn_checkpoint.pt"))
    np.save(RESULTS / "dqn_rewards.npy",         np.array(rewards))
    np.save(RESULTS / "dqn_losses.npy",          np.array(losses))
    np.save(RESULTS / "dqn_epsilons.npy",        np.array(epsilons))
    np.save(RESULTS / "dqn_portfolio_values.npy", np.array(portfolio_values))
    print(f"\n[DQN] Training complete. Checkpoint saved to results/dqn_checkpoint.pt")

    return {"agent": agent, "df_train": df_train}


# ---------------------------------------------------------------------------
# PPO training loop
# ---------------------------------------------------------------------------

def train_ppo(
    train_start: str,
    train_end: str,
    total_timesteps: int,
    target_dte: int,
    episode_length: int,
) -> dict:
    from src.models.ppo_agent import make_ppo

    print("\n[PPO] Building training environment...")
    env, df_train = build_env(train_start, train_end, target_dte, episode_length)
    model = make_ppo(env, tensorboard_log=str(RESULTS / "ppo_tb"))

    print(f"[PPO] Training for {total_timesteps:,} timesteps...")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(str(RESULTS / "ppo_checkpoint"))
    print("[PPO] Training complete. Checkpoint saved to results/ppo_checkpoint.zip")

    return {"agent": model, "df_train": df_train}


# ---------------------------------------------------------------------------
# Evaluation + plots
# ---------------------------------------------------------------------------

def run_evaluation(agent, df_train, algo: str, test_start: str, test_end: str,
                   target_dte: int, episode_length: int):
    print(f"\n[Eval] Building test environment {test_start} → {test_end}...")
    env_test, df_test = build_env(test_start, test_end, target_dte, episode_length)

    print("[Eval] Running evaluation episodes...")
    metrics = evaluate(agent, env_test, n_episodes=50, algo=algo)
    bnh = buy_and_hold_return(df_test, episode_length)
    metrics["buy_and_hold_return"] = round(bnh, 4)
    metrics["excess_return"] = round(metrics["mean_episode_return"] - bnh, 4)

    print("\n===== Test-Set Results =====")
    for k, v in metrics.items():
        print(f"  {k:<30} {v}")

    with open(RESULTS / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[Eval] Metrics saved to results/eval_metrics.json")

    _plot_training_curves(algo)
    _plot_equity_curve(agent, env_test, algo)


def _plot_training_curves(algo: str):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    if algo != "dqn":
        return

    rewards  = np.load(RESULTS / "dqn_rewards.npy")
    losses   = np.load(RESULTS / "dqn_losses.npy")
    epsilons = np.load(RESULTS / "dqn_epsilons.npy")

    window = 50
    smooth = lambda x: pd.Series(x).rolling(window, min_periods=1).mean().values

    import pandas as pd
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    fig.suptitle("DQN Training Curves", fontsize=13, fontweight="bold")

    axes[0].plot(rewards, alpha=0.3, color="steelblue")
    axes[0].plot(smooth(rewards), color="steelblue", lw=2, label=f"{window}-ep avg")
    axes[0].set_ylabel("Episode Reward (Sharpe)")
    axes[0].legend()

    axes[1].plot(losses, alpha=0.3, color="darkorange")
    axes[1].plot(smooth(losses), color="darkorange", lw=2)
    axes[1].set_ylabel("Huber Loss")

    axes[2].plot(epsilons, color="mediumpurple", lw=1.5)
    axes[2].set_ylabel("Epsilon")
    axes[2].set_xlabel("Episode")

    plt.tight_layout()
    plt.savefig(RESULTS / "training_curve.png", dpi=150)
    plt.close()
    print("[Plot] Saved results/training_curve.png")


def _plot_equity_curve(agent, env, algo: str):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    # Single deterministic rollout for visualisation
    if algo == "dqn":
        agent.epsilon = 0.0

    obs, _ = env.reset()
    done = False
    values, dates = [env.initial_capital], []

    while not done:
        if algo == "dqn":
            import torch
            state_t = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                action = int(agent.policy_net(state_t).argmax(dim=1).item())
        else:
            action, _ = agent.predict(obs, deterministic=True)
            action = int(action)

        obs, _, terminated, truncated, info = env.step(action)
        values.append(env.portfolio_value())
        dates.append(info.get("date", ""))
        done = terminated or truncated

    # Buy-and-hold benchmark over same period
    start_idx = env._cursor - len(values)
    prices = env.df["UNDERLYING_LAST"].values
    bnh_values = [
        env.initial_capital * prices[min(start_idx + i, len(prices) - 1)] / prices[start_idx]
        for i in range(len(values))
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(values,     label=f"{algo.upper()} Agent", color="steelblue", lw=2)
    ax.plot(bnh_values, label="Buy & Hold SPY",        color="gray",      lw=1.5, ls="--")
    ax.axhline(env.initial_capital, color="red", ls=":", alpha=0.5, label="Initial capital")
    ax.set_title("Equity Curve — Agent vs Buy & Hold (Test Set)", fontsize=12)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(RESULTS / "equity_curve.png", dpi=150)
    plt.close()
    print("[Plot] Saved results/equity_curve.png")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train DeepOptions RL agent")
    p.add_argument("--algo",         default="dqn",       choices=["dqn", "ppo"])
    p.add_argument("--episodes",     default=500,  type=int)
    p.add_argument("--timesteps",    default=200_000, type=int, help="PPO only")
    p.add_argument("--train_start",  default="2018-01-01")
    p.add_argument("--train_end",    default="2022-12-31")
    p.add_argument("--test_start",   default="2023-01-01")
    p.add_argument("--test_end",     default="2023-12-31")
    p.add_argument("--target_dte",   default=30,   type=int)
    p.add_argument("--ep_length",    default=60,   type=int)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 55)
    print("  DeepOptions Training")
    print(f"  Algorithm  : {args.algo.upper()}")
    print(f"  Train      : {args.train_start} → {args.train_end}")
    print(f"  Test       : {args.test_start}  → {args.test_end}")
    print(f"  Target DTE : {args.target_dte}")
    print("=" * 55)

    if args.algo == "dqn":
        result = train_dqn(
            args.train_start, args.train_end,
            args.episodes, args.target_dte, args.ep_length,
        )
    else:
        result = train_ppo(
            args.train_start, args.train_end,
            args.timesteps, args.target_dte, args.ep_length,
        )

    run_evaluation(
        result["agent"], result["df_train"], args.algo,
        args.test_start, args.test_end,
        args.target_dte, args.ep_length,
    )
