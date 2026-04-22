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
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
RUNS_DIR = RESULTS / "runs"
RUNS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def build_env(
    start: str,
    end: str,
    target_dte: int = 30,
    episode_length: int = 60,
    seed: Optional[int] = None,
):
    from src.data.loader import load_range, get_target_dte_series
    from src.env.options_env import OptionsEnv

    print(f"  Loading data {start} → {end} ...")
    df_raw = load_range(start=start, end=end, dte_min=7, dte_max=90, moneyness_pct=0.08)
    df_daily = get_target_dte_series(df_raw, target_dte=target_dte)
    print(f"  Daily series: {len(df_daily)} trading days")
    env = OptionsEnv(df_daily, episode_length=episode_length, target_dte=target_dte, seed=seed)
    return env, df_daily


def evaluate(agent_or_model, env, n_episodes: int = 50, algo: str = "dqn") -> dict:
    """Run agent on env for n_episodes; return performance dict."""
    final_values, n_trades = [], []
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    last_trade_log: list[dict] = []
    equity_curve: list[float] = []

    for ep_idx in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_values = [env.initial_capital]
        while not done:
            if algo == "dqn":
                import torch
                state_t = torch.FloatTensor(obs).unsqueeze(0).to(agent_or_model.device)
                with torch.no_grad():
                    action = int(agent_or_model.policy_net(state_t).argmax(dim=1).item())
            else:
                action, _ = agent_or_model.predict(obs, deterministic=True)
                action = int(action)
            action_counts[action] = action_counts.get(action, 0) + 1
            obs, reward, terminated, truncated, info = env.step(action)
            ep_values.append(env.portfolio_value())
            done = terminated or truncated
        final_values.append(env.portfolio_value())
        n_trades.append(len(env.trade_log))
        if ep_idx == n_episodes - 1:
            last_trade_log = list(env.trade_log)
            equity_curve = ep_values

    rets = np.array(final_values) / env.initial_capital - 1
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8)) * np.sqrt(252 / env.episode_length)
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
        "action_counts":       action_counts,
        "last_trade_log":      last_trade_log,
        "equity_curve":        [round(float(v), 2) for v in equity_curve],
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
    seed: int = 42,
    progress_callback: Optional[Callable[[dict], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> dict:
    from src.models.dqn import DQNAgent

    print("\n[DQN] Building training environment...")
    env, df_train = build_env(train_start, train_end, target_dte, episode_length, seed=seed)
    agent = DQNAgent(obs_dim=10, n_actions=4)

    rewards, losses, epsilons, portfolio_values = [], [], [], []
    t0 = time.time()

    print(f"[DQN] Training for {n_episodes} episodes...\n")
    for ep in range(1, n_episodes + 1):
        if should_stop and should_stop():
            print("[DQN] Stop signal received.")
            break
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

        if progress_callback:
            progress_callback(
                {
                    "episode": ep,
                    "total_episodes": n_episodes,
                    "mean_reward": round(float(np.mean(rewards[-50:])), 4),
                    "loss": round(float(np.mean(ep_losses)), 6) if ep_losses else None,
                    "epsilon": round(float(agent.epsilon), 4),
                    "portfolio": round(float(portfolio_values[-1]), 2),
                }
            )

    # Save weights + arrays
    agent.save(str(RESULTS / "dqn_checkpoint.pt"))
    np.save(RESULTS / "dqn_rewards.npy",         np.array(rewards))
    np.save(RESULTS / "dqn_losses.npy",          np.array(losses))
    np.save(RESULTS / "dqn_epsilons.npy",        np.array(epsilons))
    np.save(RESULTS / "dqn_portfolio_values.npy", np.array(portfolio_values))
    print(f"\n[DQN] Training complete. Checkpoint saved to results/dqn_checkpoint.pt")

    return {"agent": agent, "df_train": df_train, "history": {
        "rewards": rewards,
        "losses": losses,
        "epsilons": epsilons,
        "portfolio_values": portfolio_values,
    }}


# ---------------------------------------------------------------------------
# PPO training loop
# ---------------------------------------------------------------------------

def train_ppo(
    train_start: str,
    train_end: str,
    total_timesteps: int,
    target_dte: int,
    episode_length: int,
    seed: int = 42,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> dict:
    from src.models.ppo_agent import make_ppo

    print("\n[PPO] Building training environment...")
    env, df_train = build_env(train_start, train_end, target_dte, episode_length, seed=seed)
    model = make_ppo(env, tensorboard_log=None)

    print(f"[PPO] Training for {total_timesteps:,} timesteps...")
    if progress_callback:
        try:
            from stable_baselines3.common.callbacks import BaseCallback

            class ProgressCallback(BaseCallback):
                def __init__(self, total: int):
                    super().__init__()
                    self.total = total

                def _on_step(self) -> bool:
                    progress_callback(
                        {
                            "timesteps": int(self.num_timesteps),
                            "total_timesteps": self.total,
                            "message": f"Timesteps {self.num_timesteps}/{self.total}",
                        }
                    )
                    return True

            model.learn(total_timesteps=total_timesteps, progress_bar=False, callback=ProgressCallback(total_timesteps))
        except Exception:
            model.learn(total_timesteps=total_timesteps, progress_bar=False)
    else:
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
    model.save(str(RESULTS / "ppo_checkpoint"))
    print("[PPO] Training complete. Checkpoint saved to results/ppo_checkpoint.zip")

    return {"agent": model, "df_train": df_train}


# ---------------------------------------------------------------------------
# Evaluation + plots
# ---------------------------------------------------------------------------

def run_evaluation(agent, df_train, algo: str, test_start: str, test_end: str,
                   target_dte: int, episode_length: int, eval_episodes: int = 50, seed: int = 123):
    print(f"\n[Eval] Building test environment {test_start} → {test_end}...")
    env_test, df_test = build_env(test_start, test_end, target_dte, episode_length, seed=seed)

    print("[Eval] Running evaluation episodes...")
    metrics = evaluate(agent, env_test, n_episodes=eval_episodes, algo=algo)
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
    return metrics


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
    p.add_argument("--seed",         default=42,   type=int)
    p.add_argument("--eval_episodes", default=50, type=int)
    p.add_argument("--run_name",     default=None)
    p.add_argument("--baseline_metrics", default=None, help="Path to D2 baseline metrics JSON")
    return p.parse_args()


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _archive_latest_outputs(run_dir: Path) -> None:
    files = [
        "eval_metrics.json",
        "training_curve.png",
        "equity_curve.png",
        "dqn_rewards.npy",
        "dqn_losses.npy",
        "dqn_epsilons.npy",
        "dqn_portfolio_values.npy",
        "dqn_checkpoint.pt",
        "ppo_checkpoint.zip",
    ]
    for name in files:
        src = RESULTS / name
        if src.exists():
            shutil.copy2(src, run_dir / name)


def _write_d2_vs_d3(baseline_path: Optional[str], metrics: dict, run_dir: Path) -> Optional[dict]:
    if not baseline_path:
        return None
    p = Path(baseline_path)
    if not p.exists():
        print(f"[Compare] Baseline not found at {p}")
        return None
    with open(p) as f:
        baseline = json.load(f)

    compare_keys = [
        "mean_episode_return",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
        "mean_trades_per_ep",
        "buy_and_hold_return",
        "excess_return",
    ]
    table = []
    for key in compare_keys:
        d2 = baseline.get(key)
        d3 = metrics.get(key)
        if isinstance(d2, (float, int)) and isinstance(d3, (float, int)):
            delta = round(float(d3) - float(d2), 4)
        else:
            delta = None
        table.append({"metric": key, "deliverable2": d2, "deliverable3": d3, "delta_d3_minus_d2": delta})

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "rows": table}
    _write_json(run_dir / "comparison_d2_vs_d3.json", payload)
    _write_json(RESULTS / "comparison_d2_vs_d3.json", payload)
    return payload


if __name__ == "__main__":
    args = parse_args()
    set_global_seed(args.seed)

    run_id = args.run_name or f"{args.algo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("  DeepOptions Training")
    print(f"  Algorithm  : {args.algo.upper()}")
    print(f"  Train      : {args.train_start} → {args.train_end}")
    print(f"  Test       : {args.test_start}  → {args.test_end}")
    print(f"  Target DTE : {args.target_dte}")
    print(f"  Seed       : {args.seed}")
    print(f"  Run ID     : {run_id}")
    print("=" * 55)

    if args.algo == "dqn":
        result = train_dqn(
            args.train_start, args.train_end,
            args.episodes, args.target_dte, args.ep_length, seed=args.seed,
        )
    else:
        result = train_ppo(
            args.train_start, args.train_end,
            args.timesteps, args.target_dte, args.ep_length, seed=args.seed,
        )

    metrics = run_evaluation(
        result["agent"], result["df_train"], args.algo,
        args.test_start, args.test_end,
        args.target_dte, args.ep_length,
        eval_episodes=args.eval_episodes,
        seed=args.seed + 1000,
    )

    latest_trade_log = metrics.pop("last_trade_log", [])
    equity_curve = metrics.pop("equity_curve", [])
    action_counts = metrics.pop("action_counts", {})

    run_meta = {
        "run_id": run_id,
        "algo": args.algo,
        "seed": args.seed,
        "train_start": args.train_start,
        "train_end": args.train_end,
        "test_start": args.test_start,
        "test_end": args.test_end,
        "target_dte": args.target_dte,
        "episode_length": args.ep_length,
        "eval_episodes": args.eval_episodes,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    _write_json(RESULTS / "eval_metrics.json", metrics)
    _write_json(RESULTS / "trade_log_latest.json", latest_trade_log)
    _write_json(RESULTS / "equity_curve_data.json", {"values": equity_curve})
    _write_json(RESULTS / "action_summary.json", action_counts)

    _archive_latest_outputs(run_dir)
    _write_json(run_dir / "eval_metrics.json", metrics)
    _write_json(run_dir / "trade_log_latest.json", latest_trade_log)
    _write_json(run_dir / "equity_curve_data.json", {"values": equity_curve})
    _write_json(run_dir / "action_summary.json", action_counts)

    d2_vs_d3 = _write_d2_vs_d3(args.baseline_metrics, metrics, run_dir)

    run_summary = {
        **run_meta,
        "metrics": metrics,
        "action_summary": action_counts,
        "trade_count": len(latest_trade_log),
        "comparison_available": d2_vs_d3 is not None,
    }
    _write_json(run_dir / "run_summary.json", run_summary)
    _write_json(RESULTS / "run_summary.json", run_summary)
    _write_json(RESULTS / "latest_run.json", {"run_id": run_id, "path": str(run_dir)})

    print(f"[Run] Saved run artifacts in {run_dir}")
