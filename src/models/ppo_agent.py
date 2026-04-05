"""
PPO agent via Stable-Baselines3 — thin wrapper for consistent API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def make_ppo(env, tensorboard_log: Optional[str] = None):
    """
    Instantiate a PPO agent with an MLP policy.
    Requires stable-baselines3 to be installed.
    """
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as e:
        raise ImportError("Install stable-baselines3: pip install stable-baselines3") from e

    vec_env = DummyVecEnv([lambda: env])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=tensorboard_log,
    )
    return model


def train_ppo(env, total_timesteps: int = 200_000, save_path: Optional[str] = None):
    model = make_ppo(env, tensorboard_log="results/ppo_tb")
    model.learn(total_timesteps=total_timesteps)
    if save_path:
        model.save(save_path)
    return model


def evaluate_ppo(model, env, n_episodes: int = 10) -> dict:
    rewards, lengths = [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward, ep_len = 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            ep_reward += reward
            ep_len += 1
            done = terminated or truncated
        rewards.append(ep_reward)
        lengths.append(ep_len)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_length": float(np.mean(lengths)),
    }
