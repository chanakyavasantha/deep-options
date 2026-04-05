"""
/api/training — trigger and monitor agent training runs.
"""

import threading
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

# In-memory training state (replace with a DB in production)
_state: dict = {
    "status": "idle",          # idle | running | done | error
    "episode": 0,
    "total_episodes": 0,
    "mean_reward": None,
    "epsilon": 1.0,
    "loss": None,
    "message": "",
}


class TrainRequest(BaseModel):
    start: str = "2020-01-01"
    end: str = "2022-12-31"
    episodes: int = 500
    algorithm: str = "dqn"       # "dqn" | "ppo"
    episode_length: int = 60


@router.post("/start")
def start_training(req: TrainRequest):
    global _state
    if _state["status"] == "running":
        raise HTTPException(status_code=409, detail="Training already in progress")

    _state = {**_state, "status": "running", "episode": 0,
              "total_episodes": req.episodes, "message": "Initialising..."}

    thread = threading.Thread(target=_train_worker, args=(req,), daemon=True)
    thread.start()
    return {"message": "Training started", "algorithm": req.algorithm}


@router.get("/status")
def training_status():
    return _state


@router.post("/stop")
def stop_training():
    global _state
    if _state["status"] != "running":
        raise HTTPException(status_code=400, detail="No training in progress")
    _state["status"] = "idle"
    _state["message"] = "Stopped by user"
    return {"message": "Training stopped"}


def _train_worker(req: TrainRequest):
    global _state
    import sys, os, numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

    try:
        from src.data.loader import load_range, get_daily_atm_snapshot
        from src.env.options_env import OptionsEnv

        df = load_range(start=req.start, end=req.end)
        snap = get_daily_atm_snapshot(df)
        env = OptionsEnv(snap, episode_length=req.episode_length)

        if req.algorithm == "dqn":
            from src.models.dqn import DQNAgent
            agent = DQNAgent()
            rewards = []

            for ep in range(req.episodes):
                if _state["status"] != "running":
                    break
                obs, _ = env.reset()
                done, ep_reward, loss_vals = False, 0.0, []
                while not done:
                    action = agent.select_action(obs)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    agent.buffer.push(obs, action, reward, obs, terminated or truncated)
                    loss = agent.update()
                    if loss is not None:
                        loss_vals.append(loss)
                    ep_reward += reward
                    done = terminated or truncated

                rewards.append(ep_reward)
                _state.update({
                    "episode": ep + 1,
                    "mean_reward": round(float(np.mean(rewards[-50:])), 4),
                    "epsilon": round(agent.epsilon, 4),
                    "loss": round(float(np.mean(loss_vals)), 6) if loss_vals else None,
                    "message": f"Episode {ep+1}/{req.episodes}",
                })

        elif req.algorithm == "ppo":
            from src.models.ppo_agent import train_ppo
            model = train_ppo(env, total_timesteps=req.episodes * req.episode_length)
            _state["message"] = "PPO training complete"

        _state["status"] = "done"

    except Exception as e:
        _state["status"] = "error"
        _state["message"] = str(e)
