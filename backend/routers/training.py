"""
/api/training — trigger and monitor agent training runs.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
RUNS_DIR = RESULTS / "runs"
RESULTS.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)

_lock = threading.Lock()

# In-memory training state
_state: dict = {
    "status": "idle",  # idle | running | done | error
    "algorithm": None,
    "run_id": None,
    "episode": 0,
    "total_episodes": 0,
    "timesteps": 0,
    "total_timesteps": 0,
    "mean_reward": None,
    "epsilon": None,
    "loss": None,
    "message": "",
    "started_at": None,
    "finished_at": None,
}


class TrainRequest(BaseModel):
    algorithm: str = Field(default="dqn", pattern="^(dqn|ppo)$")
    train_start: str = "2018-01-01"
    train_end: str = "2022-12-31"
    test_start: str = "2023-01-01"
    test_end: str = "2023-12-31"
    episodes: int = 200
    timesteps: int = 120_000
    eval_episodes: int = 50
    target_dte: int = 30
    episode_length: int = 60
    seed: int = 42
    run_name: Optional[str] = None
    baseline_metrics: Optional[str] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _update_state(**updates) -> None:
    with _lock:
        _state.update(updates)


def _snapshot_state() -> dict:
    with _lock:
        return dict(_state)


def _make_run_id(req: TrainRequest) -> str:
    if req.run_name:
        return req.run_name
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{req.algorithm}_{ts}"


@router.post("/start")
def start_training(req: TrainRequest):
    state = _snapshot_state()
    if state["status"] == "running":
        raise HTTPException(status_code=409, detail="Training already in progress")

    run_id = _make_run_id(req)
    _update_state(
        status="running",
        algorithm=req.algorithm,
        run_id=run_id,
        episode=0,
        total_episodes=req.episodes if req.algorithm == "dqn" else 0,
        timesteps=0,
        total_timesteps=req.timesteps if req.algorithm == "ppo" else 0,
        mean_reward=None,
        epsilon=None,
        loss=None,
        message="Initialising...",
        started_at=_utc_now(),
        finished_at=None,
    )

    thread = threading.Thread(target=_train_worker, args=(req, run_id), daemon=True)
    thread.start()
    return {"message": "Training started", "algorithm": req.algorithm, "run_id": run_id}


@router.get("/status")
def training_status():
    return _snapshot_state()


@router.post("/stop")
def stop_training():
    state = _snapshot_state()
    if state["status"] != "running":
        raise HTTPException(status_code=400, detail="No training in progress")
    _update_state(status="idle", message="Stop requested by user", finished_at=_utc_now())
    return {"message": "Stop requested"}


def _train_worker(req: TrainRequest, run_id: str):
    try:
        import sys

        sys.path.insert(0, str(ROOT))
        import src.train as train_mod

        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        train_mod.set_global_seed(req.seed)

        def progress_callback(payload: dict) -> None:
            _update_state(
                episode=int(payload.get("episode", _state["episode"])),
                total_episodes=int(payload.get("total_episodes", _state["total_episodes"])),
                timesteps=int(payload.get("timesteps", _state["timesteps"])),
                total_timesteps=int(payload.get("total_timesteps", _state["total_timesteps"])),
                mean_reward=payload.get("mean_reward"),
                epsilon=payload.get("epsilon"),
                loss=payload.get("loss"),
                message=payload.get("message", f"Training {req.algorithm.upper()}..."),
            )

        def should_stop() -> bool:
            return _snapshot_state()["status"] != "running"

        if req.algorithm == "dqn":
            result = train_mod.train_dqn(
                req.train_start,
                req.train_end,
                req.episodes,
                req.target_dte,
                req.episode_length,
                seed=req.seed,
                progress_callback=progress_callback,
                should_stop=should_stop,
            )
        else:
            result = train_mod.train_ppo(
                req.train_start,
                req.train_end,
                req.timesteps,
                req.target_dte,
                req.episode_length,
                seed=req.seed,
                progress_callback=progress_callback,
            )

        if should_stop():
            _update_state(status="idle", message="Stopped by user", finished_at=_utc_now())
            return

        metrics = train_mod.run_evaluation(
            result["agent"],
            result["df_train"],
            req.algorithm,
            req.test_start,
            req.test_end,
            req.target_dte,
            req.episode_length,
            eval_episodes=req.eval_episodes,
            seed=req.seed + 1000,
        )

        latest_trade_log = metrics.pop("last_trade_log", [])
        equity_curve = metrics.pop("equity_curve", [])
        action_counts = metrics.pop("action_counts", {})

        # Persist latest + run-specific artifacts for UI/reporting.
        _write_json(RESULTS / "eval_metrics.json", metrics)
        _write_json(RESULTS / "trade_log_latest.json", latest_trade_log)
        _write_json(RESULTS / "equity_curve_data.json", {"values": equity_curve})
        _write_json(RESULTS / "action_summary.json", action_counts)
        _write_json(run_dir / "eval_metrics.json", metrics)
        _write_json(run_dir / "trade_log_latest.json", latest_trade_log)
        _write_json(run_dir / "equity_curve_data.json", {"values": equity_curve})
        _write_json(run_dir / "action_summary.json", action_counts)

        run_summary = {
            "run_id": run_id,
            "algo": req.algorithm,
            "seed": req.seed,
            "train_start": req.train_start,
            "train_end": req.train_end,
            "test_start": req.test_start,
            "test_end": req.test_end,
            "target_dte": req.target_dte,
            "episode_length": req.episode_length,
            "eval_episodes": req.eval_episodes,
            "generated_at_utc": _utc_now(),
            "metrics": metrics,
            "action_summary": action_counts,
            "trade_count": len(latest_trade_log),
        }
        _write_json(run_dir / "run_summary.json", run_summary)
        _write_json(RESULTS / "run_summary.json", run_summary)
        _write_json(RESULTS / "latest_run.json", {"run_id": run_id, "path": str(run_dir)})

        if req.baseline_metrics:
            train_mod._write_d2_vs_d3(req.baseline_metrics, metrics, run_dir)  # type: ignore[attr-defined]

        _update_state(
            status="done",
            message="Training and evaluation complete",
            finished_at=_utc_now(),
        )

    except Exception as e:
        _update_state(status="error", message=str(e), finished_at=_utc_now())
