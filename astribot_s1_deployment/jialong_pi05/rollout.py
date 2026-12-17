"""Deterministic robot-free rollout and complete command/state recording."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import ACTION_DIM, ACTION_HORIZON
from .sdk import S1SDK, SimulatedRobot, SimulatedSDK


class RolloutError(ValueError):
    """Raised for an invalid policy output or simulator command."""


@dataclass(frozen=True)
class CommandRecord:
    chunk: int
    step: int
    timestamp_s: float
    command: list[float]
    measured_state: list[float]


@dataclass
class RolloutResult:
    attempt_id: str
    task: str
    seed: int
    status: str
    success: bool
    duration_s: float
    command_count: int
    sdk_backend: str = "simulated_sdk"
    intervention: bool = False
    events: list[dict[str, object]] = field(default_factory=list)
    records: list[CommandRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["records"] = [asdict(record) for record in self.records]
        return payload

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return destination


Policy = Callable[[str, np.ndarray, int], np.ndarray]


def run_rollout(
    *,
    attempt_id: str,
    task: str,
    seed: int,
    policy: Policy,
    robot: SimulatedRobot | None = None,
    sdk: S1SDK | None = None,
    goal: np.ndarray | None = None,
    max_chunks: int = 40,
    execute_steps: int = 8,
    fps: float = 30.0,
    timeout_s: float = 60.0,
    success_tolerance: float = 0.03,
    goal_offset: np.ndarray | None = None,
) -> RolloutResult:
    if not 1 <= execute_steps <= ACTION_HORIZON:
        raise RolloutError("execute_steps must be in 1..32")
    if max_chunks < 1 or fps <= 0 or timeout_s <= 0:
        raise RolloutError("max_chunks, fps and timeout_s must be positive")
    if goal is not None and goal_offset is not None:
        raise RolloutError("pass either an absolute goal or a goal offset")
    if goal is not None:
        goal = np.asarray(goal, dtype=np.float64)
        if goal.shape != (ACTION_DIM,) or not np.isfinite(goal).all():
            raise RolloutError("goal must be finite joint25")
    if goal_offset is not None:
        goal_offset = np.asarray(goal_offset, dtype=np.float64)
        if goal_offset.shape != (ACTION_DIM,) or not np.isfinite(goal_offset).all():
            raise RolloutError("goal_offset must be finite joint25")
    if robot is not None and sdk is not None:
        raise RolloutError("pass either robot or sdk, not both")
    sdk = sdk or SimulatedSDK(robot or SimulatedRobot())
    records: list[CommandRecord] = []
    backend = getattr(sdk, "backend", "sdk_adapter")
    events: list[dict[str, object]] = [
        {"type": "episode_started", "attempt_id": attempt_id, "task": task, "seed": seed, "timestamp_s": 0.0},
    ]
    elapsed = 0.0
    status = "timeout"
    success = False
    try:
        sdk.initialize()
        if not sdk.get_control_rights_status():
            raise RolloutError("SDK did not acquire control rights")
        events.append({"type": "sdk_control_acquired", "timestamp_s": 0.0, "backend": backend})
        reset_episode = getattr(sdk, "reset_episode", None)
        if reset_episode is not None:
            reset_episode()
            events.append({"type": "simulation_reset", "timestamp_s": 0.0})
        initial_state = sdk.get_current_joints_position()
        if goal_offset is not None:
            goal = initial_state + goal_offset
        elif goal is None:
            goal = np.zeros(ACTION_DIM, dtype=np.float64)
        episode_started = time.monotonic()
        deadline = episode_started + timeout_s
        for chunk in range(max_chunks):
            if time.monotonic() >= deadline or elapsed >= timeout_s:
                break
            state = sdk.get_current_joints_position()
            prediction = np.asarray(policy(task, state, chunk), dtype=np.float64)
            if prediction.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(prediction).all():
                raise RolloutError("policy must return a finite [32, 25] action chunk")
            for step, command in enumerate(prediction[:execute_steps]):
                if time.monotonic() >= deadline or elapsed >= timeout_s:
                    break
                sdk.set_joints_position(
                    command,
                    control_way="direct",
                    use_wbc=False,
                    add_default_torso=False,
                    dt=1.0 / fps,
                )
                wait_for_step = getattr(sdk, "wait_for_step", None)
                if wait_for_step is not None:
                    wait_for_step(1.0 / fps)
                measured = sdk.get_current_joints_position()
                elapsed = min(timeout_s, max(elapsed + 1.0 / fps, time.monotonic() - episode_started))
                records.append(CommandRecord(chunk, step, elapsed, command.tolist(), measured.tolist()))
                if np.max(np.abs(measured - goal)) <= success_tolerance:
                    success = True
                    status = "completed"
                    events.append({"type": "success", "timestamp_s": elapsed, "chunk": chunk, "step": step})
                    break
            if success:
                break
        if not success:
            expired = time.monotonic() >= deadline or elapsed >= timeout_s
            status = "timeout" if expired else "max_chunks"
            events.append({"type": status, "timestamp_s": elapsed})
        events.append({"type": "episode_finished", "timestamp_s": elapsed, "status": status})
        return RolloutResult(
            attempt_id,
            task,
            seed,
            status,
            success,
            elapsed,
            len(records),
            sdk_backend=backend,
            events=events,
            records=records,
        )
    finally:
        sdk.stop_robot()
        events.append({"type": "sdk_stopped", "timestamp_s": elapsed})


def goal_policy(goals: dict[str, np.ndarray]) -> Policy:
    """Return a policy that linearly approaches the task goal from the observation."""

    def policy(task: str, state: np.ndarray, _chunk: int) -> np.ndarray:
        goal = np.asarray(goals[task], dtype=np.float64)
        fractions = np.linspace(0.25, 1.0, ACTION_HORIZON)[:, None]
        return state[None, :] + fractions * (goal[None, :] - state[None, :])

    return policy
