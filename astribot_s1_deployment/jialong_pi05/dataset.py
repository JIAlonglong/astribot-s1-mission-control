"""Synthetic episode generation and balanced, allowlist-only sampling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from . import ACTION_DIM, ACTION_HORIZON
from .contracts import ContractError, EpisodeRef, Manifest


def task_action_offset(task: str) -> np.ndarray:
    """Return small, distinct joint-space targets for offline workflow checks."""
    offset = np.zeros(ACTION_DIM, dtype=np.float32)
    if task == "T1":
        offset[18] = 0.04
    elif task == "T2":
        offset[20] = -0.04
    return offset


@dataclass(frozen=True)
class EpisodeData:
    ref: EpisodeRef
    state: np.ndarray
    actions: np.ndarray

    def validate(self) -> None:
        expected = (self.ref.frames, ACTION_DIM)
        if self.state.shape != expected or self.actions.shape != expected:
            raise ContractError(f"{self.ref.episode_id} arrays must have shape {expected}")
        if not np.isfinite(self.state).all() or not np.isfinite(self.actions).all():
            raise ContractError(f"{self.ref.episode_id} contains non-finite values")


@dataclass(frozen=True)
class Sample:
    episode_id: str
    task: str
    source: str
    anchor: int
    state: np.ndarray
    actions: np.ndarray
    action_valid_mask: np.ndarray


class SyntheticDataset:
    """Deterministic in-memory data that has the same 25D/32-step shape as S1."""

    def __init__(self, manifest: Manifest, episodes: dict[str, EpisodeData]):
        manifest.validate()
        self.manifest = manifest
        self.episodes = episodes
        missing = set(manifest.allowlist) - set(episodes)
        if missing:
            raise ContractError(f"synthetic data missing allowlisted episodes: {sorted(missing)}")
        for episode_id in manifest.allowlist:
            episodes[episode_id].validate()

    @classmethod
    def create(cls, manifest: Manifest, seed: int = 42, frames: int | None = None) -> "SyntheticDataset":
        rng = np.random.default_rng(seed)
        episodes: dict[str, EpisodeData] = {}
        for ref in manifest.episodes:
            length = ref.frames if frames is None else frames
            if length < ACTION_HORIZON:
                raise ValueError("synthetic frames must be at least the action horizon")
            base = rng.normal(0.0, 0.05, ACTION_DIM)
            state = base + rng.normal(0.0, 0.001, (length, ACTION_DIM))
            offset = task_action_offset(ref.task)
            actions = state + offset + rng.normal(0.0, 0.002, (length, ACTION_DIM))
            synthetic_ref = EpisodeRef(
                episode_id=ref.episode_id,
                task=ref.task,
                source=ref.source,
                frames=length,
                fps=ref.fps,
                success=ref.success,
            )
            episodes[ref.episode_id] = EpisodeData(synthetic_ref, state, actions)
        return cls(manifest, episodes)


class EpisodeSampler:
    """Task-balanced sampler with explicit source quotas and audit counters."""

    def __init__(self, dataset: SyntheticDataset, seed: int = 42):
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self._by_task: dict[str, list[EpisodeRef]] = defaultdict(list)
        for ref in dataset.manifest.episodes:
            self._by_task[ref.task].append(ref)
        self.stats = Counter()

    def _choose_source(self, task: str, source_quota: dict[str, float] | None) -> str:
        available = sorted({ref.source for ref in self._by_task[task]})
        if not available:
            raise ContractError(f"task {task} has no allowlisted episodes")
        if source_quota is None:
            return str(self.rng.choice(available))
        for source, weight in source_quota.items():
            if not np.isfinite(weight) or weight < 0:
                raise ContractError(f"invalid source quota for {source}: {weight}")
        weights = np.asarray([max(0.0, float(source_quota.get(source, 0.0))) for source in available])
        if not weights.any():
            if "demo" in available:
                return "demo"
            raise ContractError(f"source quota has no available mass for task {task}")
        weights /= weights.sum()
        return str(self.rng.choice(available, p=weights))

    def sample(self, source_quota: dict[str, float] | None = None) -> Sample:
        tasks = sorted(self._by_task)
        task = str(self.rng.choice(tasks))
        source = self._choose_source(task, source_quota)
        episodes = [ref for ref in self._by_task[task] if ref.source == source]
        if not episodes:
            raise ContractError(f"no episode for task={task}, source={source}")
        ref = episodes[int(self.rng.integers(len(episodes)))]
        data = self.dataset.episodes[ref.episode_id]
        anchor = int(self.rng.integers(ref.frames - ACTION_HORIZON + 1))
        self.stats.update({"samples": 1, f"task:{task}": 1, f"source:{source}": 1, f"episode:{ref.episode_id}": 1})
        return Sample(
            episode_id=ref.episode_id,
            task=task,
            source=source,
            anchor=anchor,
            state=data.state[anchor].copy(),
            actions=data.actions[anchor : anchor + ACTION_HORIZON].copy(),
            action_valid_mask=np.ones((ACTION_HORIZON, ACTION_DIM), dtype=bool),
        )

    def batch(self, size: int, source_quota: dict[str, float] | None = None) -> dict[str, np.ndarray | list[str]]:
        if size <= 0:
            raise ValueError("batch size must be positive")
        samples = [self.sample(source_quota) for _ in range(size)]
        return {
            "state": np.stack([item.state for item in samples]),
            "actions": np.stack([item.actions for item in samples]),
            "action_valid_mask": np.stack([item.action_valid_mask for item in samples]),
            "task": [item.task for item in samples],
            "source": [item.source for item in samples],
            "episode_id": [item.episode_id for item in samples],
        }


def make_demo_manifest(tasks: Iterable[str] = ("T1", "T2"), demos_per_task: int = 5) -> Manifest:
    if demos_per_task < 1:
        raise ValueError("demos_per_task must be positive")
    refs = []
    for task in tasks:
        for index in range(1, demos_per_task + 1):
            refs.append(EpisodeRef(f"{task}_demo_{index:02d}", task, "demo", 64, success=True))
    return Manifest("joint25", ACTION_HORIZON, tuple(refs), tuple(ref.episode_id for ref in refs), "B-demo")
