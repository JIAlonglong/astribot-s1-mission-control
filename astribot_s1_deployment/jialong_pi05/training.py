"""Small joint-offset trainer for end-to-end software workflow verification."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ACTION_DIM, ACTION_HORIZON
from .dataset import EpisodeSampler, SyntheticDataset
from .transforms import masked_mse


@dataclass
class TaskDeltaModel:
    tasks: tuple[str, ...]
    deltas: np.ndarray

    @classmethod
    def empty(cls, tasks: tuple[str, ...]) -> "TaskDeltaModel":
        return cls(tasks, np.zeros((len(tasks), ACTION_DIM), dtype=np.float32))

    def delta_for(self, task: str) -> np.ndarray:
        return self.deltas[self.tasks.index(task)].copy()

    @classmethod
    def load(cls, path: str | Path) -> "TaskDeltaModel":
        with np.load(path, allow_pickle=False) as archive:
            tasks = tuple(str(item) for item in archive["tasks"].tolist())
            deltas = np.asarray(archive["deltas"], dtype=np.float32)
        if deltas.shape != (len(tasks), ACTION_DIM) or not np.isfinite(deltas).all():
            raise ValueError("checkpoint task deltas do not match the joint25 contract")
        return cls(tasks, deltas)

    def policy(self):
        origins: dict[str, np.ndarray] = {}

        def predict(task: str, state: np.ndarray, _chunk: int) -> np.ndarray:
            if task not in origins:
                origins[task] = state.copy()
            goal = origins[task] + self.delta_for(task)
            fractions = np.linspace(0.25, 1.0, ACTION_HORIZON, dtype=np.float64)[:, None]
            return state[None, :] + fractions * (goal[None, :] - state[None, :])

        return predict

    def save(self, path: Path, metadata: dict[str, object]) -> dict[str, object]:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as file:
            np.savez(file, tasks=np.asarray(self.tasks), deltas=self.deltas)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record = {**metadata, "weights": str(path), "weights_sha256": digest}
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        return record


@dataclass(frozen=True)
class TrainingResult:
    model: TaskDeltaModel
    updates: int
    initial_loss: float
    final_loss: float
    samples: int
    source_counts: dict[str, int]


def train_stage(
    dataset: SyntheticDataset,
    *,
    steps: int,
    seed: int,
    learning_rate: float,
    source_quota: dict[str, float] | None = None,
    initial_model: TaskDeltaModel | None = None,
    batch_size: int = 4,
) -> TrainingResult:
    if steps < 1 or learning_rate <= 0 or batch_size < 1:
        raise ValueError("steps, learning_rate and batch_size must be positive")
    tasks = tuple(sorted({episode.task for episode in dataset.manifest.episodes}))
    model = TaskDeltaModel.empty(tasks) if initial_model is None else TaskDeltaModel(tasks, initial_model.deltas.copy())
    sampler = EpisodeSampler(dataset, seed=seed)
    initial_loss = None
    final_loss = 0.0
    for update_index in range(steps):
        batch = sampler.batch(batch_size, source_quota)
        states = np.asarray(batch["state"], dtype=np.float32)
        actions = np.asarray(batch["actions"], dtype=np.float32)
        mask = np.asarray(batch["action_valid_mask"], dtype=bool)
        prediction = np.empty_like(actions)
        residual_targets = actions - states[:, None, :]
        for index, task in enumerate(batch["task"]):
            delta = model.delta_for(task)
            prediction[index] = states[index] + delta
        final_loss = masked_mse(prediction, actions, mask)
        if initial_loss is None:
            initial_loss = final_loss
        for task in tasks:
            indices = [index for index, label in enumerate(batch["task"]) if label == task]
            if not indices:
                continue
            task_targets = residual_targets[indices]
            task_mask = mask[indices]
            row = tasks.index(task)
            target_vector = (task_targets * task_mask).sum(axis=(0, 1))
            target_count = np.maximum(task_mask.sum(axis=(0, 1)), 1)
            gradient_vector = 2.0 * (model.deltas[row] - target_vector / target_count)
            model.deltas[row] -= learning_rate * gradient_vector.astype(np.float32)
        if update_index == steps - 1:
            for index, task in enumerate(batch["task"]):
                prediction[index] = states[index] + model.delta_for(task)
            final_loss = masked_mse(prediction, actions, mask)
    return TrainingResult(
        model=model,
        updates=steps,
        initial_loss=float(initial_loss or 0.0),
        final_loss=float(final_loss),
        samples=int(sampler.stats["samples"]),
        source_counts={key[len("source:"):]: value for key, value in sampler.stats.items() if key.startswith("source:")},
    )
