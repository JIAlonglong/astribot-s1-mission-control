"""Fixed B/E/R schedules and analysis that preserves missing attempts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .rollout import RolloutResult


@dataclass(frozen=True)
class EvaluationSlot:
    attempt_id: str
    group: str
    task: str
    scene: int
    repeat: int
    seed: int


def make_schedule(tasks: tuple[str, ...] = ("T1", "T2"), scenes: int = 10, repeats: int = 3, seed: int = 42) -> list[EvaluationSlot]:
    if not tasks or scenes < 1 or repeats < 1:
        raise ValueError("tasks, scenes and repeats must be non-empty")
    blocks = [(task, scene, repeat) for task in tasks for scene in range(1, scenes + 1) for repeat in range(1, repeats + 1)]
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    slots = []
    groups = np.asarray(("B", "E", "R"))
    for block_index, (task, scene, repeat) in enumerate(blocks):
        block_seed = seed + block_index
        for group in rng.permutation(groups):
            group = str(group)
            attempt_id = f"{group}_{task}_s{scene:02d}_r{repeat}"
            slots.append(EvaluationSlot(attempt_id, group, task, scene, repeat, block_seed))
    return slots


def analyze_schedule(
    slots: list[EvaluationSlot],
    results: list[RolloutResult],
    *,
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, object]:
    expected = {slot.attempt_id: slot for slot in slots}
    observed = {result.attempt_id: result for result in results}
    unknown = sorted(set(observed) - set(expected))
    missing = sorted(set(expected) - set(observed))
    duplicates = sorted({result.attempt_id for result in results if sum(item.attempt_id == result.attempt_id for item in results) > 1})
    counts: dict[str, Counter[str]] = {group: Counter() for group in ("B", "E", "R")}
    for slot in slots:
        result = observed.get(slot.attempt_id)
        if result is None:
            counts[slot.group]["missing"] += 1
        elif result.intervention:
            counts[slot.group]["intervention"] += 1
        elif result.success:
            counts[slot.group]["success"] += 1
        else:
            counts[slot.group][result.status] += 1
    summary = {}
    for group, counter in counts.items():
        denominator = sum(counter.values())
        summary[group] = {
            "counts": dict(counter),
            "planned": denominator,
            "success_rate_including_missing": counter["success"] / denominator if denominator else 0.0,
        }
    bootstrap = _scene_cluster_bootstrap(
        slots,
        observed,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    return {
        "planned": len(slots),
        "observed": len(results),
        "missing": missing,
        "unknown": unknown,
        "duplicates": duplicates,
        "groups": summary,
        "scene_cluster_bootstrap": bootstrap,
    }


def _scene_cluster_bootstrap(
    slots: list[EvaluationSlot],
    observed: dict[str, RolloutResult],
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    if replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    groups = ("B", "E", "R")
    tasks = tuple(sorted({slot.task for slot in slots}))
    rng = np.random.default_rng(seed)
    task_group_rates = np.zeros((replicates, len(tasks), len(groups)), dtype=np.float64)
    for task_index, task in enumerate(tasks):
        task_slots = [slot for slot in slots if slot.task == task]
        scenes = tuple(sorted({slot.scene for slot in task_slots}))
        repeats = tuple(sorted({slot.repeat for slot in task_slots}))
        values = np.zeros((len(scenes), len(repeats), len(groups)), dtype=np.float64)
        scene_lookup = {scene: index for index, scene in enumerate(scenes)}
        repeat_lookup = {repeat: index for index, repeat in enumerate(repeats)}
        group_lookup = {group: index for index, group in enumerate(groups)}
        for slot in task_slots:
            result = observed.get(slot.attempt_id)
            success = result is not None and result.success and not result.intervention
            values[scene_lookup[slot.scene], repeat_lookup[slot.repeat], group_lookup[slot.group]] = float(success)
        sampled_scenes = rng.integers(0, len(scenes), size=(replicates, len(scenes)))
        task_group_rates[:, task_index, :] = values[sampled_scenes].mean(axis=(1, 2))

    macro_rates = task_group_rates.mean(axis=1)
    contrasts = {
        "R_minus_E": macro_rates[:, 2] - macro_rates[:, 1],
        "R_minus_B": macro_rates[:, 2] - macro_rates[:, 0],
        "E_minus_B": macro_rates[:, 1] - macro_rates[:, 0],
    }
    return {
        "method": "stratified_scene_cluster_bootstrap",
        "replicates": replicates,
        "seed": seed,
        "macro_success_rate_ci95": {
            group: np.percentile(macro_rates[:, index], [2.5, 97.5]).tolist()
            for index, group in enumerate(groups)
        },
        "macro_contrast_ci95": {
            name: np.percentile(samples, [2.5, 97.5]).tolist()
            for name, samples in contrasts.items()
        },
    }
