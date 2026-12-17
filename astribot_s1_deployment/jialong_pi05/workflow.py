"""Run the complete B/E/R data, training and SDK-simulator workflow."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import ACTION_HORIZON
from .contracts import EpisodeRef, Manifest
from .dataset import EpisodeData, SyntheticDataset, make_demo_manifest
from .evaluation import analyze_schedule, make_schedule
from .rollout import run_rollout
from .sdk import AstribotSDK
from .simulator import SimulatorSession
from .training import TaskDeltaModel, train_stage


def _save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_workflow(sdk_root: str | Path, output_dir: str | Path, seed: int = 42) -> dict[str, object]:
    sdk_root = Path(sdk_root).resolve()
    output_dir = Path(output_dir).resolve()
    manifests = output_dir / "manifests"
    checkpoint_dir = output_dir / "checkpoints"
    rollout_dir = output_dir / "rollouts"
    manifest = make_demo_manifest()
    manifest.save(manifests / "B.json")
    demo_data = SyntheticDataset.create(manifest, seed=seed)

    b_result = train_stage(demo_data, steps=1000, seed=seed, learning_rate=0.08)
    b_record = b_result.model.save(checkpoint_dir / "B.npz", {
        "group": "B",
        "optimizer_updates": b_result.updates,
        "optimizer_state": "fresh_sgd_no_momentum",
        "dataset_manifest": str(manifests / "B.json"),
        "samples": b_result.samples,
        "source_counts": b_result.source_counts,
        "initial_loss": b_result.initial_loss,
        "final_loss": b_result.final_loss,
        "simulated_model": "task-conditioned 25D joint-offset linear policy",
    })
    b_model = TaskDeltaModel.load(checkpoint_dir / "B.npz")
    _save_json(output_dir / "training" / "B.json", b_record)

    collection_results = []
    success_refs = []
    success_episodes = {}
    tasks = tuple(sorted({episode.task for episode in manifest.episodes}))
    collection_order = [(task, attempt) for task in tasks for attempt in range(1, 51)]
    sdk = None
    session_started = time.monotonic()
    with SimulatorSession(sdk_root, Path(__file__).resolve().parents[1], output_dir):
        sdk = AstribotSDK(sdk_root, frequency=30.0)
        try:
            for index, (task, attempt) in enumerate(collection_order, start=1):
                result = run_rollout(
                    attempt_id="B_collect_{}_{}".format(task, attempt),
                    task=task,
                    seed=seed + 10000 + index,
                    sdk=sdk,
                    policy=b_model.policy(),
                    goal_offset=b_model.delta_for(task),
                    max_chunks=8,
                    execute_steps=ACTION_HORIZON,
                    fps=30,
                    timeout_s=60,
                    success_tolerance=0.001,
                )
                result.save(rollout_dir / "collection" / (result.attempt_id + ".json"))
                collection_results.append(result)
                if result.success and len(result.records) >= ACTION_HORIZON:
                    episode_id = "{}_success_{:03d}".format(task, attempt)
                    episode_ref = EpisodeRef(
                        episode_id=episode_id,
                        task=task,
                        source="autonomous_success",
                        frames=ACTION_HORIZON,
                        fps=30.0,
                        success=True,
                    )
                    episode = EpisodeData(
                        ref=episode_ref,
                        state=np.asarray(
                            [record.measured_state for record in result.records[:ACTION_HORIZON]],
                            dtype=np.float32,
                        ),
                        actions=np.asarray(
                            [record.command for record in result.records[:ACTION_HORIZON]],
                            dtype=np.float32,
                        ),
                    )
                    episode.validate()
                    success_refs.append(episode_ref)
                    success_episodes[episode_id] = episode

            success_manifest = Manifest(
                action_space=manifest.action_space,
                horizon=manifest.horizon,
                datasets=manifest.datasets + tuple(success_refs),
                allowlist=tuple(manifest.allowlist) + tuple(item.episode_id for item in success_refs),
                manifest_id="R-demo-plus-success",
            )
            success_manifest.save(manifests / "R.json")
            r_episodes = dict(demo_data.episodes)
            r_episodes.update(success_episodes)
            success_data = SyntheticDataset(success_manifest, r_episodes)
            e_result = train_stage(
                demo_data,
                steps=500,
                seed=seed,
                learning_rate=0.08,
                initial_model=b_model,
            )
            r_result = train_stage(
                success_data,
                steps=500,
                seed=seed,
                learning_rate=0.08,
                source_quota={"demo": 0.5, "autonomous_success": 0.5},
                initial_model=b_model,
            )
            e_record = e_result.model.save(checkpoint_dir / "E.npz", {
                "group": "E",
                "optimizer_updates": e_result.updates,
                "optimizer_state": "reset_from_B_fresh_sgd_no_momentum",
                "parent_checkpoint_sha256": b_record["weights_sha256"],
                "dataset_manifest": str(manifests / "B.json"),
                "samples": e_result.samples,
                "source_counts": e_result.source_counts,
                "initial_loss": e_result.initial_loss,
                "final_loss": e_result.final_loss,
                "simulated_model": "task-conditioned 25D joint-offset linear policy",
            })
            r_record = r_result.model.save(checkpoint_dir / "R.npz", {
                "group": "R",
                "optimizer_updates": r_result.updates,
                "optimizer_state": "reset_from_B_fresh_sgd_no_momentum",
                "parent_checkpoint_sha256": b_record["weights_sha256"],
                "dataset_manifest": str(manifests / "R.json"),
                "samples": r_result.samples,
                "source_counts": r_result.source_counts,
                "initial_loss": r_result.initial_loss,
                "final_loss": r_result.final_loss,
                "simulated_model": "task-conditioned 25D joint-offset linear policy",
            })
            _save_json(output_dir / "training" / "E.json", e_record)
            _save_json(output_dir / "training" / "R.json", r_record)

            models = {
                "B": TaskDeltaModel.load(checkpoint_dir / "B.npz"),
                "E": TaskDeltaModel.load(checkpoint_dir / "E.npz"),
                "R": TaskDeltaModel.load(checkpoint_dir / "R.npz"),
            }
            schedule = make_schedule(tasks=tasks, scenes=10, repeats=3, seed=seed + 20000)
            _save_json(output_dir / "evaluation_schedule.json", [asdict(slot) for slot in schedule])
            evaluation_results = []
            for slot in schedule:
                model = models[slot.group]
                result = run_rollout(
                    attempt_id=slot.attempt_id,
                    task=slot.task,
                    seed=slot.seed,
                    sdk=sdk,
                    policy=model.policy(),
                    goal_offset=model.delta_for(slot.task),
                    max_chunks=8,
                    execute_steps=8,
                    fps=30,
                    timeout_s=60,
                    success_tolerance=0.012,
                )
                result.save(rollout_dir / "evaluation" / (result.attempt_id + ".json"))
                evaluation_results.append(result)
            evaluation = analyze_schedule(schedule, evaluation_results)
            _save_json(output_dir / "evaluation_summary.json", evaluation)

            collection_summary = {
                "planned": len(collection_order),
                "observed": len(collection_results),
                "success": sum(result.success for result in collection_results),
                "timeouts": sum(result.status == "timeout" for result in collection_results),
                "source_episodes_accepted_for_R": len(success_refs),
            }
            _save_json(output_dir / "collection_summary.json", collection_summary)
            workflow = {
                "status": "completed",
                "sdk_backend": "Astribot Python SDK over isolated local ROS1 + vendor MuJoCo",
                "ros_master_uri": "http://127.0.0.1:11327",
                "robot_motion": "simulated only",
                "camera_policy_inference": "not run; vendor simulator stream is not connected to PI0.5",
                "training_backend": "numpy task-conditioned policy contract check, not PI0.5 training",
                "training_updates": {"B": b_result.updates, "E": e_result.updates, "R": r_result.updates},
                "collection": collection_summary,
                "evaluation": evaluation,
                "simulator_wall_time_s": time.monotonic() - session_started,
                "sdk_command_count": sdk.command_count,
            }
            _save_json(output_dir / "workflow_summary.json", workflow)
            return workflow
        finally:
            if sdk is not None:
                sdk.close()
