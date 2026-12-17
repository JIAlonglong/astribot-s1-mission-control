"""Align saved S1 camera observations, policy predictions and SDK records."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from plot_pi05_rollout import CAMERAS, read
from s1_rollout_runtime import make_plan
from s1_tcp import SDK_ROOT, S1TCP


GRIPPERS = [14, 22]


def tcp_xyz(kinematics, states):
    return kinematics.poses(states)[..., 1:, :3, 3]


def range_by_arm(values):
    return np.stack((values.min(axis=0), values.max(axis=0)), axis=-1).tolist()


def load_alignment(run, kinematics):
    rollout = run / "rollout" if (run / "rollout").is_dir() else run
    parameters = read(rollout / "run.json")["parameters"]
    # Legacy runs predating gripper_rate used robot_rollout's hardcoded 40 units/s.
    gripper_rate = float(parameters.get("gripper_rate", 40.0))
    arm_rate = float(parameters.get("arm_rate", 0.8))
    chassis_rate = float(parameters.get("chassis_rate", 0.1))
    command_path = rollout / "sdk_commands.jsonl"
    if not command_path.exists():
        raise ValueError(f"No SDK command log in {rollout}. Use view.sh report for a dry-run.")
    with command_path.open() as stream:
        commands = [json.loads(line) for line in stream]
    if not commands:
        raise ValueError(f"No SDK commands in {command_path}.")
    wall_origin = commands[0]["wall_time"]
    monotonic_origin = commands[0]["monotonic_time"]
    elapsed = np.array([row["monotonic_time"] - monotonic_origin for row in commands])
    sdk = np.array([row["target"] for row in commands])
    chunk_indices = np.array([row["chunk"] for row in commands], dtype=object)
    replay_path = run / "target-prompt-replay.json"
    replays = {row["chunk"]: row for row in read(replay_path)} if replay_path.exists() else {}
    observations = []
    records = []
    planned = []
    feedback = []
    sdk_xyz = tcp_xyz(kinematics, sdk)
    observation_paths = sorted(rollout.glob("observation_[0-9][0-9][0-9][0-9].json"))
    if not observation_paths:
        raise ValueError(f"No numbered observations in {rollout}.")
    for path in observation_paths:
        index = int(path.stem.rsplit("_", 1)[1])
        chunk_path = rollout / f"chunk_{index:04d}.json"
        if not chunk_path.exists():
            continue  # An interrupt can land after the observation is saved.
        chunk = read(chunk_path)
        if chunk["action_space"] != "absolute_joint25":
            raise ValueError(f"Expected absolute_joint25 in {chunk_path}.")
        observation = read(path)
        observation_time = observation["capture"]["wall_time"] - wall_origin
        observations.append((observation_time, observation))
        execution = chunk["execution"]
        skip = execution["rtc_prefix_skipped"]
        actions = np.asarray(chunk["actions"])
        selected = slice(skip, skip + execution["steps"])
        row = {
            "chunk": index + 1, "observation_s": observation_time,
            "camera_local_receipt_s": {
                key: observation_time - observation["capture"]["streams"][key]["age_s"]
                for key, _ in CAMERAS
            },
            "camera_source_stamp_s": {
                key: observation["capture"]["streams"][key]["stamp"] for key, _ in CAMERAS
            },
            "policy_state_s": observation["capture"].get("sdk_state_wall_time",
                                                         observation_time + wall_origin) - wall_origin,
            "selected_prediction_steps_one_based": [skip + 1, selected.stop],
            "prediction_status": execution["status"],
            "predicted_gripper_range_sdk": range_by_arm(actions[selected][:, GRIPPERS]),
        }
        indices = np.flatnonzero(chunk_indices == index)
        if len(indices):
            first, last = int(indices[0]), int(indices[-1])
            start = sdk[max(first - 1, 0)]
            points, ends = make_plan(
                start,
                actions[selected],
                "joint25",
                parameters["fps"],
                parameters["speed"],
                arm_rate=arm_rate,
                chassis_rate=chassis_rate,
                gripper_rate=gripper_rate,
            )
            planned.append((elapsed[first] + np.r_[0, ends], np.vstack((start, points))))
            row.update(sdk_commands=len(indices), sdk_interval_s=elapsed[[first, last]].tolist(),
                       sdk_gripper_range=range_by_arm(sdk[indices][:, GRIPPERS]),
                       sdk_tcp_displacement_cm=((sdk_xyz[last] - sdk_xyz[first]) * 100).tolist(),
                       sdk_last_gripper=sdk[last, GRIPPERS].tolist(),
                       plan_duration_s=float(ends[-1]))
        else:
            row["sdk_commands"] = 0
        feedback_path = rollout / f"feedback_{index:04d}.json"
        if feedback_path.exists():
            measured = read(feedback_path)
            seconds = measured["capture"]["wall_time"] - wall_origin
            state = np.asarray(measured["state"])
            feedback.append((seconds, state))
            row.update(feedback_s=seconds, feedback_gripper_sdk=state[GRIPPERS].tolist(),
                       feedback_tracking_errors=measured["tracking_errors"])
        replay = replays.get(index)
        if replay:
            variants = {label: np.asarray(result["actions"])[selected]
                        for label, result in replay["predictions"].items()}
            original = tcp_xyz(kinematics, variants["original"])
            row["prompt_replay"] = {
                label: {
                    "right_gripper_max_sdk": float(variant[:, 22].max()),
                    "max_tcp_change_from_original_cm": (
                        np.linalg.norm(tcp_xyz(kinematics, variant) - original, axis=-1).max(axis=0) * 100
                    ).tolist(),
                }
                for label, variant in variants.items()
            }
            row["original_replay_max_abs_error"] = replay["original_max_abs_error"]
        records.append(row)

    summary = {"joint_model": str(kinematics.model_path), "time_origin_sdk_wall_s": wall_origin,
               "sdk_commands_total": len(sdk), "chunks": records}
    reference = run / "alternate-cartesian-observation.json"
    if reference.exists():
        observation = read(reference)
        measured = np.asarray(observation["state"])[[9, 10, 11, 19, 20, 21]].reshape(2, 3)
        estimated = tcp_xyz(kinematics, observation["capture"]["joint_state"])
        summary["tcp_validation_error_mm"] = (np.linalg.norm(estimated - measured, axis=1) * 1000).tolist()
    measured_stream = None
    measured_path = rollout / "measured_states.jsonl"
    if measured_path.is_file():
        rows = []
        for line in measured_path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if rows:
            m_elapsed = np.array([row["monotonic_time"] - monotonic_origin for row in rows])
            m_states = np.array([row["state"] for row in rows], dtype=float)
            measured_stream = (m_elapsed, m_states, tcp_xyz(kinematics, m_states))
            summary["measured_samples_total"] = len(rows)
    return summary, observations, planned, (elapsed, sdk, sdk_xyz), feedback, measured_stream


def render(path, summary, observations, planned, sdk, feedback, kinematics, annotations, measured_stream=None):
    elapsed, targets, sdk_xyz = sdk
    max_cols = 8
    if len(observations) > max_cols:
        pick = np.linspace(0, len(observations) - 1, max_cols, dtype=int)
        shown = [(int(i), observations[int(i)]) for i in pick]
    else:
        shown = list(enumerate(observations))
    figure = plt.figure(figsize=(17, 11), constrained_layout=True)
    grid = figure.add_gridspec(6, len(shown), height_ratios=[1, 1, 1, 1, 1, 1])
    for column, (obs_index, (seconds, observation)) in enumerate(shown):
        for row, (key, title) in enumerate(CAMERAS):
            axis = figure.add_subplot(grid[row, column])
            with Image.open(BytesIO(base64.b64decode(observation["request"]["images"][key]))) as image:
                axis.imshow(image)
            axis.set_title(f"{title} · {seconds:+.2f} s" if row == 0 else title, fontsize=9)
            axis.axis("off")
            for mark in annotations.get(str(obs_index + 1), {}).get(key, []):
                left, top, right, bottom = mark["xyxy"]
                axis.add_patch(Rectangle((left, top), right - left, bottom - top,
                                         fill=False, color=mark["color"], linewidth=1.1))

    joint_axes = [figure.add_subplot(grid[row, :]) for row in range(3, 6)]
    dimensions = (("Left gripper", "Right gripper"), ("X", "Y", "Z"), ("X", "Y", "Z"))
    colors = ("#286ca7", "#cc5d20", "#24876c")
    measured_times = [seconds for seconds, _ in feedback]
    measured = np.asarray([state for _, state in feedback])
    measured_xyz = tcp_xyz(kinematics, measured) if len(measured) else None
    world_start = sdk_xyz[0]
    for index, axis in enumerate(joint_axes):
        kind = index - 1
        traced = targets[:, GRIPPERS] if index == 0 else (sdk_xyz[:, kind] - world_start[kind]) * 100
        samples = None if not len(measured) else (
            measured[:, GRIPPERS] if index == 0 else (measured_xyz[:, kind] - world_start[kind]) * 100)
        for column, label in enumerate(dimensions[index]):
            color = colors[column]
            axis.plot(elapsed, traced[:, column], color=color, label=label, linewidth=1.2)
            if measured_stream is not None:
                m_elapsed, m_states, m_xyz = measured_stream
                m_traced = m_states[:, GRIPPERS] if index == 0 else (m_xyz[:, kind] - world_start[kind]) * 100
                axis.plot(m_elapsed, m_traced[:, column], color=color, linestyle=":", linewidth=1.1, alpha=0.85)
            for times, selected in planned:
                offline = selected[:, GRIPPERS] if index == 0 else (
                    (tcp_xyz(kinematics, selected)[:, kind] - world_start[kind]) * 100)
                axis.plot(times, offline[:, column], color=color, linestyle="--", linewidth=1, alpha=0.65)
            if samples is not None:
                axis.scatter(measured_times, samples[:, column], color=color, marker="x", zorder=3)
        for context in summary["chunks"]:
            axis.axvline(context["observation_s"], color="0.5", linewidth=0.65, alpha=0.5)
            if context["sdk_commands"]:
                axis.axvline(context["sdk_interval_s"][0], color="0.2", linewidth=0.75, alpha=0.65)
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left", ncol=3, fontsize=8)
    joint_axes[0].set_ylabel("Gripper (0=open, 100=closed)")
    joint_axes[1].set_ylabel("Left TCP Δ (cm)")
    joint_axes[2].set_ylabel("Right TCP Δ (cm)")
    joint_axes[-1].set_xlabel("Seconds since first SDK record")
    figure.suptitle("S1 joint25 rollout · actual SDK targets (solid), planned selected prefix (dashed), "
                   "measured feedback (×)", fontsize=15)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    model = S1TCP(Path(os.environ.get("PI05_SDK_ROOT", SDK_ROOT)))
    try:
        summary, observations, planned, sdk, feedback, measured_stream = load_alignment(args.run, model)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    annotations_path = args.run / "wrist-landmarks.json"
    annotations = read(annotations_path) if annotations_path.exists() else {}
    render(args.run / "rollout-alignment.png", summary, observations, planned, sdk, feedback, model, annotations, measured_stream)
    (args.run / "rollout-alignment.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(args.run / "rollout-alignment.png")
    print(args.run / "rollout-alignment.json")


if __name__ == "__main__":
    main()
