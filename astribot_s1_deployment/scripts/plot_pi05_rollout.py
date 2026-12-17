"""Render recorded camera frames and joint targets from an S1 rollout directory."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image


CAMERAS = (
    ("cam_high", "Head camera"),
    ("cam_left_wrist", "Left wrist"),
    ("cam_right_wrist", "Right wrist"),
)


def read(path):
    return json.loads(path.read_text())


def load_states(files, observation):
    rows = []
    for path in sorted(files):
        if "_discarded" in path.stem:
            continue
        data = read(path)
        state = data["request"]["state"] if observation else data["state"]
        rows.append((data["capture"]["wall_time"], state))
    return sorted(rows)


def plot_run(folder, output):
    observations = sorted(folder.glob("observation_[0-9][0-9][0-9][0-9].json"))
    chunks = sorted(folder.glob("chunk_[0-9][0-9][0-9][0-9].json"))
    if not observations or not chunks:
        raise SystemExit(f"No paired observation and prediction files in {folder}")
    first = read(observations[0])
    chunk = read(chunks[0])
    if chunk.get("action_space") != "absolute_joint25":
        raise SystemExit("This plot requires an absolute_joint25 rollout.")
    images = first["request"]["images"]
    commands = []
    command_path = folder / "sdk_commands.jsonl"
    if command_path.exists():
        for line in command_path.read_text().splitlines():
            try:
                commands.append(json.loads(line))
            except json.JSONDecodeError:
                # An in-progress recorder can expose a partial final JSONL row.
                continue

    fig = plt.figure(figsize=(12, 9), facecolor="#f7f9fc")
    grid = fig.add_gridspec(4, 3, left=0.09, right=0.96, top=0.83, bottom=0.085,
                            hspace=0.65, wspace=0.13, height_ratios=[1.3, 1, 1, 1])
    for column, (key, title) in enumerate(CAMERAS):
        ax = fig.add_subplot(grid[0, column])
        with Image.open(BytesIO(base64.b64decode(images[key]))) as image:
            ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    axes = []
    for row in range(1, 4):
        axes.append(fig.add_subplot(grid[row, :], sharex=axes[0] if axes else None))
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=0.20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    dimensions = [(10,), (18,), (14, 22)]
    labels = ["Left arm J4 (rad)", "Right arm J4 (rad)", "Gripper (0=open, 100=closed)"]
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label, fontsize=9)

    if commands:
        title = "S1 rollout · joint trajectory"
        moments = np.array([item["monotonic_time"] for item in commands])
        targets = np.array([item["target"] for item in commands])
        wall_origin = commands[0]["wall_time"]
        capture = load_states(folder.glob("observation_*.json"), observation=True)
        feedback = load_states(folder.glob("feedback_*.json"), observation=False)
        for ax, indices in zip(axes, dimensions):
            for index, color in zip(indices, ("#2166ac", "#b54c21")):
                side = {14: "Left", 22: "Right"}.get(index)
                suffix = f" · {side}" if side else ""
                ax.plot(moments - moments[0], targets[:, index], color=color,
                        label="SDK target" + suffix)
                for rows, marker, name in ((capture, "o", "Observation state"),
                                            (feedback, "x", "Measured feedback")):
                    ax.scatter([stamp - wall_origin for stamp, _ in rows],
                               [state[index] for _, state in rows], marker=marker,
                               facecolors="none" if marker == "o" else color,
                               edgecolors=color if marker == "o" else None,
                               s=18, label=name + suffix)
            ax.legend(loc="upper left", ncol=3, fontsize=7)
        axes[-1].set_xlabel("Time from first SDK command (s)")
        subtitle = f"{chunk['prompt']}   |   {len(commands):,} SDK targets   |   camera frames at first observation"
    else:
        dry_run = chunk["execution"].get("mode") == "dry-run"
        title = "π0.5 dry-run prediction" if dry_run else "π0.5 action prediction"
        actions = np.asarray(chunk["actions"])
        state = first["request"]["state"]
        steps = np.arange(1, len(actions) + 1)
        skip = chunk["execution"].get("rtc_prefix_skipped", 0)
        count = chunk["execution"]["steps"]
        for ax, indices in zip(axes, dimensions):
            ax.axvspan(skip + 0.5, skip + count + 0.5, facecolor="#dce9f8", alpha=0.75,
                       label="Dry-run prefix" if dry_run else "Selected prefix")
            for index, color in zip(indices, ("#2166ac", "#b54c21")):
                side = {14: "Left", 22: "Right"}.get(index)
                suffix = f" · {side}" if side else ""
                ax.plot(steps, actions[:, index], color=color, label="Predicted" + suffix)
                ax.scatter([0], [state[index]], color=color, marker="x", label="Measured input" + suffix)
            ax.legend(loc="best", ncol=3, fontsize=7)
        axes[-1].set_xlabel("Prediction step")
        sdk_status = "0 SDK commands" if dry_run else "SDK command log unavailable"
        subtitle = f"{chunk['prompt']}   |   {len(actions)} predicted steps   |   {sdk_status}"

    fig.text(0.09, 0.95, title, fontsize=22, weight="bold", color="#16283b")
    fig.text(0.09, 0.905, subtitle, fontsize=10, color="#46586c")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.run / "rollout" if (args.run / "rollout").is_dir() else args.run
    output = args.output or args.run / "trajectory.png"
    plot_run(folder, output)
    print(output.resolve())


if __name__ == "__main__":
    main()
