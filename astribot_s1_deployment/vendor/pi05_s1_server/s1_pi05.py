"""Local S1 joint25 LeRobot mixture for the openpi π0.5 PyTorch trainer."""

from __future__ import annotations

import bisect
import dataclasses
import json
import logging
import os
from pathlib import Path

import einops
import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import (
    check_delta_timestamps,
    check_timestamps_sync,
    get_delta_indices,
    get_episode_data_index,
)

from openpi.models.pi0_config import Pi0Config
from openpi.training import config as cfg
from openpi.training import data_loader
from openpi import transforms

from s1_action import DELTA_MASK, GRIPPER_INDICES, absolute_actions, relative_actions

MANIFEST = Path(os.environ.get("S1_MANIFEST", Path(__file__).with_name("s1_manifest.json")))
ASSETS = Path(__file__).parent / "assets"
REPO_ID = os.environ.get("S1_REPO_ID", "local_s1_joint25")
CONFIG_NAME = os.environ.get("S1_CONFIG_NAME", "pi05_s1_joint25")
ACTION_HORIZON = 32


class _KnownLeRobotV20WarningFilter(logging.Filter):
    """Hide the already validated v2.0 stats compatibility notice only."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING:
            return True
        message = record.getMessage()
        return not (
            "The dataset you requested (" in message
            and "global\nstats instead of per-episode stats" in message
        )


logging.getLogger().addFilter(_KnownLeRobotV20WarningFilter())


def server_path(path: str | Path) -> str:
    path = str(path)
    mapped_root = os.environ.get("S1_KPFS_ROOT")
    if mapped_root and (path == "/kpfs-intern" or path.startswith("/kpfs-intern/")):
        return str(Path(mapped_root) / path.removeprefix("/kpfs-intern/").removeprefix("/kpfs-intern"))
    return path


def load_manifest(path: Path = MANIFEST) -> dict:
    data = json.loads(path.read_text())
    if not data["datasets"]:
        raise ValueError("S1 manifest has no datasets")
    if data.get("action_space") != "joint25":
        raise ValueError("S1 manifest must be regenerated for joint25 data")
    if data.get("eligible_anchors_32") is None:
        raise ValueError("S1 manifest must include complete 32-frame anchor counts")
    for entry in data["datasets"]:
        entry["path"] = server_path(entry["path"])
    return data


class S1LeRobotDataset(LeRobotDataset):
    """LeRobot 2.0 reader with support for S1's two task indices per frame."""

    def __init__(self, repo_id, *, root, video_backend, delta_timestamps, tolerance_s=1e-4):
        # S1 inputs are local, complete v2 datasets. Keep LeRobot's timestamp
        # validation, but read the Arrow columns in bulk instead of creating a
        # separate torch Tensor for every row in a whole subset.
        super(LeRobotDataset, self).__init__()
        self.repo_id = repo_id
        self.root = Path(root)
        self.image_transforms = None
        self.delta_timestamps = delta_timestamps
        self.episodes = None
        self.tolerance_s = tolerance_s
        self.revision = "v2.1"
        self.video_backend = video_backend
        self.delta_indices = None
        self.image_writer = None
        self.episode_buffer = None
        self.meta = LeRobotDatasetMetadata(self.repo_id, self.root, self.revision)
        # The manifest's deep check verified the episode files. Rechecking every
        # Parquet and all three videos in every worker causes millions of remote
        # metadata requests; missing files still fail when actually read.
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_data_index(self.meta.episodes, self.episodes)
        timestamps = self.hf_dataset.data.column("timestamp").combine_chunks().to_numpy()
        episode_indices = self.hf_dataset.data.column("episode_index").combine_chunks().to_numpy()
        index = {k: value.numpy() for k, value in self.episode_data_index.items()}
        check_timestamps_sync(timestamps, episode_indices, index, self.fps, self.tolerance_s)
        if self.delta_timestamps is not None:
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        ep_idx = int(item["episode_index"].item())
        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding, **query_result}
        if self.meta.video_keys:
            current_ts = float(item["timestamp"].item())
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            item.update(self._query_videos(query_timestamps, ep_idx))
        task_ids = np.asarray(item["task_index"]).reshape(-1)
        task_id = int(task_ids[0])  # whole-episode instruction; the second id is a subtask
        if task_id not in self.meta.tasks:
            raise ValueError(f"Unknown task {task_id} in {self.root}")
        item["task"] = self.meta.tasks[task_id]
        return item


class S1Mixture(torch.utils.data.Dataset):
    def __init__(self, manifest: dict, horizon: int, backend: str = "pyav"):
        self.entries = manifest["datasets"]
        self.datasets = {}
        self.ends = []
        self.episode_ends = []
        self.episode_starts = []
        self.horizon = horizon
        self.backend = backend
        total = 0
        for entry in self.entries:
            episode_ends = []
            episode_starts = []
            frame_start = 0
            valid_count = 0
            with (Path(entry["path"]) / "meta/episodes.jsonl").open() as file:
                for line in file:
                    episode_length = int(json.loads(line)["length"])
                    valid = max(0, episode_length - horizon + 1)
                    if valid:
                        valid_count += valid
                        episode_ends.append(valid_count)
                        episode_starts.append(frame_start)
                    frame_start += episode_length
            if frame_start != entry["frames"] or valid_count == 0:
                raise ValueError(f"Invalid episode lengths for {entry['path']}")
            self.episode_ends.append(episode_ends)
            self.episode_starts.append(episode_starts)
            total += valid_count
            self.ends.append(total)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        dataset_index = bisect.bisect_right(self.ends, index)
        start = 0 if dataset_index == 0 else self.ends[dataset_index - 1]
        entry = self.entries[dataset_index]
        if dataset_index not in self.datasets:
            root = Path(entry["path"])
            action_key = entry["action_key"]
            self.datasets[dataset_index] = S1LeRobotDataset(
                f"local/{root.name}", root=root, video_backend=self.backend,
                delta_timestamps={action_key: [t / entry["fps"] for t in range(self.horizon)]},
            )
        dataset = self.datasets[dataset_index]
        if len(dataset) != entry["frames"]:
            raise ValueError(f"Frame count changed after manifest creation: {entry['path']}")
        local_index = index - start
        episode_index = bisect.bisect_right(self.episode_ends[dataset_index], local_index)
        episode_start = 0 if episode_index == 0 else self.episode_ends[dataset_index][episode_index - 1]
        frame_index = self.episode_starts[dataset_index][episode_index] + local_index - episode_start
        row = dataset[frame_index]
        return {
            "images": {
                "cam_high": row[entry["image_keys"][0]],
                "cam_left_wrist": row[entry["image_keys"][1]],
                "cam_right_wrist": row[entry["image_keys"][2]],
            },
            "state": row[entry["state_key"]],
            "actions": row[entry["action_key"]],
            "prompt": row["task"],
        }


@dataclasses.dataclass(frozen=True)
class S1Inputs:
    def __call__(self, data):
        def image(value):
            arr = np.asarray(value)
            if arr.ndim != 3 or arr.shape[0] != 3:
                raise ValueError(f"Expected CHW camera image, got {arr.shape}")
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            return einops.rearrange(arr, "c h w -> h w c")

        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (25,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid S1 state: {state.shape}")
        cameras = data["images"]
        result = {
            "image": {
                "base_0_rgb": image(cameras["cam_high"]),
                "left_wrist_0_rgb": image(cameras["cam_left_wrist"]),
                "right_wrist_0_rgb": image(cameras["cam_right_wrist"]),
            },
            "image_mask": {k: np.True_ for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")},
            "state": state, "prompt": data["prompt"],
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != 25 or not np.isfinite(actions).all():
                raise ValueError(f"Invalid S1 actions: {actions.shape}")
            result["actions"] = relative_actions(state, actions)
        return result


@dataclasses.dataclass(frozen=True)
class S1Outputs:
    def __call__(self, data):
        return {"actions": absolute_actions(data["state"], data["actions"])}


@dataclasses.dataclass(frozen=True)
class S1DataConfig(cfg.DataConfigFactory):
    repo_id: str = REPO_ID
    manifest_path: str = str(MANIFEST)

    def create(self, assets_dirs: Path, model_config):
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            dataset_root=self.manifest_path,
            video_backend="pyav",
            data_transforms=transforms.Group(inputs=[S1Inputs()], outputs=[S1Outputs()]),
            model_transforms=cfg.ModelTransformFactory()(model_config),
            use_quantile_norm=True,
        )


def make_config(exp_name: str, *, steps: int = 30000, batch_size: int = 32, workers: int = 1,
                save_interval: int = 5000, wandb: bool = False, resume: bool = False) -> cfg.TrainConfig:
    return cfg.TrainConfig(
        name=CONFIG_NAME, exp_name=exp_name,
        model=Pi0Config(pi05=True, action_dim=32, action_horizon=ACTION_HORIZON, pytorch_compile_mode=None),
        data=S1DataConfig(),
        assets_base_dir=str(ASSETS),
        checkpoint_base_dir=os.environ.get("PI05_CHECKPOINT_BASE_DIR", str(Path(__file__).parent / "checkpoints")),
        pytorch_weight_path=os.environ.get("PI05_WEIGHTS_DIR", server_path(
            "/kpfs-intern/henleysu/Q4DIT/experiments/flowwam_pi05_modality/01_pi05_base/pytorch"
        )),
        batch_size=batch_size, num_workers=workers, num_train_steps=steps, save_interval=save_interval,
        log_interval=10, wandb_enabled=wandb, resume=resume,
    )


def install_loader_hook():
    original = data_loader.create_torch_dataset

    def create_torch_dataset(data_config, action_horizon, model_config):
        if data_config.repo_id == REPO_ID:
            return S1Mixture(load_manifest(Path(data_config.dataset_root)), action_horizon,
                             data_config.video_backend or "pyav")
        return original(data_config, action_horizon, model_config)

    data_loader.create_torch_dataset = create_torch_dataset


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "smoke-ddp", "train"])
    parser.add_argument("--exp-name", default="s1_mixture")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    install_loader_hook()
    config = make_config(args.exp_name, steps=args.steps, batch_size=args.batch_size,
                         workers=args.workers, save_interval=args.save_interval,
                         wandb=args.wandb, resume=args.resume)
    if args.command == "smoke":
        import pyarrow.parquet as pq

        loader = data_loader.create_data_loader(config, framework="pytorch", num_batches=1)
        obs, actions = next(iter(loader))
        assert torch.isfinite(obs.state).all() and torch.isfinite(actions).all()
        assert actions.shape[1:] == (ACTION_HORIZON, 32)
        print("S1 batch", obs.state.shape, actions.shape, {k: v.shape for k, v in obs.images.items()})
        manifest = load_manifest()
        mixture = S1Mixture(manifest, config.model.action_horizon)
        stats = config.data.create(config.assets_dirs, config.model).norm_stats
        assert stats is not None and len(stats["actions"].q01) == 32
        for source in sorted({entry["source"] for entry in manifest["datasets"]}):
            index = next(i for i, entry in enumerate(manifest["datasets"] ) if entry["source"] == source)
            offset = 0 if index == 0 else mixture.ends[index - 1]
            row = mixture[offset]
            assert isinstance(row["prompt"], str) and row["prompt"].strip()
            assert np.asarray(row["state"]).shape == (25,)
            assert np.asarray(row["actions"]).shape == (config.model.action_horizon, 25)
            entry = manifest["datasets"][index]
            root = Path(entry["path"])
            info = json.loads((root / "meta/info.json").read_text())
            first_file = root / info["data_path"].format(episode_chunk=0, episode_index=0)
            table = pq.read_table(first_file, columns=[entry["action_key"], "task_index"])
            commands = np.asarray(table[entry["action_key"]].to_pylist(), dtype=np.float32)
            assert np.allclose(row["actions"], commands[:ACTION_HORIZON])
            task_id = np.asarray(table["task_index"][0].as_py()).reshape(-1)[0]
            tasks = {item["task_index"]: item["task"] for item in
                     (json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines())}
            assert row["prompt"] == tasks[int(task_id)]
            delta = relative_actions(row["state"], row["actions"])
            assert np.allclose(delta[:, DELTA_MASK], commands[:ACTION_HORIZON, DELTA_MASK] -
                               np.asarray(row["state"])[None, DELTA_MASK])
            assert np.allclose(delta[:, GRIPPER_INDICES], commands[:ACTION_HORIZON, GRIPPER_INDICES])
            restored = absolute_actions(row["state"], delta)
            assert np.allclose(restored, commands[:ACTION_HORIZON, :25], atol=1e-5)
            transformed = S1Inputs()(row)
            normalized = transforms.Normalize(stats, use_quantiles=True)(transformed)
            padded = transforms.PadStatesAndActions(32)(normalized)
            physical = transforms.Unnormalize(stats, use_quantiles=True)(
                {"state": padded["state"], "actions": padded["actions"]}
            )
            restored_after_norm = S1Outputs()(physical)["actions"]
            assert np.allclose(restored_after_norm, commands[:ACTION_HORIZON, :25], atol=1e-4)
            final_row = mixture[offset + table.num_rows - ACTION_HORIZON]
            assert np.allclose(final_row["actions"], commands[-ACTION_HORIZON:])
            print("source sample", source, "prompt=", row["prompt"], "action=", np.asarray(row["actions"]).shape)
    elif args.command == "smoke-ddp":
        import os
        import torch.distributed as dist

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl", init_method="env://", device_id=torch.device(f"cuda:{local_rank}")
        )
        try:
            loader = data_loader.create_data_loader(
                config, framework="pytorch", shuffle=True, num_batches=1
            )
            observation, actions = next(iter(loader))
            assert observation.state.shape[0] == args.batch_size // dist.get_world_size()
            assert actions.shape[1:] == (ACTION_HORIZON, 32)
            assert torch.isfinite(observation.state).all() and torch.isfinite(actions).all()
            print(f"DDP rank={dist.get_rank()} batch={actions.shape} OK", flush=True)
            dist.barrier()
        finally:
            dist.destroy_process_group()
    else:
        from importlib.util import module_from_spec, spec_from_file_location
        script = Path(os.environ.get("OPENPI_ROOT", Path(__file__).parents[2] / "openpi")) / "scripts/train_pytorch.py"
        spec = spec_from_file_location("s1_train_pytorch", script)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.init_logging()
        module.train_loop(config)
