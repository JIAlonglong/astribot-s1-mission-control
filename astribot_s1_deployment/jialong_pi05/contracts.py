"""Small, dependency-light data contracts used by every local stage."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import ACTION_HORIZON, SCHEMA_VERSION


class ContractError(ValueError):
    """Raised when an experiment artifact violates its frozen schema."""


@dataclass(frozen=True)
class EpisodeRef:
    episode_id: str
    task: str
    source: str
    frames: int
    fps: float = 30.0
    valid_anchors: int | None = None
    success: bool | None = None

    def __post_init__(self) -> None:
        if not self.episode_id.strip():
            raise ContractError("episode_id must not be empty")
        if not self.task.strip() or not self.source.strip():
            raise ContractError("task and source must not be empty")
        if self.frames < ACTION_HORIZON:
            raise ContractError(f"{self.episode_id} has fewer than {ACTION_HORIZON} frames")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ContractError(f"{self.episode_id} has an invalid fps")
        expected = self.frames - ACTION_HORIZON + 1
        if self.valid_anchors not in (None, expected):
            raise ContractError(
                f"{self.episode_id} valid_anchors={self.valid_anchors} does not equal {expected}"
            )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EpisodeRef":
        return cls(
            episode_id=str(value["episode_id"]),
            task=str(value["task"]),
            source=str(value["source"]),
            frames=int(value["frames"]),
            fps=float(value.get("fps", 30.0)),
            valid_anchors=(None if value.get("valid_anchors") is None else int(value["valid_anchors"])),
            success=value.get("success"),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["valid_anchors"] = self.frames - ACTION_HORIZON + 1
        return value


@dataclass(frozen=True)
class Manifest:
    """Frozen training allowlist with enough metadata for audit and replay."""

    action_space: str
    horizon: int
    datasets: tuple[EpisodeRef, ...]
    allowlist: tuple[str, ...]
    manifest_id: str = "local-simulator"
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported schema_version={self.schema_version}")
        if self.action_space != "joint25":
            raise ContractError("the local simulator only supports joint25")
        if self.horizon != ACTION_HORIZON:
            raise ContractError(f"horizon must be {ACTION_HORIZON}")
        ids = [episode.episode_id for episode in self.datasets]
        if len(ids) != len(set(ids)):
            raise ContractError("dataset episode_id values must be unique")
        if not self.allowlist:
            raise ContractError("allowlist must contain at least one episode")
        known = set(ids)
        unknown = set(self.allowlist) - known
        if unknown:
            raise ContractError(f"allowlist contains unknown episodes: {sorted(unknown)}")
        if len(set(self.allowlist)) != len(self.allowlist):
            raise ContractError("allowlist must not contain duplicates")

    @property
    def episodes(self) -> tuple[EpisodeRef, ...]:
        allowed = set(self.allowlist)
        return tuple(item for item in self.datasets if item.episode_id in allowed)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Manifest":
        manifest = cls(
            action_space=str(value.get("action_space", "")),
            horizon=int(value.get("horizon", 0)),
            datasets=tuple(EpisodeRef.from_dict(item) for item in value.get("datasets", [])),
            allowlist=tuple(str(item) for item in value.get("allowlist", [])),
            manifest_id=str(value.get("manifest_id", "local-simulator")),
            schema_version=int(value.get("schema_version", 0)),
        )
        manifest.validate()
        return manifest

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "action_space": self.action_space,
            "horizon": self.horizon,
            "datasets": [item.to_dict() for item in self.datasets],
            "allowlist": list(self.allowlist),
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        return cls.from_dict(json.loads(Path(path).read_text()))
