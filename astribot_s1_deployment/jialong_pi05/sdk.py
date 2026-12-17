"""Astribot SDK adapters for isolated MuJoCo simulation and unit tests."""

from __future__ import annotations

import atexit
import importlib
import os
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import ACTION_DIM

PARTS = (
    ("astribot_chassis", 3),
    ("astribot_torso", 4),
    ("astribot_arm_left", 7),
    ("astribot_gripper_left", 1),
    ("astribot_arm_right", 7),
    ("astribot_gripper_right", 1),
    ("astribot_head", 2),
)


@dataclass
class SimulatedRobot:
    state: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_DIM, dtype=np.float64))
    response: float = 0.8

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float64).copy()
        if self.state.shape != (ACTION_DIM,):
            raise ValueError(f"simulator state must have shape ({ACTION_DIM},)")
        if not 0 < self.response <= 1:
            raise ValueError("simulator response must be in (0, 1]")

    def step(self, command: np.ndarray, dt: float) -> np.ndarray:
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (ACTION_DIM,) or not np.isfinite(command).all():
            raise ValueError("simulator command must be finite joint25")
        if dt <= 0:
            raise ValueError("simulator dt must be positive")
        self.state += self.response * (command - self.state)
        return self.state.copy()


class S1SDK(Protocol):
    def initialize(self) -> None: ...

    def get_control_rights_status(self) -> bool: ...

    def set_joints_position(
        self,
        positions: np.ndarray,
        *,
        control_way: str,
        use_wbc: bool,
        add_default_torso: bool,
        dt: float,
    ) -> None: ...

    def get_current_joints_position(self) -> np.ndarray: ...

    def stop_robot(self) -> None: ...


@dataclass
class SimulatedSDK:
    """SDK-shaped adapter backed by a deterministic in-process robot."""

    robot: SimulatedRobot = field(default_factory=SimulatedRobot)
    initialized: bool = False
    control_owned: bool = False
    stopped: bool = False
    command_count: int = 0
    backend: str = "in_process_sdk_contract"

    def initialize(self) -> None:
        self.initialized = True
        self.control_owned = True
        self.stopped = False

    def get_control_rights_status(self) -> bool:
        return self.initialized and self.control_owned and not self.stopped

    def set_joints_position(
        self,
        positions: np.ndarray,
        *,
        control_way: str,
        use_wbc: bool,
        add_default_torso: bool,
        dt: float,
    ) -> None:
        if not self.get_control_rights_status():
            raise RuntimeError("simulated SDK does not own control")
        if control_way != "direct" or use_wbc or add_default_torso:
            raise ValueError("local joint25 contract requires direct, non-WBC, no default torso")
        self.robot.step(positions, dt)
        self.command_count += 1

    def get_current_joints_position(self) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("simulated SDK is not initialized")
        return self.robot.state.copy()

    def stop_robot(self) -> None:
        self.control_owned = False
        self.stopped = True

    def reset_episode(self) -> None:
        self.robot.state.fill(0.0)


def _ensure_package(name: str, directory: Path) -> None:
    if name in sys.modules:
        return
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package


def prepare_astribot_imports(sdk_root: str | Path) -> None:
    """Load shipped extensions with the names expected by this SDK build."""
    root = Path(sdk_root).resolve()
    common = root / "core" / "common"
    robotics_dir = common / "robotics_library_py"
    util_dir = common / "util"
    for directory in (root, common):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))

    _ensure_package("robotics_library_py", robotics_dir)
    importlib.import_module("robotics_library_py.robotics_library_py")
    robotics_base = importlib.import_module("robotics_library_py.robotics_library_base")
    sys.modules["core.common.robotics_library_py.robotics_library_base"] = robotics_base

    _ensure_package("sdk_core", root / "core" / "astribot_api" / "sdk_core")
    _ensure_package("sdk_core.script", util_dir)
    # The shipped native utility was built with both the old ``meta`` package
    # name and the current ``core.common`` package name in its import table.
    whole_body_dir = common / "whole_body_control"
    _ensure_package("meta", root / "core")
    _ensure_package("meta.whole_body_control", whole_body_dir)
    _ensure_package("meta.whole_body_control.script", whole_body_dir / "script")
    importlib.import_module("sdk_core.script.util")
    sdk_function = importlib.import_module("sdk_core.script.astribot_function")
    sys.modules["core.common.util.astribot_function"] = sdk_function


class AstribotSDK:
    """Adapter for Astribot's client connected to the local MuJoCo ROS master."""

    def __init__(self, sdk_root: str | Path, frequency: float = 250.0, robot_factory=None):
        self.sdk_root = Path(sdk_root).resolve()
        self.frequency = frequency
        self.robot_factory = robot_factory
        self.robot = None
        self.stopped = False
        self.command_count = 0
        self.backend = "astribot_python_sdk"

    @staticmethod
    def _assert_loopback_ros_master() -> None:
        from urllib.parse import urlparse

        master_uri = os.environ.get("ROS_MASTER_URI", "")
        host = urlparse(master_uri).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError("Astribot simulator SDK requires a loopback-only ROS_MASTER_URI")

    def initialize(self) -> None:
        self._assert_loopback_ros_master()
        if self.robot is None:
            if self.robot_factory is not None:
                self.robot = self.robot_factory()
            else:
                prepare_astribot_imports(self.sdk_root)
                from core.astribot_api.astribot_client import Astribot

                self.robot = Astribot(freq=self.frequency, high_control_rights=True)
        elif self.stopped:
            self.robot.restart_robot()
        self.stopped = False
        if not self.get_control_rights_status():
            raise RuntimeError("Astribot SDK did not acquire control rights")

    def get_control_rights_status(self) -> bool:
        return bool(self.robot and self.robot.get_control_rights_status())

    def set_joints_position(
        self,
        positions: np.ndarray,
        *,
        control_way: str,
        use_wbc: bool,
        add_default_torso: bool,
        dt: float,
    ) -> None:
        del dt
        if not self.get_control_rights_status():
            raise RuntimeError("Astribot SDK control rights were lost")
        if control_way != "direct" or use_wbc or add_default_torso:
            raise ValueError("joint25 contract requires direct control, WBC off and no default torso")
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
            raise ValueError("Astribot SDK command must be finite joint25")
        groups = []
        cursor = 0
        names = []
        for name, width in PARTS:
            names.append(name)
            groups.append(values[cursor : cursor + width].tolist())
            cursor += width
        self.robot.set_joints_position(
            names,
            groups,
            control_way=control_way,
            use_wbc=use_wbc,
            add_default_torso=add_default_torso,
        )
        self.command_count += 1

    def get_current_joints_position(self) -> np.ndarray:
        if self.robot is None:
            raise RuntimeError("Astribot SDK is not initialized")
        values = self.robot.get_current_joints_position([name for name, _ in PARTS])
        flattened = np.concatenate([np.asarray(group, dtype=np.float64).reshape(-1) for group in values])
        if flattened.shape != (ACTION_DIM,) or not np.isfinite(flattened).all():
            raise RuntimeError("Astribot SDK returned an invalid joint25 state")
        return flattened

    def reset_episode(self) -> None:
        import rospy
        from std_srvs.srv import Empty

        rospy.wait_for_service("/simulation/reset", timeout=3.0)
        rospy.ServiceProxy("/simulation/reset", Empty)()
        time.sleep(0.15)

    @staticmethod
    def wait_for_step(duration: float) -> None:
        time.sleep(duration)

    def stop_robot(self) -> None:
        if self.robot is not None and self.get_control_rights_status():
            self.robot.stop_robot()
            self.stopped = True

    def close(self) -> None:
        if self.robot is not None:
            self.stop_robot()
            shutdown = getattr(self.robot, "shutdown", None)
            if shutdown is not None:
                shutdown()
            else:
                interface = getattr(self.robot, "astribot_interface", None)
                if interface is not None:
                    atexit.unregister(interface.shutdown)
                    interface.shutdown()
            self.robot = None
