"""Isolated process management for the local Astribot MuJoCo ROS simulator."""

from __future__ import annotations

import glob
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from xmlrpc.client import ServerProxy


ROS_HOST = "127.0.0.1"
ROS_PORT = 11327
ROS_MASTER_URI = "http://{}:{}".format(ROS_HOST, ROS_PORT)


def ensure_drake_runtime(sdk_root: str | Path, cache_root: str | Path) -> Path:
    sdk_root = Path(sdk_root).resolve()
    cache_root = Path(cache_root).resolve() / "drake"
    library = cache_root / "opt" / "drake" / "lib" / "libdrake_lcm.so"
    if library.is_file():
        return library.parent
    archives = sorted(glob.glob(str(sdk_root / "third_party" / "drake-dev_*.deb")))
    if not archives:
        raise FileNotFoundError("SDK third_party has no drake-dev .deb runtime")
    dpkg_deb = shutil.which("dpkg-deb")
    if dpkg_deb is None:
        raise RuntimeError("dpkg-deb is required to unpack the SDK's local Drake runtime")
    cache_root.mkdir(parents=True, exist_ok=True)
    subprocess.run([dpkg_deb, "-x", archives[-1], str(cache_root)], check=True)
    if not library.is_file():
        raise RuntimeError("SDK Drake archive did not provide libdrake_lcm.so")
    return library.parent


def runtime_environment(sdk_root: str | Path, project_root: str | Path, drake_lib: str | Path) -> dict[str, str]:
    sdk_root = Path(sdk_root).resolve()
    project_root = Path(project_root).resolve()
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = ROS_MASTER_URI
    env["ROS_IP"] = ROS_HOST
    env["ROS_HOSTNAME"] = ROS_HOST
    env["ROBOT_TYPE"] = "S1"
    env["ASTRIBOT_SDK_ROOT"] = str(sdk_root)
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = env["NO_PROXY"]

    if not env.get("DISPLAY"):
        for display in (":1", ":0"):
            socket_path = Path("/tmp/.X11-unix/X" + display[1:])
            if socket_path.exists():
                env["DISPLAY"] = display
                break
    if not env.get("DISPLAY"):
        raise RuntimeError("MuJoCo offscreen mode requires an X11 display or Xvfb")

    python_paths = [
        str(project_root),
        str(sdk_root),
        str(sdk_root / "core" / "common"),
        str(sdk_root / "astribot_msgs" / "build" / "devel" / "lib" / "python3" / "dist-packages"),
        "/opt/ros/noetic/lib/python3/dist-packages",
    ]
    env["PYTHONPATH"] = os.pathsep.join(python_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    library_paths = [
        str(drake_lib),
        str(sdk_root / "core" / "common" / "robotics_library_py"),
    ]
    if env.get("CONDA_PREFIX"):
        library_paths.append(str(Path(env["CONDA_PREFIX"]) / "lib"))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env["PATH"] = os.pathsep.join(["/opt/ros/noetic/bin", env.get("PATH", "")])
    return env


def _stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3)


class SimulatorSession:
    def __init__(self, sdk_root: str | Path, project_root: str | Path, output_dir: str | Path):
        self.sdk_root = Path(sdk_root).resolve()
        self.project_root = Path(project_root).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.roscore: subprocess.Popen | None = None
        self.simulator: subprocess.Popen | None = None
        self.environment: dict[str, str] | None = None

    def __enter__(self) -> "SimulatorSession":
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with socket.socket() as probe:
                if probe.connect_ex((ROS_HOST, ROS_PORT)) == 0:
                    raise RuntimeError("ROS port 11327 is already in use, refusing to attach to it")
            drake_lib = ensure_drake_runtime(self.sdk_root, self.project_root / ".cache")
            self.environment = runtime_environment(self.sdk_root, self.project_root, drake_lib)
            logs = self.output_dir / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            self.roscore = subprocess.Popen(
                ["roscore", "-p", str(ROS_PORT)],
                cwd=str(self.sdk_root),
                env=self.environment,
                stdout=(logs / "roscore.log").open("wb"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._wait_for_master()
            self.simulator = subprocess.Popen(
                [sys.executable, "-m", "jialong_pi05.simulator_server", "--sdk-root", str(self.sdk_root)],
                cwd=str(self.sdk_root),
                env=self.environment,
                stdout=(logs / "mujoco.log").open("wb"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._wait_for_simulator_topics()
            return self
        except Exception:
            self.__exit__(*sys.exc_info())
            raise

    def _wait_for_master(self) -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.roscore is None or self.roscore.poll() is not None:
                raise RuntimeError("roscore exited before becoming ready")
            try:
                ServerProxy(ROS_MASTER_URI, allow_none=True).getPid("/jialong_preflight")
                return
            except Exception:
                time.sleep(0.2)
        raise TimeoutError("local ROS master did not become ready")

    def _wait_for_simulator_topics(self) -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.simulator is None or self.simulator.poll() is not None:
                raise RuntimeError("MuJoCo simulator exited before publishing joint states")
            try:
                topics = ServerProxy(ROS_MASTER_URI, allow_none=True).getPublishedTopics("/jialong_preflight", "")[2]
                names = {topic for topic, _ in topics}
                if "/astribot_arm_right/joint_space_states" in names:
                    return
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError("MuJoCo simulator did not publish S1 joint states")

    def __exit__(self, exc_type, exc, traceback) -> None:
        _stop_process(self.simulator)
        _stop_process(self.roscore)
        self.simulator = None
        self.roscore = None


def local_master_host(uri: str) -> str | None:
    return urlparse(uri).hostname
