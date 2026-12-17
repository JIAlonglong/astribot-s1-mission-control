"""Command-line entry points for local build and simulation checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .simulator import ensure_drake_runtime, runtime_environment


def main() -> None:
    parser = argparse.ArgumentParser(prog="jialong")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="check local dependencies and SDK assets")
    simulate = subparsers.add_parser("simulate", help="run B/E/R workflow on vendor MuJoCo through the S1 SDK")
    simulate.add_argument("--sdk-root", type=Path, default=os.environ.get("ASTRIBOT_SDK_ROOT"))
    simulate.add_argument("--output", type=Path, default=Path("runs/local-simulation"))
    simulate.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    if args.command == "preflight":
        import numpy

        report = {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "project_root": str(project_root),
            "astribot_sdk_root": os.environ.get("ASTRIBOT_SDK_ROOT"),
        }
        print(json.dumps(report, indent=2))
        return

    if args.sdk_root is None:
        parser.error("set ASTRIBOT_SDK_ROOT or pass --sdk-root")
    sdk_root = Path(args.sdk_root).resolve()
    if not (sdk_root / "simulation" / "astribot_simulation.py").is_file():
        parser.error("--sdk-root does not contain the Astribot simulation")
    drake_lib = ensure_drake_runtime(sdk_root, project_root / ".cache")
    child_env = runtime_environment(sdk_root, project_root, drake_lib)
    command = [
        sys.executable,
        "-m",
        "jialong_pi05.workflow_runner",
        "--sdk-root",
        str(sdk_root),
        "--output",
        str(args.output.resolve()),
        "--seed",
        str(args.seed),
    ]
    os.execve(sys.executable, command, child_env)


if __name__ == "__main__":
    main()
