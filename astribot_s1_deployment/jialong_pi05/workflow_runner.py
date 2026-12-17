"""Process entry point after SDK native-library and ROS paths are prepared."""

from __future__ import annotations

import argparse
from pathlib import Path

from .workflow import run_workflow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_workflow(args.sdk_root, args.output, seed=args.seed)
    print("workflow completed: {}".format(args.output))
    print("evaluation groups: {}".format(result["evaluation"]["groups"]))


if __name__ == "__main__":
    main()
