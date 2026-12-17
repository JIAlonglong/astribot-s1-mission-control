"""Run the vendor MuJoCo simulation with a headless/offscreen viewer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-root", required=True, type=Path)
    args = parser.parse_args()
    sdk_root = args.sdk_root.resolve()
    sys.path.insert(0, str(sdk_root))

    from simulation.astribot_envs.astribot_envs_factory import AstribotEnvsFactory

    config = sdk_root / "simulation" / "config" / "simulation_mujoco_s1_param.yaml"
    data = AstribotEnvsFactory.load_yaml_file(str(config))
    configured_model_path = Path(data["model_path"])
    if configured_model_path.is_absolute():
        model_path = configured_model_path
    elif (sdk_root / configured_model_path).is_file():
        model_path = sdk_root / configured_model_path
    else:
        model_path = sdk_root / "simulation" / configured_model_path
    data["model_path"] = str(model_path.resolve())
    data["mode"] = "offscreen"
    data["width"] = 640
    data["height"] = 480
    data["camera_names"] = []
    simulation = AstribotEnvsFactory.create_env_with_data(data)
    simulation.step_forward()


if __name__ == "__main__":
    main()
