"""Replay S1 joint25 prompts with the same saved image, state, seed and RTC."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
_VENDORED = PROJECT / "vendor/pi05_s1_server"
DEPLOYMENT = Path(
    os.environ.get("PI05_S1_SERVER_DIR")
    or (str(_VENDORED) if _VENDORED.exists() else "/home/baifuhuang/suheng/pi05_s1_server")
)
PROMPTS = (
    ("purple", "Pick up the purple block and put it to the left of the cup."),
    ("orange", "Pick up the orange block and put it to the left of the cup."),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rollout = args.run / "rollout"
    reference = json.loads((rollout / "chunk_0000.json").read_text())
    checkpoint = Path(reference["checkpoint"])
    sys.path.insert(0, str(DEPLOYMENT))
    from serve_pi05_s1 import InferenceApp

    model = InferenceApp(checkpoint, "cuda:0", checkpoint.parent.name, int(checkpoint.name))
    results = []
    for path in sorted(rollout.glob("observation_[0-9][0-9][0-9][0-9].json")):
        index = int(path.stem.split("_")[-1])
        request = json.loads(path.read_text())["request"]
        original = json.loads((rollout / f"chunk_{index:04d}.json").read_text())
        actions = np.asarray(original["actions"])
        replay = model.infer(request)
        error = float(np.max(np.abs(np.asarray(replay["actions"]) - actions)))
        variations = {"original": replay}
        for label, prompt in PROMPTS:
            variations[label] = model.infer({**request, "prompt": prompt})
        results.append({"chunk": index, "seed": request["seed"], "original_max_abs_error": error,
                        "predictions": variations})
        print(f"Chunk {index + 1}: original replay max |Δ| {error:.6g}", flush=True)

    destination = args.run / "target-prompt-replay.json"
    destination.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
