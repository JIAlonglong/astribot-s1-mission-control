#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview or apply upper-body HUD alignment via Mission Control")
    parser.add_argument("--url", default="http://127.0.0.1:8099")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Predict only (default)")
    mode.add_argument("--apply", action="store_true", help="Move the upper body. Check table clearance first.")
    parser.add_argument("--objective", choices=("goal", "overall"), default="goal")
    parser.add_argument("--max-refine-rounds", type=int, default=1)
    parser.add_argument("--dz-min", type=float, default=-2.0)
    parser.add_argument("--dz-max", type=float, default=4.0)
    parser.add_argument("--apply-to-policy", action="store_true", help="Ignored for auto-align")
    parser.add_argument("--out", help="Save preview JPEG")
    args = parser.parse_args()
    if args.apply_to_policy:
        print("Ignoring --apply-to-policy. Auto-align disables policy offsets.", file=sys.stderr)

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(args.url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            if path.endswith("_image"):
                return response.read()
            result = json.load(response)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Mission Control request failed"))
        return result

    def scores(before, after, prefix=""):
        for name, key in (("GOAL", "goal_score"), ("Overall", "overall_score")):
            print(f"{name:8} {before[key]:.1%} → {after[prefix + key]:.1%}")

    options = dict(objective=args.objective, dz_min=args.dz_min, dz_max=args.dz_max)
    if not args.apply:
        result = request("/api/align/auto_preview", options)["result"]
        rec = result["recommended"]
        print("Preview · before → predicted")
        scores(result["before"], rec, "predicted_")
        print(f"Recommended (dx, dy, dz) = ({rec['dx_cm']}, {rec['dy_cm']}, {rec['dz_cm']}) cm")
        print("IK errors", json.dumps(rec["ik_errors"], ensure_ascii=False))
        if args.out:
            jpeg = request("/api/align/auto_preview_image")
            with open(args.out, "wb") as out:
                out.write(jpeg)
    else:
        options.update(max_refine_rounds=args.max_refine_rounds, apply_to_policy=False)
        request("/api/align/auto_run", options)
        while True:
            time.sleep(0.5)
            state = request("/api/status")
            if state["job_state"] != "AUTO_ALIGN":
                break
        result = state.get("auto_align_result")
        if not result or result.get("mode") != "auto_run":
            raise RuntimeError("Missing auto-run result")
        print("Stage                 Offset (cm)               GOAL      Overall")
        for row in result["iterations"]:
            real = row.get("real")
            if real:
                print(f"{row['stage']:21} {str(real['offset_cm']):25} {real['goal_score']:8.1%} {real['overall_score']:10.1%}")
            else:
                print(row["stage"], row.get("reason", "No measurement"))
        print("Run", result["status"])
        if result.get("before") and result.get("after"):
            scores(result["before"], result["after"])
        if result.get("error"):
            print(result["error"], file=sys.stderr)
    for note in result["guidance"]:
        print(note)
    return int(args.apply and result["status"] != "completed")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as exc:
        sys.exit(f"{exc} {exc.read().decode('utf-8', errors='replace')}")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
