#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($# == 0)); then
  set -- --execute
fi
exec bash "$project_dir/run_pi05_cup_trial.sh" "$@"
