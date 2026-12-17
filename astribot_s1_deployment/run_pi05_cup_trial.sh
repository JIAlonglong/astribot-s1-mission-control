#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PI05_PYTHON:-}" ]]; then
  python_bin="$PI05_PYTHON"
elif [[ -n "${PI05_S1_SERVER_DIR:-}" && -x "${PI05_S1_SERVER_DIR}/.venv/bin/python" ]]; then
  python_bin="${PI05_S1_SERVER_DIR}/.venv/bin/python"
elif [[ -x "$project_dir/vendor/pi05_s1_server/.venv/bin/python" ]]; then
  python_bin="$project_dir/vendor/pi05_s1_server/.venv/bin/python"
elif [[ -x /home/baifuhuang/suheng/pi05_s1_server/.venv/bin/python ]]; then
  python_bin=/home/baifuhuang/suheng/pi05_s1_server/.venv/bin/python
else
  python_bin="${ROS_PYTHON:-/usr/bin/python3}"
fi
exec "$python_bin" "$project_dir/scripts/pi05_cup_session.py" "$@"
