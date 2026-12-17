#!/usr/bin/env bash
# Rebuild this runtime on the target machine; do not copy the source .venv.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
if [[ -z "$UV_BIN" ]]; then
  echo "uv is required. Install uv on this machine first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found; install the NVIDIA driver before preparing the Python runtime." >&2
  exit 2
fi
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'RTX 4070'; then
  echo "NOTE: this setup target was RTX 4070; detected GPU(s):" >&2
  nvidia-smi --query-gpu=name --format=csv,noheader >&2
fi
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d '[:space:]')"
MIN_MINOR_COMPAT="$(printf '%s\n' 525.60.13 "$DRIVER" | sort -V | head -n1)"
if [[ "$MIN_MINOR_COMPAT" != "525.60.13" ]]; then
  echo "NVIDIA driver $DRIVER is below CUDA 12.x minor-compatibility minimum 525.60.13." >&2
  exit 2
fi
if [[ "$(printf '%s\n' 560.28.03 "$DRIVER" | sort -V | head -n1)" != "560.28.03" ]]; then
  echo "NOTE: driver $DRIVER is below CUDA 12.6 native driver 560.28.03; CUDA 12.6 will rely on NVIDIA minor-version compatibility." >&2
fi

export UV_PROJECT_ENVIRONMENT="$HERE/.venv"
"$UV_BIN" venv --python 3.11 "$UV_PROJECT_ENVIRONMENT"
# The included OpenPi lock reproduces its currently tested runtime (torch
# 2.7.1 / CUDA 12.6 wheel). CUDA 12.4 drivers may run CUDA 12.x applications
# through NVIDIA minor-version compatibility; the following runtime check is
# mandatory because that mode has feature/PTX limitations.
"$UV_BIN" sync --project "$HERE/openpi" --locked --no-dev
PI05_PYTHON="$HERE/.venv/bin/python" "$HERE/apply_transformers_patch.sh"
CHECKPOINT_ARGS=()
if [[ -n "${PI05_CHECKPOINT:-}" ]]; then
  CHECKPOINT_ARGS=(--checkpoint "$PI05_CHECKPOINT")
elif [[ -d /data/models/pi05_lumo_50k/50000 ]]; then
  CHECKPOINT_ARGS=(--checkpoint /data/models/pi05_lumo_50k/50000)
fi
PYTHONPATH="$HERE/openpi/src:$HERE/openpi_client/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$HERE/.venv/bin/python" "$HERE/check_4070_runtime.py" \
  "${CHECKPOINT_ARGS[@]}"
echo "Runtime prepared at $HERE/.venv"
