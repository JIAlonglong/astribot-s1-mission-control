#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ -n "${PI05_PYTHON:-}" ]]; then
  PYTHON_BIN="$PI05_PYTHON"
elif [[ -x "$HERE/.venv/bin/python" ]]; then
  PYTHON_BIN="$HERE/.venv/bin/python"
else
  PYTHON_BIN="python"
fi
export PYTHONPATH="$HERE/openpi/src:$HERE/openpi_client/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${OPENPI_DATA_HOME:-}" ]]; then
  if [[ -f "$HERE/.cache/big_vision/paligemma_tokenizer.model" ]]; then
    OPENPI_DATA_HOME="$HERE/.cache"
  else
    OPENPI_DATA_HOME="$HERE/tokenizer_cache"
  fi
fi
export OPENPI_DATA_HOME
export S1_MANIFEST="$HERE/s1_manifest.json"
export S1_CONFIG_NAME="pi05_s1_joint25"
export S1_REPO_ID="local_s1_joint25"
exec "$PYTHON_BIN" "$HERE/serve_pi05_s1.py" "$@"
