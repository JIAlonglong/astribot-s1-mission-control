#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON_BIN="${PI05_PYTHON:-python}"
TRANSFORMERS_DIR="$($PYTHON_BIN -c 'import transformers, pathlib; print(pathlib.Path(transformers.__file__).resolve().parent)')"
VERSION="$($PYTHON_BIN -c 'import transformers; print(transformers.__version__)')"
if [[ "$VERSION" != "4.53.2" ]]; then
  echo "Expected transformers 4.53.2, found $VERSION; refusing to patch." >&2
  exit 2
fi
PATCH="$HERE/openpi/src/openpi/models_pytorch/transformers_replace"
echo "Applying the OpenPi transformers compatibility patch to $TRANSFORMERS_DIR"
cp -r "$PATCH"/* "$TRANSFORMERS_DIR"/
echo "Done. This patches only the Python environment selected by PI05_PYTHON."
