#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python3}" "$(dirname "$0")/mixreact/infer.py" --raw-weights online --raw-cfg-scale 2.5 "$@"
