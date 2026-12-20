#!/usr/bin/env bash
set -euo pipefail
python="${HAT_PYTHON:-${PYTHON:-python3}}"
entry="$(dirname "$0")/mixreact/hat/distill.py"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ "${HAT_NPROC:-1}" == 1 || "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "$python" "$entry" "$@"
fi
exec "$python" -m torch.distributed.run --standalone --nproc-per-node "$HAT_NPROC" "$entry" "$@"
