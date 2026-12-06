#!/bin/bash
set -euo pipefail
S=$(dirname "$(readlink -f "$0")")  # the folder holding this script and indep.py
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start"
nice -n 19 ~/rq4/.venv/bin/python -I $S/indep.py ~/rq4/runs ~/rq4/indexes "$S/$1" "${@:2}"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] end"
