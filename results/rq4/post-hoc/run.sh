# sr-diag job: nice 19, 2 threads, MemoryMax 4G. Reads ~/sr-run1/indexes only.
set -euo pipefail
SP=$(dirname "$(readlink -f "$0")")  # the folder holding this script and diag.py
D=~/sr-diag
IDX=~/sr-run1/indexes
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GOMAXPROCS=2
PY=""
for c in c3 c2; do [ -x ~/sr-run1/$c/.venv/bin/python ] && PY=~/sr-run1/$c/.venv/bin/python && break; done
[ -n "$PY" ] || { echo "no venv python found"; exit 1; }
mkdir -p "$D"
cp "$SP/diag.py" "$D/diag.py"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start, python $PY, faiss $($PY -I -c 'import faiss;print(faiss.__version__)')"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 \
  nice -n 19 "$PY" -I "$D/diag.py" "$IDX" "$D/$1" "${@:2}"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] end"
