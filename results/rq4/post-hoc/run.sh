# Job: nice 19, 2 threads, MemoryMax 4G. Reads ~/rq4/indexes only.
set -euo pipefail
SP=$(dirname "$(readlink -f "$0")")  # the folder holding this script and diag.py
D=~/rq4-post-hoc
IDX=~/rq4/indexes
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GOMAXPROCS=2
PY=~/rq4/.venv/bin/python  # the environment that ran seqrec rq4 measure
mkdir -p "$D"
cp "$SP/diag.py" "$D/diag.py"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start, python $PY, faiss $($PY -I -c 'import faiss;print(faiss.__version__)')"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 \
  nice -n 19 "$PY" -I "$D/diag.py" "$IDX" "$D/$1" "${@:2}"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] end"
