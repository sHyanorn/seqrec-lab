#!/usr/bin/env bash
# A batch on a machine without the self-hosted runner (D085 amendment of 2026-12-18). It is
# started once in the machine's container through Runpod's exec, detached:
#   curl -fsSL https://github.com/sHyanorn/seqrec-lab/raw/COMMIT/scripts/cloud/pod_job.sh \
#       -o /run/seqrec-pod-job.sh && nohup bash /run/seqrec-pod-job.sh COMMIT PLAN HOURS \
#       DATASETS >> /workspace/seqrec/pod-job.log 2>&1 &
# COMMIT must be on main. The job checks it out and runs the batch workflow's setup task for
# DATASETS, then its run task for PLAN with HOURS, step for step as .github/workflows/batch.yml
# runs them, with the same environment and checks. It pushes nothing: the environment report
# and the export stay on the volume under $SEQREC_HOME/out/COMMIT, where `status` says how the
# job ended and at which step. They are read through exec while the machine runs: once the job
# has ended, it waits until a file `fetched` appears there, at most HOLD_SECONDS, and then asks
# the watchdog to delete the machine, whatever happened. The watchdog counts the job as one
# while it runs or waits (pod_start.sh).
set -euo pipefail

POD_JOB=${POD_JOB:-/run/seqrec-pod-job.sh} # the path pod_start.sh looks for
LOCK=${POD_JOB_LOCK:-/run/seqrec-pod-job.lock}
REPO_URL=${REPO_URL:-https://github.com/sHyanorn/seqrec-lab}
UV_VERSION=0.11.32 # as pod_bootstrap.sh installs it
# The workflow's environment.
export SEQREC_HOME=${SEQREC_HOME:-/workspace/seqrec}
export UV_PROJECT_ENVIRONMENT=$SEQREC_HOME/venv UV_CACHE_DIR=$SEQREC_HOME/uv-cache
export UV_PYTHON_INSTALL_DIR=$SEQREC_HOME/uv-python
export STOP_REQUEST=${STOP_REQUEST:-/run/seqrec-stop-request} MACHINE=gpu
export CPU=${CPU-Ryzen 9 7950X} # the workflow's default (METHODS 9.4)
HOLD_SECONDS=${HOLD_SECONDS:-1800} HOLD_CHECK_SECONDS=${HOLD_CHECK_SECONDS:-10}
export PATH="$SEQREC_HOME/bin:$PATH"

log() { echo "$(date -u +%FT%TZ) $*"; }
die() {
    log "$*" >&2
    exit 1
}

commit=${1:-} plan=${2:-} hours=${3:-} datasets=${4:-}
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die "commit: the full id of a commit on main"
# The plan, hours and datasets are checked by the workflow's own check-inputs step below.

exec 8> "$LOCK" || die "cannot open $LOCK"
flock -n 8 || die "another job runs on this machine"
# A job the watchdog does not see would be cut at its idle limit.
pgrep -f "^bash ${POD_JOB//./\\.}( |\$)" | grep -qx "$$" ||
    die "start this job as: bash $POD_JOB COMMIT PLAN HOURS DATASETS"

out=$SEQREC_HOME/out/$commit step=start
finish() {
    local code=$?
    { mkdir -p "$out" && echo "$([ "$code" -eq 0 ] && echo success || echo failure) $step" > "$out/status"; } || true
    log "ended with status $code at step $step; waiting for $out/fetched"
    if [ "$HOLD_SECONDS" != 0 ]; then # a timeout of 0 would never end
        timeout "$HOLD_SECONDS" bash -c 'until [ -e "$1" ]; do sleep "$2"; done' _ \
            "$out/fetched" "$HOLD_CHECK_SECONDS" || true
    fi
    touch "$STOP_REQUEST"
    log "asked for the machine's deletion"
}
rm -f "$STOP_REQUEST" # a request left by an earlier job
rm -rf "$out"
trap finish EXIT
mkdir -p "$out" "$SEQREC_HOME/bin"

# A command started through exec may lack the variables the container was started with.
from_init() {
    tr '\0' '\n' < "${INIT_ENVIRON:-/proc/1/environ}" 2> /dev/null | sed -n "s/^$1=//p" | head -1
}
for name in RUNPOD_POD_ID RUNPOD_DC_ID RUNPOD_CPU_COUNT DELETE_AT; do
    export "$name=${!name:-$(from_init "$name")}"
done
# As for the runner's jobs: the machine's key stays out of every step's environment.
unset RUNPOD_API_KEY PUBLIC_KEY JUPYTER_PASSWORD

run() {
    step=$1
    shift
    log "step $step"
    "$@"
}
steps() { bash scripts/cloud/batch_steps.sh "$@"; }

if ! uv --version 2> /dev/null | grep -qx "uv $UV_VERSION.*"; then
    step=uv
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" |
        env UV_INSTALL_DIR="$SEQREC_HOME/bin" UV_NO_MODIFY_PATH=1 sh
fi
uv --version

tree=$(mktemp -d)
run checkout git clone --quiet --no-checkout "$REPO_URL" "$tree"
cd "$tree"
git merge-base --is-ancestor "$commit" origin/main || die "commit: $commit is not on main"
git checkout --quiet --detach "$commit"
export GITHUB_REF=refs/heads/main # what check-inputs requires; the commit is on main

# The setup task.
export TASK=setup SETUP_DATASETS=$datasets PLAN="" HOURS=""
run watchdog steps watchdog-running
run inputs steps check-inputs
run sync timeout 1800 uv sync --locked --extra cu132
run machine steps machine
run tests uv run --no-sync pytest -q
run prepare steps prepare
run data-unchanged steps data-unchanged
run check-env uv run --no-sync python scripts/check_env.py
mkdir -p "$out/env"
git ls-files --others --exclude-standard -z -- results/env | xargs -0 -r cp -t "$out/env"

# The run task.
export TASK=run SETUP_DATASETS="" PLAN=$plan HOURS=$hours
run watchdog steps watchdog-running
run inputs steps check-inputs
run sync timeout 1800 uv sync --locked --extra cu132
run reads uv run --no-sync seqrec export --check-reads --runs-dir "$SEQREC_HOME/runs"
run machine steps machine
run export-check timeout 1800 uv run --no-sync seqrec export --runs-dir "$SEQREC_HOME/runs" \
    --out-dir "$tree/export-check"
run plan steps plan
run export steps export
cp -r results/runs "$out/runs"
step=done
