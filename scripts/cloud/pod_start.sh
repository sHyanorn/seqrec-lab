#!/usr/bin/env bash
# The machine's watchdog. The container start command (configs/cloud/pod.json) fetches it from
# main and runs it at every start, and again whenever it exits. It keeps the GitHub Actions
# runner online and deletes the machine when a job asks for it, when no job has run for
# IDLE_MINUTES, when one job has run longer than any job may, or when its hard limit DELETE_AT
# has passed, job or no job. Only the network volume at /workspace outlives the machine (D046).
set -uo pipefail

HOME_DIR=${SEQREC_HOME:-/workspace/seqrec}
RUNNER_DIR=${RUNNER_DIR:-/workspace/actions-runner}
STOP_REQUEST=${STOP_REQUEST:-/run/seqrec-stop-request} # written by the workflow's last step
LOCK=${POD_START_LOCK:-/run/seqrec-pod-start.lock}
CHECK_SECONDS=${CHECK_SECONDS:-60}
IDLE_MINUTES=${IDLE_MINUTES:-30}
BUSY_MINUTES=${BUSY_MINUTES:-1500} # the workflow ends a job after 23 hours

log() { echo "$(date -u +%FT%TZ) $*"; }

exec 9> "$LOCK" || { log "cannot open $LOCK"; exit 1; }
flock -n 9 || exit 0 # another instance is running

# A shell opened later may lack the variables the container was started with.
from_init() {
    tr '\0' '\n' < "${INIT_ENVIRON:-/proc/1/environ}" 2> /dev/null | sed -n "s/^$1=//p" | head -1
}
export RUNPOD_POD_ID=${RUNPOD_POD_ID:-$(from_init RUNPOD_POD_ID)}
export RUNPOD_API_KEY=${RUNPOD_API_KEY:-$(from_init RUNPOD_API_KEY)}
export RUNPOD_DC_ID=${RUNPOD_DC_ID:-$(from_init RUNPOD_DC_ID)} # part of a run's host signature
# The hard limit, whole seconds since the epoch in UTC, set when the machine is created. Jobs
# see it too: the workflow runs none on a machine without one.
export DELETE_AT=${DELETE_AT:-$(from_init DELETE_AT)}

# With the key the platform gives every Pod. A delete that worked ends this script; one that
# did not is repeated at the next check.
delete_machine() {
    log "deleting the machine: $1"
    curl -fsS -m 30 -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" -H @- 9>&- \
        <<< "Authorization: Bearer $RUNPOD_API_KEY"
}

# Whether the hard limit has passed. A value that is not a time counts as passed, so that a
# mistyped limit deletes the machine at once and never keeps it.
past_limit() {
    [ -n "$DELETE_AT" ] || return 1
    [[ "$DELETE_AT" =~ ^[0-9]{1,12}$ ]] || return 0
    [ "$(date +%s)" -ge "$DELETE_AT" ]
}

listener() { pgrep -f "$RUNNER_DIR/(run\.sh|run-helper|bin[^/]*/Runner\.Listener)" > /dev/null; }
# Prints the pid of a running job: one of the runner's, or a batch that pod_job.sh runs on a
# machine without the runner (D085).
worker() {
    pgrep -of "$RUNNER_DIR/bin[^/]*/Runner\.Worker" ||
        pgrep -of "^bash /run/seqrec-pod-job\.sh( |\$)"
}

# The check of the runner's own config.sh: a library its binaries need is not on this machine.
libraries_missing() {
    local linked
    linked=$(cd "$RUNNER_DIR/bin" && ldd ./libcoreclr.so ./libSystem.IO.Compression.Native.so \
        ./libSystem.Security.Cryptography.Native.OpenSsl.so 2>&1)
    [[ "$linked" == *"not found"* || "$(ldconfig -p)" != *libicu* ]]
}

start_runner() {
    [ -f "$RUNNER_DIR/.runner" ] || return 0 # not registered yet
    listener && return 0
    # System libraries are lost with the container disk; the image may have them already.
    if libraries_missing; then
        log "installing the runner's system libraries"
        DEBIAN_FRONTEND=noninteractive timeout 600 "$RUNNER_DIR/bin/installdependencies.sh" \
            < /dev/null > /dev/null 2>&1 9>&-
    fi
    log "starting the runner"
    # Jobs get uv on PATH. The machine's API key stays out of their environment so that it
    # cannot end up in a log or a report; a job runs as root and could still read it.
    (cd "$RUNNER_DIR" && exec env -u RUNPOD_API_KEY -u PUBLIC_KEY -u JUPYTER_PASSWORD \
        PATH="$HOME_DIR/bin:$PATH" RUNNER_ALLOW_RUNASROOT=1 ./run.sh) < /dev/null 9>&- &
}

for name in RUNPOD_POD_ID RUNPOD_API_KEY; do
    [ -n "${!name}" ] || log "$name IS NOT SET: THIS SCRIPT CANNOT DELETE THE MACHINE"
done
[ -n "$DELETE_AT" ] || log "DELETE_AT IS NOT SET: THIS MACHINE HAS NO HARD LIMIT"
idle=0 busy=0 asked=0 job=""
while true; do
    start_runner
    sleep "$CHECK_SECONDS" 9>&- # no child keeps the lock: it must die with this script
    if past_limit; then
        delete_machine "its hard limit DELETE_AT=$DELETE_AT has passed"
        continue
    fi
    if now=$(worker); then
        [ "$now" = "$job" ] || busy=0 # another job than at the last check
        job=$now idle=0 asked=0 busy=$((busy + 1))
        if [ "$busy" -ge "$BUSY_MINUTES" ]; then delete_machine "one job has run for $busy checks"; fi
        continue
    fi
    job="" busy=0 idle=$((idle + 1))
    if [ -e "$STOP_REQUEST" ]; then asked=$((asked + 1)); else asked=0; fi
    # Two checks in a row: the job has reported by then, and a job queued behind it has started.
    if [ "$asked" -ge 2 ]; then
        delete_machine "a job asked for it"
    elif [ "$idle" -ge "$IDLE_MINUTES" ]; then
        delete_machine "no job for $idle checks"
    fi
done
