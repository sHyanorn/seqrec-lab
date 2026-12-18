"""A batch on a machine without the runner (scripts/cloud/pod_job.sh, D085 amendment of
2026-12-18), run against a local origin whose batch steps and uv are fakes that record what
they are asked."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cloud" / "pod_job.sh"

pytestmark = pytest.mark.skipif(
    any(shutil.which(t) is None for t in ("bash", "flock", "pgrep", "git")),
    reason="needs bash, flock, pgrep and git",
)

# Records each step with the inputs the workflow would give it; FAIL_STEP makes one fail.
STEPS = """#!/usr/bin/env bash
echo "step:$1 TASK=$TASK PLAN=$PLAN HOURS=$HOURS SETUP_DATASETS=$SETUP_DATASETS \\
GITHUB_REF=$GITHUB_REF key=${RUNPOD_API_KEY:-} pod=$RUNPOD_POD_ID at=$DELETE_AT" >> "$CALLS"
[ "$1" != "${FAIL_STEP:-}" ] || exit 1
if [ "$1" = export ]; then mkdir -p results/runs && echo "run_id" > results/runs/b1.csv; fi
"""
UV = """#!/usr/bin/env bash
[ "$1" = --version ] && echo "uv 0.11.32 (fake)" && exit 0
echo "uv:$*" >> "$CALLS"
case "$*" in
    *check_env.py*) mkdir -p results/env && echo "{}" > results/env/check_env_x.json ;;
esac
"""


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip


@pytest.fixture
def pod(tmp_path):
    """An origin with a commit on main and one on another branch; a volume whose uv is a fake;
    the container's first process started with a Pod id, a hard limit and the machine's key."""
    origin, home = tmp_path / "origin", tmp_path / "home"
    (origin / "scripts" / "cloud").mkdir(parents=True)
    (origin / "scripts" / "cloud" / "batch_steps.sh").write_text(STEPS, encoding="utf-8")
    git(origin, "init", "-q", "-b", "main")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", "on main")
    on_main = git(origin, "rev-parse", "HEAD")
    git(origin, "switch", "-q", "-c", "other")
    git(origin, "commit", "-q", "--allow-empty", "-m", "off main")
    off_main = git(origin, "rev-parse", "HEAD")
    git(origin, "switch", "-q", "main")
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "uv").write_text(UV, encoding="utf-8")
    (home / "bin" / "uv").chmod(0o755)
    init = b"RUNPOD_POD_ID=pod9\0DELETE_AT=4102444800\0RUNPOD_API_KEY=k3y\0"
    (tmp_path / "init").write_bytes(init)
    job = tmp_path / "run" / "seqrec-pod-job.sh"
    job.parent.mkdir()
    shutil.copy(SCRIPT, job)
    outside = {k: v for k, v in os.environ.items()
               if not k.startswith(("GITHUB_", "RUNPOD_", "SEQREC_", "UV_", "GIT_"))
               and k not in ("DELETE_AT", "CPU", "TASK", "PLAN", "HOURS", "STOP_REQUEST")
               }  # fmt: skip
    env = outside | {
        "SEQREC_HOME": str(home), "REPO_URL": str(origin), "POD_JOB": str(job),
        "POD_JOB_LOCK": str(tmp_path / "lock"), "STOP_REQUEST": str(tmp_path / "stop-request"),
        "INIT_ENVIRON": str(tmp_path / "init"), "CALLS": str(tmp_path / "calls"),
        "RUNPOD_API_KEY": "k3y", "HOLD_SECONDS": "0",
    }  # fmt: skip

    def start(commit=on_main, *, path=job, background=False, **more):
        args = [commit, "rq4-pilot-toys-and-games.toml", "2", "toys-and-games"]
        if background:
            quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
            return subprocess.Popen(["bash", str(path), *args], env=env | more, cwd=tmp_path,
                                    **quiet)  # fmt: skip
        return subprocess.run(["bash", str(path), *args], env=env | more, cwd=tmp_path,
                              capture_output=True, text=True, timeout=60)  # fmt: skip

    yield tmp_path, start, on_main, off_main


def calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "calls"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def test_a_batch_runs_the_workflows_setup_and_run_steps_in_order(pod):
    tmp, start, commit, _ = pod
    result = start()
    assert result.returncode == 0, result.stderr
    home = tmp / "home"
    names = [c.split()[0] for c in calls(tmp)]
    assert names == [
        "step:watchdog-running", "step:check-inputs", "uv:sync", "step:machine", "uv:run",
        "step:prepare", "step:data-unchanged", "uv:run",
        "step:watchdog-running", "step:check-inputs", "uv:sync", "uv:run", "step:machine",
        "uv:run", "step:plan", "step:export",
    ]  # fmt: skip
    uv = [c for c in calls(tmp) if c.startswith("uv:")]
    assert uv[:3] == ["uv:sync --locked --extra cu132", "uv:run --no-sync pytest -q",
                      "uv:run --no-sync python scripts/check_env.py"]  # fmt: skip
    assert uv[4] == f"uv:run --no-sync seqrec export --check-reads --runs-dir {home}/runs"
    assert uv[5].startswith(f"uv:run --no-sync seqrec export --runs-dir {home}/runs --out-dir ")
    setup = [c for c in calls(tmp) if c.startswith("step:") and "TASK=setup" in c]
    run = [c for c in calls(tmp) if c.startswith("step:") and "TASK=run" in c]
    assert len(setup) == 5 and len(run) == 5
    assert all("SETUP_DATASETS=toys-and-games " in c and "PLAN= HOURS= " in c for c in setup)
    assert all("PLAN=rq4-pilot-toys-and-games.toml HOURS=2 SETUP_DATASETS= " in c for c in run)
    for c in setup + run:
        assert "GITHUB_REF=refs/heads/main" in c
        assert "key= " in c  # the machine's key reaches no step
        assert c.endswith("pod=pod9 at=4102444800")  # read from the container's start
    out = home / "out" / commit
    assert (out / "status").read_text(encoding="utf-8") == "success done\n"
    assert (out / "env" / "check_env_x.json").exists()
    assert (out / "runs" / "b1.csv").read_text(encoding="utf-8") == "run_id\n"
    assert (tmp / "stop-request").exists()


def test_the_machine_is_kept_until_the_outputs_have_been_read(pod):
    """The outputs are on the volume and are read through exec while the machine runs: the
    job asks for its deletion once `fetched` appears beside them, or after HOLD_SECONDS."""
    tmp, start, commit, _ = pod
    out = tmp / "home" / "out" / commit
    job = start(background=True, HOLD_SECONDS="60", HOLD_CHECK_SECONDS="0.1")
    try:
        end = time.monotonic() + 30
        while not (out / "status").exists() and time.monotonic() < end:
            time.sleep(0.05)
        assert (out / "status").read_text(encoding="utf-8") == "success done\n"
        time.sleep(1)
        assert job.poll() is None and not (tmp / "stop-request").exists()
        (out / "fetched").touch()
        assert job.wait(timeout=10) == 0
        assert (tmp / "stop-request").exists()
    finally:
        job.kill()
    held = start(HOLD_SECONDS="0.3", HOLD_CHECK_SECONDS="0.1")  # nobody reads: it stops anyway
    assert held.returncode == 0 and (tmp / "stop-request").exists()


def test_a_failing_step_ends_the_job_there_and_asks_for_the_machines_deletion(pod):
    """Another CPU fails the machine step (METHODS 9.4): no test, data or run follows."""
    tmp, start, commit, _ = pod
    result = start(FAIL_STEP="machine")
    assert result.returncode == 1
    assert calls(tmp)[-1].startswith("step:machine TASK=setup")
    assert not [c for c in calls(tmp) if "pytest" in c or "step:prepare" in c]
    out = tmp / "home" / "out" / commit
    assert (out / "status").read_text(encoding="utf-8") == "failure machine\n"
    assert (tmp / "stop-request").exists()


@pytest.mark.parametrize("which", ["off main", "unknown", "short"])
def test_only_a_full_commit_id_on_main_is_run(pod, which):
    tmp, start, on_main, off_main = pod
    commit = {"off main": off_main, "unknown": "0" * 40, "short": on_main[:12]}[which]
    result = start(commit)
    assert result.returncode == 1
    assert calls(tmp) == []
    if which == "short":
        assert not (tmp / "stop-request").exists()  # refused before the job begins
    else:
        assert (tmp / "stop-request").exists()
        status = (tmp / "home" / "out" / commit / "status").read_text(encoding="utf-8")
        assert status == "failure checkout\n"


def test_a_job_the_watchdog_would_not_count_is_refused_before_it_begins(pod):
    """pod_start.sh counts a job by its command line; started from elsewhere, the job would be
    cut at the idle limit."""
    tmp, start, _, _ = pod
    elsewhere = tmp / "elsewhere.sh"
    shutil.copy(SCRIPT, elsewhere)
    result = start(path=elsewhere)
    assert result.returncode == 1
    assert "start this job as: bash" in result.stderr
    assert calls(tmp) == [] and not (tmp / "stop-request").exists()


def test_a_second_job_is_refused_while_one_runs(pod):
    tmp, start, commit, _ = pod
    with (tmp / "lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = start()
    assert result.returncode == 1
    assert "another job runs" in result.stderr
    assert calls(tmp) == [] and not (tmp / "stop-request").exists()
    assert not (tmp / "home" / "out" / commit).exists()


def test_the_watchdog_counts_the_job_by_the_path_it_is_started_from():
    """The path pod_start.sh looks for and the one this script requires are the same."""
    watchdog = (SCRIPT.parent / "pod_start.sh").read_text(encoding="utf-8")
    assert 'pgrep -of "^bash /run/seqrec-pod-job\\.sh( |\\$)"' in watchdog
    assert "POD_JOB=${POD_JOB:-/run/seqrec-pod-job.sh}" in SCRIPT.read_text(encoding="utf-8")


def test_the_job_installs_the_uv_the_bootstrap_and_ci_install():
    def version(name: str) -> str:
        text = (SCRIPT.parent / name).read_text(encoding="utf-8")
        return next(line.split("=")[1].split()[0] for line in text.splitlines()
                    if line.startswith("UV_VERSION="))  # fmt: skip

    assert version("pod_job.sh") == version("pod_bootstrap.sh")
