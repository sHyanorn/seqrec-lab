"""Train one run with early stopping on validation; read test data in a separate step.

Run directory (runs/<batch>/<run_id>/):
    config.json, manifest.json   what was run, on which code and data, invariants passed
    metrics.jsonl                one line per finished epoch
    last.pt                      resume state, including the best weights so far; removed
                                 when training ends (local only)
    best.pt                      the selected weights, written when training ends; removed
                                 for tuning runs, which are never tested
    nvml.jsonl                   GPU telemetry at 1 Hz
    summary.json                 written when training ends; marks the run as trained
    test_access.jsonl, test.json written by `test_run` (phases final and anchor only)
    test_ranks.npz               every test user's rank, on the test inputs and on the shuffled
                                 ones; written by `test_run` for final runs only

Test data are read by `test_run`. `seqrec test` refuses a plan while any of its runs is
untrained (METHODS 5.5), and a final plan unless its leave-one-out seeds are those of the
committed estimate of METHODS 7.5 (D064). `seqrec seeds` gives their number and writes that
estimate, and `seqrec final-plan` writes the seeds into the plan.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from seqrec.data.invariants import check_batch_positions, check_split
from seqrec.data.registry import OWN, OWN_NAME, SPECS, is_free, label
from seqrec.data.splits import (
    EvalSplit,
    SealedOff,
    SplitSet,
    TrainSplit,
    shuffle_eval_inputs,
    shuffle_order,
)
from seqrec.data.store import load_splits
from seqrec.eval.ranking import EvalResult, NonFiniteScores, evaluate
from seqrec.eval.test_access import TestRefused, count_reads, mark_completed, read_test
from seqrec.runner.config import RunConfig, default_start_limit
from seqrec.telemetry import NvmlSampler, nvml_static, summarize_samples

REPO_ROOT = Path(__file__).resolve().parents[3]
CPU_QUOTA = Path("/sys/fs/cgroup/cpu.max")  # cgroup v2: "<quota> <period>" or "max <period>"
# cgroup v1: cpu.cfs_quota_us (-1 without a quota) and cpu.cfs_period_us in one of these
CPU_QUOTA_V1 = (Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct"))
START_FACTOR = 1.5  # D035: a run starts once validation NDCG@10 exceeds this times MostPop's
PROGRESS_EVERY_S = 30.0  # between two progress lines of a run (D102)


class Model(Protocol):
    """state_dict returns a snapshot of everything training depends on: weights, optimizer
    and any random generator the model owns. Optional attributes: `hparams` (resolved
    hyperparameters, recorded in the manifest), `sample_positions()` (full-log positions
    used by one sampled training batch, checked against the splits) and `weights()` (a
    snapshot of what inference needs, used for the best checkpoint). A model with `timed`
    set is scored with the inputs and their times (D088)."""

    def train_epoch(self, train: TrainSplit, epoch: int) -> dict: ...

    def score(self, inputs: torch.Tensor) -> torch.Tensor: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


# Factories see only the training split: validation and test data stay with the runner.
ARMS: dict[str, Callable[[RunConfig, TrainSplit, torch.device], Model]] = {}


def register_arm(name: str):
    def wrap(factory):
        ARMS[name] = factory
        return factory

    return wrap


class RunConflict(RuntimeError):
    """A run directory holds a different configuration."""


def git_commit() -> str:
    """The commit of the code, which every run record names (METHODS 11.6). Raises
    RuntimeError when the commit cannot be read."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"cannot read the git commit: `git rev-parse HEAD` in {REPO_ROOT} should print it, "
            f"found {type(exc).__name__}: {exc}"
        ) from exc
    commit = out.stdout.strip()
    if out.returncode != 0 or not commit:
        raise RuntimeError(
            f"cannot read the git commit: `git rev-parse HEAD` in {REPO_ROOT} should print it, "
            f"found return code {out.returncode}, stdout {commit!r}, stderr {out.stderr.strip()!r}"
        )
    return commit


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def run_dir_of(cfg: RunConfig, runs_dir: Path) -> Path:
    return runs_dir / cfg.batch / cfg.run_id


def _replace(tmp: Path, path: Path, attempts: int = 5) -> None:
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a virus scanner or indexer can hold a file briefly
            if attempt == attempts - 1:
                raise
            time.sleep(0.2 * 2**attempt)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())  # survives a power loss as a whole file or not at all
    _replace(tmp, path)


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def _save_ranks(path: Path, **ranks: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **{name: values.astype(np.int32) for name, values in ranks.items()})
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def _differences(config_path: Path, cfg: RunConfig) -> list[str]:
    """Fields in which a stored config.json differs from cfg, as "field stored, now new"."""
    stored = json.loads(config_path.read_text(encoding="utf-8"))
    current = json.loads(cfg.to_json())
    if "start_limit" not in stored:
        # Claimed before the start rule (D035), so trained without it. A plan written before
        # then resolves to the arm's default; one may also state 0. Either keeps it off (D040).
        same = cfg.start_limit in (0, default_start_limit(cfg.arm))
        stored["start_limit"] = cfg.start_limit if same else "absent"
    return [
        f"{k} {stored.get(k)}, now {current.get(k)}"
        for k in sorted(stored.keys() | current.keys())
        if stored.get(k) != current.get(k)
    ]


def config_conflicts(cfgs: list[RunConfig], runs_dir: Path) -> list[str]:
    """Runs whose existing directory holds a different configuration."""
    out = []
    for cfg in cfgs:
        path = run_dir_of(cfg, runs_dir) / "config.json"
        if path.exists() and _differences(path, cfg):
            out.append(cfg.run_id)
    return out


def _claim(cfg: RunConfig, run_dir: Path) -> RunConfig:
    """Create the run directory, or confirm it belongs to this exact configuration. Returns
    the configuration the run trains with: a run from before the start rule keeps it off."""
    config_path = run_dir / "config.json"
    if config_path.exists():
        if diff := _differences(config_path, cfg):
            raise RunConflict(f"{run_dir} holds a different configuration: {'; '.join(diff)}")
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        return cfg if "start_limit" in stored else replace(cfg, start_limit=0)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(config_path, cfg.to_json())
    return cfg


def _prepare_splits(cfg: RunConfig, data_dir: Path) -> tuple[SplitSet, list[str]]:
    splits, checks = load_splits(data_dir, cfg.dataset, cfg.split)
    if cfg.shuffle == "train_eval":
        splits = shuffle_order(splits, seed=cfg.seed)
        checks = checks + check_split(splits)
    if cfg.phase == "tune":
        splits = replace(splits, test=SealedOff())
    return splits, checks


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _pruning_step(epoch: int, state: dict) -> int | None:
    """Epochs since the run started, the step at which tuning compares trials (D044); None
    before the start. A run without the start rule (D035) counts from epoch 0."""
    if not state.get("started", True):
        return None
    step = epoch - (state.get("start_epoch") or 0)
    return step if step >= 0 else None


def _stop_reason(state: dict, cfg: RunConfig) -> str | None:
    if state.get("stop"):  # decided inside the loop (pruned, diverged, converged) and saved
        return state["stop"]
    started = state.get("started", True)  # runs without the start rule (D035) count as started
    if started and state["bad"] >= cfg.patience:
        return "patience"
    if not started and state["epoch"] >= cfg.start_limit:
        return "no_start"
    if state["wall_s"] >= cfg.guard_hours * 3600:
        return "guard"
    if state["epoch"] >= cfg.max_epochs:
        return "max_epochs"
    return None


def duration(seconds: float) -> str:
    """0.8 s, 45 s, 12 min or 3.4 h."""
    if seconds < 90:
        return f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def progress_line(state: dict, cfg: RunConfig, ndcg: float) -> str:
    """Where a run stands after an epoch, and the longest it can still take: to the epoch cap,
    or to the start limit while the run has not started (D035), at its mean pace so far."""
    limit = cfg.max_epochs
    if not state.get("started", True):
        limit = min(limit, cfg.start_limit)
    pace = state["wall_s"] / state["epoch"]
    left = min((limit - state["epoch"]) * pace, cfg.guard_hours * 3600 - state["wall_s"])
    return (
        f"epoch {state['epoch']} of at most {limit}, validation NDCG@10 {ndcg:.4f}, best "
        f"{state['best']:.4f} after epoch {state['best_epoch'] + 1}; {duration(pace)} per epoch, "
        f"at most {duration(max(left, 0))} left"
    )


def closing_lines(state: dict, cfg: RunConfig, stop: str) -> list[str]:
    """How a run ended: its best score, the epoch that gave it and why training stopped. A
    second line says when patience never counted (D035), since the run then used every epoch
    it was allowed and its last epochs say nothing about convergence."""
    why = {
        "patience": f"{cfg.patience} epochs without a better score",
        "max_epochs": f"the cap of {cfg.max_epochs} epochs",
        "no_start": f"the start limit of {cfg.start_limit} epochs",
        "guard": f"the limit of {cfg.guard_hours:g} hours",
        "converged": "nothing to train",
        "pruned": "pruned by its study",
        "diverged": "scores that are not finite",
    }[stop]
    if state["best_epoch"] < 0:
        return [f"no usable epoch; stopped by {stop}: {why}"]
    lines = [
        f"validation NDCG@10 {state['best']:.4f}, best after epoch {state['best_epoch'] + 1} of "
        f"{state['epoch']}; stopped by {stop}: {why}"
    ]
    if not state.get("started", True):
        ratio = state["best"] / max(state["start_reference"], 1e-12)
        lines.append(
            f"patience never counted: the best score is {ratio:.2f} times MostPop's "
            f"{state['start_reference']:.4f}, and patience counts from {START_FACTOR} times on "
            "(D035). The run could not stop early, so its length says nothing about convergence"
        )
    return lines


def _keep_metrics_before(path: Path, epoch: int) -> None:
    """Drop metric lines of epochs that will be repeated after a resume."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if json.loads(line)["epoch"] < epoch]
        _write_atomic(path, "".join(line + "\n" for line in kept))


def _weights(model: Model) -> dict:
    """What a restored checkpoint needs: inference weights if the model separates them."""
    return model.weights() if hasattr(model, "weights") else model.state_dict()


def _epoch_times(metrics_path: Path) -> dict:
    """Median seconds per epoch for training and for validation scoring."""
    lines = metrics_path.read_text(encoding="utf-8").splitlines() if metrics_path.exists() else []
    records = [json.loads(line) for line in lines]
    return {
        f"{key}_median": round(float(np.median([r[key] for r in records])), 3)
        if records else None
        for key in ("epoch_train_s", "epoch_eval_s")
    }  # fmt: skip


def release_device_memory(device: torch.device) -> None:
    """Drop unreachable objects and return the allocator's cached blocks to the driver.
    Where the driver may place memory in system RAM once device memory is full (Windows),
    cached blocks would otherwise push new allocations there (D041)."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def epoch_memory(device: torch.device) -> dict:
    """Peak memory PyTorch allocated and reserved since the last reset; the reserved peak also
    counts blocks the allocator keeps cached (D041)."""
    if device.type != "cuda":
        return {}
    return {
        "train_peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        "train_peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
    }


def _memory_peaks(metrics_path: Path) -> dict:
    """Largest per-epoch memory peaks of a run; None when its epochs recorded none."""
    lines = metrics_path.read_text(encoding="utf-8").splitlines() if metrics_path.exists() else []
    records = [json.loads(line) for line in lines]
    peaks = {}
    for key in ("train_peak_memory_gib", "train_peak_reserved_gib"):
        values = [r[key] for r in records if r.get(key) is not None]
        peaks[f"{key}_max"] = max(values) if values else None
    return peaks


def max_len_of(cfg: RunConfig) -> int:
    return cfg.max_len or SPECS[cfg.dataset].max_len


def _evaluate(model: Model, split: EvalSplit, max_len: int, device: torch.device) -> EvalResult:
    if getattr(model, "timed", False):
        return evaluate(model.score, split, max_len, device, timed=True)
    return evaluate(model.score, split, max_len, device)


def popularity_reference(cfg: RunConfig, splits: SplitSet, device: torch.device) -> float:
    """MostPop's (B1) validation NDCG@10 on the run's own splits, the level a run must beat
    by START_FACTOR before patience counts (D035)."""
    from seqrec.models.baselines import MostPop  # it imports this module to register itself

    floor = MostPop(replace(cfg, arm="mostpop", params={}), splits.train, device)
    return evaluate(floor.score, splits.validation, max_len_of(cfg), device).metrics["ndcg@10"]


def host_signature(device: torch.device) -> str:
    """GPU model, driver branch, CPU model, CPU count and data centre of this machine, as a
    description. Run times are compared only between runs made on one Pod (D046)."""
    gpu, driver = "cpu", "none"
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(device)
        driver = str(nvml_static().get("driver_version")).split(".")[0]
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        models = [x for x in cpuinfo.read_text().splitlines() if x.startswith("model name")]
        cpu = models[0].split(":", 1)[1].strip() if models else cpu
    cpus, _ = cpu_allocation()
    return " | ".join([gpu, driver, cpu, str(cpus), os.environ.get("RUNPOD_DC_ID", "")])


def cpu_allocation() -> tuple[int, str]:
    """CPUs this process may use, and where the number comes from. A container can run on
    every thread of its host and still be limited to fewer by its cgroup's quota: cgroup v2
    is read first, then cgroup v1; without a quota the count is the CPUs it may run on."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    v1 = [[d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us"] for d in CPU_QUOTA_V1]
    for source, files in [("cgroup v2", [CPU_QUOTA]), *(("cgroup v1", f) for f in v1)]:
        try:
            quota, period = " ".join(f.read_text() for f in files).split()
            if int(quota) > 0:
                cpus = min(count, math.ceil(int(quota) / int(period)))
                return cpus, f"{source} quota in {files[0].parent}: {quota} {period}"
        except (OSError, ValueError):  # no such file, or "max" in cgroup v2: no quota
            pass
    return count, f"affinity: {count}"


def execute(
    cfg: RunConfig,
    runs_dir: Path,
    data_dir: Path,
    device: torch.device,
    log=print,
    report: Callable[[int, float], bool] | None = None,
) -> dict:
    """Train until a stop rule fires and write summary.json. No test data are read here.

    `report(step, validation NDCG@10)` is called after every epoch from the run's start
    epoch on, with the epochs since then as the step; returning True stops the run as
    pruned (tuning, METHODS 5.4, D044)."""
    commit = git_commit()  # first: a run directory is not claimed for a run that cannot name it
    run_dir = run_dir_of(cfg, runs_dir)
    summary_path = run_dir / "summary.json"
    cfg = _claim(cfg, run_dir)
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    release_device_memory(device)  # blocks an earlier run of this process left cached (D041)
    seed_everything(cfg.seed)
    splits, checks = _prepare_splits(cfg, data_dir)
    if len(splits.validation) == 0:
        raise ValueError(f"{cfg.dataset}/{cfg.split}: empty validation split")
    max_len = max_len_of(cfg)
    t0 = time.perf_counter()
    model = ARMS[cfg.arm](cfg, splits.train, device)
    build_s = time.perf_counter() - t0
    if hasattr(model, "sample_positions"):
        checks = checks + check_batch_positions(splits, model.sample_positions())
    reference = popularity_reference(cfg, splits, device) if cfg.start_limit else None
    manifest = {
        "git_commit": commit,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "train_fingerprint": splits.train.fingerprint,
        "full_fingerprint": splits.full.fingerprint(),
        "hparams": getattr(model, "hparams", None),
        "invariants_passed": checks,
        "start_reference": reference,
        "hosts": [host_signature(device)],
        "pods": [os.environ.get("RUNPOD_POD_ID", "")],  # the rented machine of this session
    }
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["train_fingerprint"] != manifest["train_fingerprint"]:
            raise RunConflict(f"{run_dir}: training data changed since the run started")
        if (
            old.get("full_fingerprint", manifest["full_fingerprint"])
            != manifest["full_fingerprint"]
        ):
            raise RunConflict(f"{run_dir}: full data changed since the run started")
        manifest["sessions"] = old.get("sessions", [old["git_commit"]]) + [commit]
        manifest["hosts"] = old.get("hosts", []) + manifest["hosts"]
        manifest["pods"] = old.get("pods", []) + manifest["pods"]
    _write_atomic(manifest_path, json.dumps(manifest, indent=1))

    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "bad": 0, "train_s": 0.0, "wall_s": 0.0}
    best_weights = None
    last_path, metrics_path = run_dir / "last.pt", run_dir / "metrics.jsonl"
    if last_path.exists():
        saved = torch.load(last_path, weights_only=False)
        model.load_state_dict(saved["model"])
        best_weights, state = saved["best_model"], saved["state"]
        _set_rng_state(saved["rng"])
        log(f"[run] {cfg.run_id}: resuming at epoch {state['epoch']}")
    state.setdefault("checkpoint_s", 0.0)
    _keep_metrics_before(metrics_path, state["epoch"])
    if reference is not None and "started" not in state:  # a resumed run keeps its own
        if last_path.exists():
            raise RunConflict(f"{run_dir}: last.pt has no record of the start rule the run uses")
        state |= {"started": False, "start_reference": reference, "start_epoch": None}

    def checkpoint() -> None:
        t0 = time.perf_counter()
        _save_atomic(
            {"model": model.state_dict(), "best_model": best_weights, "state": state,
             "rng": _rng_state()},
            last_path,
        )  # fmt: skip
        state["checkpoint_s"] += time.perf_counter() - t0

    if report is not None and metrics_path.exists():  # a resumed trial re-reports its steps
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if (step := _pruning_step(record["epoch"], state)) is not None:
                report(step, record["val_ndcg@10"])

    sampler = NvmlSampler(interval_s=1.0) if device.type == "cuda" else None
    if sampler and sampler.available:
        sampler.start()
    said = -math.inf  # when the last progress line was printed
    try:
        while (stop := _stop_reason(state, cfg)) is None:
            t_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            stats = model.train_epoch(splits.train, state["epoch"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            stats |= epoch_memory(device)
            t_trained = time.perf_counter()
            try:
                val = _evaluate(model, splits.validation, max_len, device)
            except NonFiniteScores:
                state["stop"] = "diverged"
                checkpoint()  # so that a retry does not train on
                break
            t_evaluated = time.perf_counter()
            state["train_s"] += t_trained - t_start
            state["wall_s"] += t_evaluated - t_start
            ndcg = val.metrics["ndcg@10"]
            if not state.get("started", True) and ndcg > START_FACTOR * state["start_reference"]:
                state |= {"started": True, "start_epoch": state["epoch"]}
            if ndcg > state["best"]:
                state |= {"best": ndcg, "best_epoch": state["epoch"], "bad": 0}
                best_weights = _weights(model)
            else:
                state["bad"] += 1
            record = {
                "epoch": state["epoch"],
                "train_s": round(state["train_s"], 3),
                "val_ndcg@10": ndcg,
                "val_hr@10": val.metrics["hr@10"],
                "val_tie_rate": val.tie_rate,
                "epoch_train_s": round(t_trained - t_start, 3),
                "epoch_eval_s": round(t_evaluated - t_trained, 3),
            } | stats
            state["epoch"] += 1
            # Log first, then checkpoint: a crash in between resumes before this epoch, and
            # the resume drops its line before repeating it.
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
            step = _pruning_step(record["epoch"], state)
            if stats.get("converged"):  # models without training, e.g. the floor baselines
                state["stop"] = "converged"
            elif report is not None and step is not None and report(step, ndcg):
                state["stop"] = "pruned"
            checkpoint()  # with the stop decision, so that a retry does not train on
            if state.get("stop"):
                break
            if t_evaluated - said >= PROGRESS_EVERY_S:
                said = t_evaluated
                log(f"[run] {cfg.run_id}: {progress_line(state, cfg, ndcg)}")
    finally:
        samples = sampler.stop() if sampler and sampler.available else []
        if samples:
            with (run_dir / "nvml.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(s) + "\n" for s in samples)

    stop = _stop_reason(state, cfg)
    summary = {
        "run_id": cfg.run_id,
        "config": json.loads(cfg.to_json()),
        "git_commit": commit,
        "host": " + ".join(dict.fromkeys(manifest["hosts"])),  # every machine it trained on
        "pod": " + ".join(dict.fromkeys(manifest["pods"])),
        "status": "trained" if best_weights is not None else "diverged",
        "epochs": state["epoch"],
        "best_epoch": state["best_epoch"],
        "stop_reason": stop,
        "truncated": stop in ("max_epochs", "guard", "no_start"),
        "start_limit": cfg.start_limit,
        "start_reference": state.get("start_reference"),
        "start_epoch": state.get("start_epoch"),
        "train_s": round(state["train_s"], 2),
        "wall_s": round(state["wall_s"], 2),
        "checkpoint_s": round(state["checkpoint_s"], 2),  # outside wall_s; kept for budgeting
        "build_s": round(build_s, 2),  # outside wall_s; a simple model is fitted in it
    } | _epoch_times(metrics_path)
    summary |= _memory_peaks(metrics_path)
    if best_weights is not None:
        best_path = run_dir / "best.pt"
        _save_atomic(best_weights, best_path)
        model.load_state_dict(best_weights)
        t0 = time.perf_counter()
        val = _evaluate(model, splits.validation, max_len, device)
        summary["wall_s"] = round(state["wall_s"] + time.perf_counter() - t0, 2)
        summary["checkpoint_hash"] = file_hash(best_path)
        summary["validation"] = val.metrics | {"tie_rate": val.tie_rate, "users": val.users}
    nvml_path = run_dir / "nvml.jsonl"
    if sampler and sampler.available and nvml_path.exists():
        all_samples = [json.loads(x) for x in nvml_path.read_text(encoding="utf-8").splitlines()]
        summary["nvml"] = summarize_samples(sampler.nv, all_samples)
    _write_atomic(run_dir / "summary.json", json.dumps(summary, indent=1))
    # The resume state is no longer needed; tuning checkpoints are never tested (disk space).
    # Best effort: the run is complete once summary.json exists.
    for path in [last_path] + [run_dir / "best.pt"] * (cfg.phase == "tune"):
        try:
            path.unlink(missing_ok=True)
        except OSError as err:
            log(f"[run] {cfg.run_id}: could not remove {path.name} ({err})")
    for line in closing_lines(state, cfg, stop):
        log(f"[run] {cfg.run_id}: {line}")
    return summary


def test_run(
    cfg: RunConfig,
    runs_dir: Path,
    data_dir: Path,
    device: torch.device,
    log=print,
    earlier_anchor_reads: int = 0,
    earlier_final_reads: int = 0,
):
    """Read test data once for a trained final or anchor run and write test.json. A read that was
    cut before its scores were written stays the run's one read in the study. In a free plan,
    `seqrec compare` among them, it is made again (D103, D125).
    `earlier_anchor_reads` are the anchor reads of this dataset and arm made on another
    machine; the reader counts them toward its limit. `earlier_final_reads` are the final
    reads of this run made there; a final run reads test data once, wherever."""
    if cfg.phase not in ("final", "anchor"):
        raise TestRefused("only final and anchor runs are tested")
    commit = git_commit()  # before any data or record: the read record names the commit
    run_dir = run_dir_of(cfg, runs_dir)
    _claim(cfg, run_dir)
    if (run_dir / "test.json").exists():
        return json.loads((run_dir / "test.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "trained":
        raise RuntimeError(f"{cfg.run_id} has no checkpoint ({summary['status']})")
    free = is_free(cfg.batch)
    if cfg.phase == "final" and earlier_final_reads and not free:
        raise TestRefused(f"{cfg.run_id}: final run read test data on another machine. {OWN_NAME}")

    access_log = run_dir / "test_access.jsonl"
    if cfg.phase == "final" and not free and count_reads(access_log)["final"]:
        raise TestRefused(
            f"{cfg.run_id}: an earlier test read did not complete; final runs read test data "
            f"once. {OWN_NAME}"
        )

    best_path = run_dir / "best.pt"
    checkpoint_hash = file_hash(best_path)
    if checkpoint_hash != summary["checkpoint_hash"]:
        raise TestRefused(f"{cfg.run_id}: checkpoint changed after training")
    seed_everything(cfg.seed)
    splits, _ = _prepare_splits(cfg, data_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    current = {"train_fingerprint": splits.train.fingerprint,
               "full_fingerprint": splits.full.fingerprint()}  # fmt: skip
    if changed := [k for k, v in current.items() if manifest.get(k) != v]:
        raise TestRefused(f"{cfg.run_id}: data differ from training ({', '.join(changed)})")
    model = ARMS[cfg.arm](cfg, splits.train, device)
    model.load_state_dict(torch.load(best_path, weights_only=False))
    test = read_test(
        splits.test,
        phase=cfg.phase,
        log_path=access_log,
        run_id=cfg.run_id,
        git_commit=commit,
        checkpoint_hash=checkpoint_hash,
        earlier_anchor_reads=earlier_anchor_reads,
    )
    max_len = max_len_of(cfg)
    result = _evaluate(model, test, max_len, device)
    shuffled = _evaluate(
        model, shuffle_eval_inputs(test, cfg.seed, len(splits.full.items)), max_len, device
    )
    if cfg.phase == "final" or free:
        # Every user's rank, for the bootstrap over users of METHODS 7.6: a final run reads
        # test data once, so the ranks are kept now, in the run directory and in no export.
        # Written before the scores: a read that fails here stays incomplete and is reported.
        _save_ranks(
            run_dir / "test_ranks.npz", test=result.ranks, test_inputs_shuffled=shuffled.ranks
        )
    out = {
        "run_id": cfg.run_id,
        "test": result.metrics | {"tie_rate": result.tie_rate, "users": result.users},
        "test_inputs_shuffled": shuffled.metrics,
    } | label(cfg.batch)
    _write_atomic(run_dir / "test.json", json.dumps(out, indent=1))
    mark_completed(access_log, cfg.run_id)
    own = " (free plan)" if free and cfg.dataset != OWN else ""  # `compare` says so itself
    log(f"[test] {cfg.run_id}: ndcg@10 {result.metrics['ndcg@10']:.4f}{own}")
    return out
