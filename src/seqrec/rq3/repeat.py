"""One measured process of an RQ3 session (METHODS 9.2, 9.4).

    python -m seqrec.rq3.repeat SPEC.json RESULT.json

The spec names a cell and a measurement: `window` (the long window of 9.4, for the decision
rules), `short` (200 steps, 9.2) or `cool` (200 steps cut at 25 s, the cool-start regime), and
optionally the extra measurements `phases`, `attention` and `inference`. A spec of kind `load`
runs the steady-state warm-up instead. The result records monotonic times around everything
measured, so that the session can read the NVML samples taken meanwhile.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

from seqrec.rq3 import timing
from seqrec.rq3.workload import (
    INFERENCE_BATCHES,
    Cell,
    UnsupportedError,
    Workload,
    backend,
    inference_batch,
    is_unsupported,
    precision,
)
from seqrec.telemetry import error_text, warmup_gpu

WARMUP_STEPS = 50
WARMUP_S = 5.0  # per process; the regime's own warm-up comes first (METHODS 9.2)
COOL_MAX_S = 25.0
PROFILED_STEPS = 20
INFERENCE_WARMUP = 10


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def first_step(cell: Cell, device: torch.device, compile_fn, fallback: bool):
    """Builds the cell and runs its first step, where compilation, kernel choice and memory
    failures show. Returns the workload and the cell actually run: with `fallback`, plain
    cross-entropy that does not fit becomes chunked (METHODS 9.1)."""
    try:
        return _stepped(cell, device, compile_fn), cell
    except Exception as exc:
        oom = isinstance(exc, torch.OutOfMemoryError)
        if is_unsupported(exc) or not (oom and fallback and cell.loss == "plain"):
            _refuse(exc, cell)
    # Leaving the handler drops the traceback and with it the failed attempt's tensors.
    release(device)
    chunked = dataclasses.replace(cell, loss="chunked")
    try:
        return _stepped(chunked, device, compile_fn), chunked
    except Exception as exc:
        _refuse(exc, chunked)


def _refuse(exc: Exception, cell: Cell):
    """An unsupported backend, or any failure of a compiled cell, is "unsupported" (D072);
    any other failure is raised as it is."""
    if is_unsupported(exc):
        raise UnsupportedError(error_text(exc)) from exc
    if cell.compile:
        raise UnsupportedError(f"compile: {error_text(exc)}") from exc
    raise exc


def _stepped(cell: Cell, device: torch.device, compile_fn) -> Workload:
    work = Workload(cell, device, compile_fn)
    work.step()
    return work


def _median(values):
    return statistics.median(values) if values else None


def measure(spec: dict, device: torch.device, compile_fn=torch.compile, clock=None) -> dict:
    cell = Cell.from_dict(spec["cell"])
    kind = spec["measure"]
    if kind not in ("window", "short", "cool"):
        raise ValueError(f"measure {kind!r}: expected window, short or cool")
    clock = clock or timing.make_clock(device)
    result = {"cell": dataclasses.asdict(cell), "key": cell.key, "measure": kind}
    with precision(cell.precision), backend(cell.backend):
        try:
            work, ran = first_step(cell, device, compile_fn, spec.get("fallback", False))
        except UnsupportedError as exc:
            return result | {"status": "unsupported", "error": str(exc)}
        result["loss_run"] = ran.loss
        if kind == "cool":
            result["warmup_steps"] = timing.warm_up(work.step, 1, WARMUP_S)
        else:
            result["warmup_steps"] = timing.warm_up(work.step, WARMUP_STEPS, WARMUP_S)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        result["t_start"] = time.monotonic()
        if kind == "window":
            limits = spec.get("window", {})
            window = timing.time_window(
                work.step,
                clock,
                min_s=limits.get("min_s", timing.WINDOW_MIN_S),
                min_steps=limits.get("min_steps", timing.WINDOW_MIN_STEPS),
            )
            result["window"] = dataclasses.asdict(window)
            result["step_s"] = window.step_s
        else:
            cap = COOL_MAX_S if kind == "cool" else None
            times = timing.time_steps(work.step, clock, timing.SHORT_STEPS, max_s=cap)
            result["step_times"] = times
            result["step_s"] = _median(times)
        if device.type == "cuda":
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        for name in ("phases", "attention", "inference"):
            if name in spec.get("extras", []):
                try:
                    result |= EXTRAS[name](work, cell, clock, device)
                except torch.OutOfMemoryError as exc:
                    result.setdefault("extras_failed", {})[name] = error_text(exc)
                    work.net.train()
                    release(device)
        clock.sync()
        result["t_end"] = time.monotonic()
    return result | {"status": "ok"}


def _phases(work, cell, clock, device) -> dict:
    phases = timing.time_phases(work.phased_step, clock, timing.SHORT_STEPS)
    return {
        "phases_s": {name: _median(t) for name, t in phases.items()},
        "phases_step_s": _median([sum(t) for t in zip(*phases.values(), strict=True)]),
    }


def _attention(work, cell, clock, device) -> dict:
    if cell.compile:
        return {}
    work.label_attention(True)
    try:
        return {"attention": timing.profile_attention(work.step, PROFILED_STEPS, device)}
    finally:
        work.label_attention(False)


def _inference(work, cell, clock, device) -> dict:
    work.net.eval()
    out = {}
    for batch in INFERENCE_BATCHES:
        x = inference_batch(cell, batch, device)
        timing.warm_up(lambda x=x: work.infer(x), INFERENCE_WARMUP, 0.0)
        times = timing.time_steps(lambda x=x: work.infer(x), clock, timing.SHORT_STEPS)
        out[str(batch)] = _median(times)
    work.net.train()
    return {"inference_s": out}


# Measurements after the main one; one that runs out of memory is recorded and skipped.
EXTRAS = {"phases": _phases, "attention": _attention, "inference": _inference}


def run(spec: dict) -> dict:
    device = torch.device(spec.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    base = {"id": spec.get("id"), "pid": os.getpid(), "device": str(device)}
    if spec.get("kind") == "load":
        start = time.monotonic()
        warmup_gpu(spec["seconds"], device)
        return base | {"status": "ok", "t_start": start, "t_end": time.monotonic()}
    return base | measure(spec, device)


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m seqrec.rq3.repeat SPEC.json RESULT.json", file=sys.stderr)
        return 2
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    write_json(Path(args[1]), run(spec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
