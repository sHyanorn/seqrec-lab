"""An RQ3 session on one Pod (METHODS 9.2, 9.4).

A session file in `configs/rq3/` lists conditions grouped into comparisons. The session runs
each comparison's 5 rounds in turn, every condition once per round in an order drawn per
round, one process per repeat (`seqrec.rq3.repeat`). This process samples NVML at 10 Hz for
the whole session and keeps no CUDA context. After the last round, repeats with a hardware
event or a median SM clock more than 5% from the session's median are excluded and rerun once,
in a drawn order. Everything is written as it happens, so a job that stops can be resumed on
the same Pod; another Pod is refused.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pynvml
import torch

from seqrec.data.stats import write_csv
from seqrec.rq3.workload import Cell
from seqrec.runner.run import cpu_allocation
from seqrec.telemetry import _nvml, nvml_static, read_sample

ROUNDS = 5  # METHODS 9.2
SAMPLE_INTERVAL_S = 0.1  # 10 Hz
LOAD_S = 180.0  # steady state: continuous load before the first repeat of every job
CLOCK_LIMIT = 0.05
COOL_MARGIN_C = 5.0
IDLE_STABLE_S = 60.0  # idle temperature: the median of a minute that varies by at most 1 °C
IDLE_RANGE_C = 1.0
IDLE_TIMEOUT_S = 1800.0
COOL_TIMEOUT_S = 1200.0
REPEAT_TIMEOUT_S = 3600.0
HARDWARE = {
    "hw_slowdown": pynvml.nvmlClocksEventReasonHwSlowdown,
    "hw_thermal": pynvml.nvmlClocksEventReasonHwThermalSlowdown,
    "hw_power_brake": pynvml.nvmlClocksEventReasonHwPowerBrakeSlowdown,
}
SW_THERMAL = pynvml.nvmlClocksEventReasonSwThermalSlowdown
SESSION_KEYS = {"name", "regime", "seed", "rounds", "window_min_s", "window_min_steps"}
CONDITION_KEYS = {"comparison", "name", "measure", "extras", "fallback", "reason"}


class SessionError(RuntimeError):
    pass


def load_config(path: Path) -> dict:
    """The session file, checked: known keys only, one regime, unique condition names within
    a comparison, and measurements that fit the regime."""
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode("utf-8"))
    session, conditions = config.get("session", {}), config.get("condition", [])
    unknown = set(config) - {"session", "condition"} | set(session) - SESSION_KEYS
    if unknown or not conditions:
        raise SessionError(f"{path}: unknown keys {sorted(unknown)} or no [[condition]]")
    if session.get("regime") not in ("steady", "cool"):
        raise SessionError(f"{path}: regime must be steady or cool")
    seen = set()
    for c in conditions:
        cell = {k: v for k, v in c.items() if k not in CONDITION_KEYS}
        Cell.from_dict(cell)
        if (c["comparison"], c["name"]) in seen:
            raise SessionError(f"{path}: {c['comparison']}/{c['name']} listed twice")
        seen.add((c["comparison"], c["name"]))
        cool = session["regime"] == "cool"
        measure = c.get("measure")
        if measure not in ("window", "short", "cool") or (measure == "cool") != cool:
            raise SessionError(f"{path}: measure {measure!r} in a {session['regime']} session")
    return {
        "session": {"rounds": ROUNDS} | session,
        "condition": conditions,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def comparisons(config: dict) -> dict[str, list[dict]]:
    """Conditions by comparison, in the order of the file."""
    out: dict[str, list[dict]] = {}
    for c in config["condition"]:
        out.setdefault(c["comparison"], []).append(c)
    return out


def draw_plan(config: dict) -> list[dict]:
    """Comparison by comparison, `rounds` rounds, each holding every condition once in an
    order drawn for that round (METHODS 9.4)."""
    rng = np.random.default_rng(config["session"]["seed"])
    plan = []
    for comparison, conds in comparisons(config).items():
        for r in range(1, config["session"]["rounds"] + 1):
            for i in rng.permutation(len(conds)):
                name = conds[int(i)]["name"]
                plan.append(_repeat(comparison, name, r, 1))
    return plan


def _repeat(comparison: str, condition: str, round_: int, attempt: int) -> dict:
    return {
        "id": f"{comparison}/{condition}/r{round_}/a{attempt}",
        "comparison": comparison,
        "condition": condition,
        "round": round_,
        "attempt": attempt,
    }


def spec_for(config: dict, repeat: dict) -> dict:
    cond = next(
        c
        for c in config["condition"]
        if (c["comparison"], c["name"]) == (repeat["comparison"], repeat["condition"])
    )
    s = config["session"]
    spec = {
        "id": repeat["id"],
        "cell": {k: v for k, v in cond.items() if k not in CONDITION_KEYS},
        "measure": cond["measure"],
        "extras": cond.get("extras", []),
        "fallback": cond.get("fallback", False),
    }
    if "window_min_s" in s or "window_min_steps" in s:
        spec["window"] = {k: s[f"window_{k}"] for k in ("min_s", "min_steps") if f"window_{k}" in s}
    return spec


def window_samples(samples: list[dict], start: float, end: float) -> list[dict]:
    return [s for s in samples if start <= s["t"] <= end]


def median_sm(samples: list[dict]) -> float | None:
    sm = [s["sm_mhz"] for s in samples if isinstance(s.get("sm_mhz"), int | float)]
    return statistics.median(sm) if sm else None


def judge(samples: list[dict], regime_sm: float, cool: bool) -> list[str]:
    """Why a repeat is excluded (METHODS 9.2); empty when it stands. A repeat without a
    readable clock or event sample cannot be judged and is excluded as well."""
    reasons = [s["reasons"] for s in samples if isinstance(s.get("reasons"), int)]
    sm = median_sm(samples)
    out = []
    if sm is None or not reasons:
        out.append("no samples")
    out += [label for label, bit in HARDWARE.items() if any(r & bit for r in reasons)]
    if cool and any(r & SW_THERMAL for r in reasons):
        out.append("sw_thermal")
    if sm is not None and abs(sm - regime_sm) / regime_sm > CLOCK_LIMIT:
        out.append("clock")
    return out


def regime_median(results: list[dict], samples: list[dict]) -> float:
    """The median, over the session's first-pass repeats, of each repeat's median SM clock."""
    medians = [
        m
        for r in results
        if r["attempt"] == 1 and r["status"] == "ok"
        if (m := median_sm(window_samples(samples, r["t_start"], r["t_end"]))) is not None
    ]
    if not medians:
        raise SessionError("no repeat has an SM clock sample; exclusions cannot be judged")
    return statistics.median(medians)


def exclusions(results: list[dict], samples: list[dict], regime_sm: float, cool: bool):
    """{repeat id: reasons} for every measured repeat."""
    return {
        r["id"]: judge(window_samples(samples, r["t_start"], r["t_end"]), regime_sm, cool)
        for r in results
        if r["status"] == "ok"
    }


def draw_reruns(excluded_first: list[dict], seed: int) -> list[dict]:
    """Each excluded first-pass repeat once more, after the last round, in a drawn order."""
    rng = np.random.default_rng([seed, 1])
    order = rng.permutation(len(excluded_first))
    return [
        _repeat(r["comparison"], r["condition"], r["round"], 2)
        for r in (excluded_first[int(i)] for i in order)
    ]


def used_values(config: dict, results: list[dict], reasons: dict[str, list[str]]):
    """{(comparison, condition): (status, step times that count, their repeat ids)}. In each
    round the first attempt counts when it stands, else its rerun. A condition with a round
    whose rerun is excluded as well is "not tested" (D077); "unsupported" when its backend or
    compilation did not run; "incomplete" while a round is missing."""
    by_id = {r["id"]: r for r in results}
    rounds = config["session"]["rounds"]
    table = {}
    for comparison, conds in comparisons(config).items():
        for c in conds:
            stem = [f"{comparison}/{c['name']}/r{k}" for k in range(1, rounds + 1)]
            if any(
                by_id.get(f"{s}/a1", {}).get("status") in ("unsupported", "skipped") for s in stem
            ):
                table[comparison, c["name"]] = ("unsupported", [], [])
                continue
            picks, status = [], "ok"
            for s in stem:
                first, second = by_id.get(f"{s}/a1"), by_id.get(f"{s}/a2")
                pick = first if first is not None and not reasons.get(first["id"]) else second
                if first is None or pick is None:
                    status = "incomplete" if status == "ok" else status
                elif pick["status"] != "ok" or reasons.get(pick["id"]):
                    status = "not tested"
                else:
                    picks.append(pick)
            if status != "ok":
                table[comparison, c["name"]] = (status, [], [])
            else:
                table[comparison, c["name"]] = (
                    status,
                    [p["step_s"] for p in picks],
                    [p["id"] for p in picks],
                )
    return table


class NvmlLog(threading.Thread):
    """Samples NVML at 10 Hz for the whole session into `nvml.jsonl`, with monotonic times
    that the repeat processes share."""

    def __init__(self, path: Path, interval_s: float = SAMPLE_INTERVAL_S):
        super().__init__(daemon=True)
        self.nv, self.handle = _nvml()
        if self.nv is None:
            raise SessionError(f"NVML is not available ({self.handle}); exclusions need it")
        self.path, self.interval_s = path, interval_s
        self.last: dict | None = None
        self._stop_event = threading.Event()

    def run(self) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            while not self._stop_event.is_set():
                sample = {"t": time.monotonic()} | read_sample(self.nv, self.handle)
                f.write(json.dumps(sample) + "\n")
                f.flush()
                self.last = sample
                self._stop_event.wait(self.interval_s)

    def latest(self) -> dict | None:
        return self.last

    def processes(self) -> list[int]:
        """Processes holding the GPU; this one holds no CUDA context."""
        procs = self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
        return [p.pid for p in procs]

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


def run_process(spec: dict) -> dict:
    """One repeat in its own Python process."""
    with tempfile.TemporaryDirectory() as tmp:
        spec_path, result_path = Path(tmp, "spec.json"), Path(tmp, "result.json")
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        cmd = [sys.executable, "-m", "seqrec.rq3.repeat", str(spec_path), str(result_path)]
        subprocess.run(cmd, check=True, timeout=REPEAT_TIMEOUT_S)
        return json.loads(result_path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    complete = text.rfind("\n") + 1
    text = text[:complete]  # drops a last line that is still being written
    return [json.loads(line) for line in text.splitlines() if line]


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value) + "\n")


def _cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if not path.exists():
        return ""
    names = [
        ln.split(":", 1)[1].strip()
        for ln in path.read_text().splitlines()
        if ln.startswith("model name")
    ]
    return names[0] if names else ""


def _boot_id() -> str:
    """The kernel's id of this boot: monotonic times of two boots are not comparable."""
    path = Path("/proc/sys/kernel/random/boot_id")
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def machine() -> dict:
    return {
        "pod": os.environ.get("RUNPOD_POD_ID", ""),
        "boot": _boot_id(),
        "cpu_model": _cpu_model(),
        "cpu_count": list(cpu_allocation()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": nvml_static(),
    }


class Session:
    def __init__(
        self,
        config: dict,
        out: Path,
        runner: Callable[[dict], dict] = run_process,
        sampler_factory=NvmlLog,
        machine_info: Callable[[], dict] = machine,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.config, self.out = config, out
        self.runner, self.sampler_factory = runner, sampler_factory
        self.machine_info, self.now, self.sleep = machine_info, now, sleep
        self.cool = config["session"]["regime"] == "cool"

    def path(self, name: str) -> Path:
        return self.out / name

    def _info(self) -> dict:
        """Session facts; a resumed session must be on the same Pod with the same file."""
        here = self.machine_info()
        path = self.path("session.json")
        if path.exists():
            info = json.loads(path.read_text(encoding="utf-8"))
            if info["sha256"] != self.config["sha256"]:
                raise SessionError("the session file changed since the session started")
            if info["machine"]["pod"] != here["pod"]:
                raise SessionError(
                    f"session started on Pod {info['machine']['pod']!r}, this is "
                    f"{here['pod']!r}: times of two Pods are never compared (METHODS 9.4)"
                )
            if info["machine"].get("boot") != here.get("boot"):
                raise SessionError(
                    "the machine restarted since the session started: its monotonic times "
                    "would mix with the new ones"
                )
            return info
        return {"sha256": self.config["sha256"], "machine": here, "jobs": []}

    def _save_info(self, info: dict) -> None:
        self.path("session.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    def run(self) -> dict:
        self.out.mkdir(parents=True, exist_ok=True)
        info = self._info()
        config_path = self.path("config.json")
        if not config_path.exists():
            config_path.write_text(json.dumps(self.config, indent=1), encoding="utf-8")
        plan_path = self.path("plan.json")
        if not plan_path.exists():
            plan_path.write_text(json.dumps(draw_plan(self.config)), encoding="utf-8")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        sampler = self.sampler_factory(self.path("nvml.jsonl"))
        sampler.start()
        try:
            job = {"start": self.now()}
            info["jobs"].append(job)
            self._save_info(info)
            if self.cool:
                if "idle_temp_c" not in info:
                    info["idle_temp_c"] = self._idle(sampler)
                    self._save_info(info)
            else:
                job["load"] = self.runner({"kind": "load", "seconds": LOAD_S})
                self._save_info(info)
            self._run_all(plan, sampler, info)
            reruns = self._reruns()
            self._run_all(reruns, sampler, info)
        finally:
            sampler.stop()
        return self.finish()

    def _run_all(self, repeats: list[dict], sampler, info: dict) -> None:
        results_path = self.path("results.jsonl")
        done = {r["id"]: r for r in read_jsonl(results_path)}
        unsupported = {
            (r["comparison"], r["condition"]) for r in done.values() if r["status"] == "unsupported"
        }
        for rep in repeats:
            if rep["id"] in done:
                continue
            if (rep["comparison"], rep["condition"]) in unsupported:
                result = rep | {"status": "skipped", "error": "unsupported in an earlier round"}
            else:
                if self.cool:
                    self._wait_cool(sampler, info["idle_temp_c"])
                others = getattr(sampler, "processes", lambda: [])()
                if others:
                    raise SessionError(f"the GPU is in use by processes {others} (METHODS 9.4)")
                result = rep | self.runner(spec_for(self.config, rep))
                if result["status"] == "unsupported":
                    unsupported.add((rep["comparison"], rep["condition"]))
            append_jsonl(results_path, result)
            done[rep["id"]] = result

    def _reruns(self) -> list[dict]:
        path = self.path("reruns.json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        results = read_jsonl(self.path("results.jsonl"))
        samples = read_jsonl(self.path("nvml.jsonl"))
        regime = regime_median(results, samples)
        reasons = exclusions(results, samples, regime, self.cool)
        excluded = [r for r in results if r["attempt"] == 1 and reasons.get(r["id"])]
        reruns = draw_reruns(excluded, self.config["session"]["seed"])
        path.write_text(json.dumps(reruns), encoding="utf-8")
        return reruns

    def _idle(self, sampler) -> float:
        """The GPU's idle temperature, read before any load of the session."""
        temps: deque[tuple[float, float]] = deque()
        start = self.now()
        while (t := self.now()) - start < IDLE_TIMEOUT_S:
            last = sampler.latest()
            if last is not None and isinstance(last.get("temp_c"), int | float):
                temps.append((t, last["temp_c"]))
                while temps[0][0] < t - IDLE_STABLE_S:
                    temps.popleft()
                values = [v for _, v in temps]
                if t - start >= IDLE_STABLE_S and max(values) - min(values) <= IDLE_RANGE_C:
                    return statistics.median(values)
            self.sleep(1.0)
        raise SessionError(f"temperature not stable within {IDLE_TIMEOUT_S:.0f} s")

    def _wait_cool(self, sampler, idle: float) -> None:
        start = self.now()
        while self.now() - start < COOL_TIMEOUT_S:
            last = sampler.latest()
            temp = last.get("temp_c") if last else None
            if isinstance(temp, int | float) and temp <= idle + COOL_MARGIN_C:
                return
            self.sleep(1.0)
        raise SessionError(f"GPU did not cool to {idle + COOL_MARGIN_C} °C")

    def finish(self) -> dict:
        """`repeats.csv` (every attempt, its exclusion reasons and whether it counts) and
        `conditions.csv` (status and the step times that count)."""
        results = read_jsonl(self.path("results.jsonl"))
        samples = read_jsonl(self.path("nvml.jsonl"))
        measured = [r for r in results if r["status"] == "ok"]
        regime = regime_median(results, samples) if measured else None
        reasons = exclusions(results, samples, regime, self.cool) if measured else {}
        table = used_values(self.config, results, reasons)
        counted = {i for _, _, ids in table.values() for i in ids}
        rows = []
        for r in results:
            window = window_samples(samples, r["t_start"], r["t_end"]) if "t_start" in r else []
            rows.append(
                {
                    "id": r["id"],
                    "comparison": r["comparison"],
                    "condition": r["condition"],
                    "round": r["round"],
                    "attempt": r["attempt"],
                    "status": r["status"],
                    "key": r.get("key", ""),
                    "loss_run": r.get("loss_run", ""),
                    "step_s": r.get("step_s", ""),
                    "samples": len(window),
                    "median_sm_mhz": median_sm(window) or "",
                    "excluded": "; ".join(reasons.get(r["id"], [])),
                    "counts": r["id"] in counted,
                }
            )
        write_csv(self.path("repeats.csv"), rows)
        cond_rows = [
            {
                "comparison": c,
                "condition": n,
                "status": status,
                "step_s": " ".join(repr(v) for v in values),
            }
            for (c, n), (status, values, _) in table.items()
        ]
        write_csv(self.path("conditions.csv"), cond_rows)
        summary = {"regime_median_sm_mhz": regime, "conditions": len(cond_rows)}
        self.path("summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return summary


WALL_LIMIT = 0.01  # CUDA-event time of a window against host time around it (D073)


def proof_problems(directory: Path) -> list[str]:
    """What the proof sessions must show before a timed session runs on a Pod: every window
    timed by CUDA events within 1% of the host clock, the plain cell too large for the card
    run as chunked, NVML samples in every measured repeat, an attention share between 0 and 1,
    and no repeat that failed to run."""
    results = read_jsonl(directory / "results.jsonl")
    packed = directory / "nvml.jsonl.gz"
    if not (directory / "nvml.jsonl").exists() and packed.exists():
        lines = gzip.decompress(packed.read_bytes()).decode("utf-8").splitlines()
        samples = [json.loads(line) for line in lines if line]
    else:
        samples = read_jsonl(directory / "nvml.jsonl")
    problems = []
    for r in results:
        rid = r["id"]
        if r["status"] not in ("ok", "unsupported", "skipped"):
            problems.append(f"{rid}: status {r['status']}")
            continue
        if r["status"] != "ok":
            continue
        if not window_samples(samples, r["t_start"], r["t_end"]):
            problems.append(f"{rid}: no NVML sample")
        if "window" in r:
            w = r["window"]
            gap = abs(w["seconds"] - w["wall_seconds"]) / w["wall_seconds"]
            if gap > WALL_LIMIT:
                problems.append(f"{rid}: CUDA events and host clock differ by {gap:.2%}")
        if r["condition"] == "plain too large" and r.get("loss_run") != "chunked":
            problems.append(f"{rid}: plain cross-entropy did not fall back to chunked")
        share = r.get("attention", {}).get("attention_share")
        if "attention" in r and not (share is not None and 0 < share < 1):
            problems.append(f"{rid}: attention share {share}")
    if not results:
        problems.append("no repeat recorded")
    return problems
