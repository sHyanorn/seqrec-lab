"""The decision rules of RQ3 (METHODS 9.3, 9.4), written before any M4 data existed.

Every interval is a percentile bootstrap, 2.5th to 97.5th percentile of 10,000 resamples,
over the 5 repeats of a condition; each condition is resampled on its own, and the statistic
is recomputed from the resampled medians. A comparison's noise is the largest spread,
(max - min) / median, among its conditions. A difference between two medians, the larger over
the smaller minus 1, that does not exceed the noise is "no difference measured" whatever its
interval. The 9.3 verdict and the 9.4 reading are reported side by side.
"""

from __future__ import annotations

import csv
import json
import statistics
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from seqrec.data.stats import write_csv

RESAMPLES = 10_000
PERCENTILES = (2.5, 97.5)
REPEATS = 5
H3A_LIMIT = 1.10  # upper bound of R below this, in all 12 configurations
H3B_LIMIT = 0.5  # lower bound of the share above this, for both N
H3C_LIMIT = 1.3  # lower bound of the throughput ratio at least this
NO_DIFFERENCE = "no difference measured"
DIFFERENCE = "difference"
NOT_DECIDED = "not decided at this precision"
HOLDS, FAILS = "holds", "does not hold"
NOT_TESTED, UNDECIDED = "not tested", "not decided"


def _five(times: Mapping[str, Sequence[float]]) -> dict[str, np.ndarray]:
    out = {name: np.asarray(v, dtype=float) for name, v in times.items()}
    wrong = {name: len(v) for name, v in out.items() if len(v) != REPEATS}
    if wrong:
        raise ValueError(f"every condition needs {REPEATS} repeats; got {wrong}")
    return out


def spread(values: Sequence[float]) -> float:
    v = np.asarray(values, dtype=float)
    return float((v.max() - v.min()) / np.median(v))


def noise(times: Mapping[str, Sequence[float]]) -> float:
    """The comparison's noise (METHODS 9.4): the largest spread among its conditions."""
    return max(spread(v) for v in times.values())


def difference(a: float, b: float) -> float:
    return max(a, b) / min(a, b) - 1


def reading(diff: float, comparison_noise: float) -> str:
    return NO_DIFFERENCE if diff <= comparison_noise else DIFFERENCE


def resampled_medians(
    times: Mapping[str, Sequence[float]], seed: int, resamples: int = RESAMPLES
) -> dict[str, np.ndarray]:
    """For each condition, the medians of `resamples` resamples of its own repeats, drawn
    independently of the other conditions."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, v in _five(times).items():
        idx = rng.integers(0, len(v), size=(resamples, len(v)))
        out[name] = np.median(v[idx], axis=1)
    return out


def interval(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(draws, PERCENTILES)
    return float(low), float(high)


def seed_of(comparison: str) -> int:
    """A fixed seed per comparison, so each interval is reproducible on its own."""
    return zlib.crc32(comparison.encode("utf-8"))


def slowest_over_fastest(medians: np.ndarray) -> np.ndarray:
    """R per resample (columns) over the backends (rows): the slowest and the fastest are
    whichever they are in that resample."""
    return medians.max(axis=0) / medians.min(axis=0)


def share(full, proxy):
    """H3b: the share of the step that output scoring and loss take."""
    return (full - proxy) / full


def throughput(fp32, bf16):
    """H3c: how many times faster bf16 trains than strict fp32."""
    return fp32 / bf16


def h3a_configuration(times: Mapping[str, Sequence[float]], seed: int) -> dict:
    """R, the slowest over the fastest median step time among the available fused backends.
    Inside every resample the slowest and the fastest are chosen again (METHODS 9.3)."""
    five = _five(times)
    if len(five) < 2:
        raise ValueError(f"H3a needs at least two fused backends; got {sorted(five)}")
    medians = {name: float(np.median(v)) for name, v in five.items()}
    r = float(slowest_over_fastest(np.array(list(medians.values()))))
    draws = np.stack(list(resampled_medians(five, seed).values()))
    low, high = interval(slowest_over_fastest(draws))
    n = noise(five)
    holds = high < H3A_LIMIT
    return {
        "statistic": r,
        "low": low,
        "high": high,
        "noise": n,
        "verdict": HOLDS if holds else FAILS,
        # 9.4: a failure that noise alone could make is not read as a difference of backends
        "reading": NOT_DECIDED if not holds and r - 1 <= n else reading(r - 1, n),
        "holds": holds,
        "fastest": min(medians, key=medians.get),
        "slowest": max(medians, key=medians.get),
    }


def h3b_size(full: Sequence[float], proxy: Sequence[float], seed: int) -> dict:
    """Share = (T_full - T_proxy) / T_full of medians; holds when its lower bound > 0.5."""
    five = _five({"full": full, "proxy": proxy})
    t_full, t_proxy = (float(np.median(five[k])) for k in ("full", "proxy"))
    d = resampled_medians(five, seed)
    low, high = interval(share(d["full"], d["proxy"]))
    n = noise(five)
    holds = low > H3B_LIMIT
    return {
        "statistic": share(t_full, t_proxy),
        "low": low,
        "high": high,
        "noise": n,
        "reading": reading(difference(t_full, t_proxy), n),
        "verdict": HOLDS if holds else FAILS,
        "holds": holds,
    }


def h3c_throughput(fp32: Sequence[float], bf16: Sequence[float], seed: int) -> dict:
    """Median step time in strict fp32 over that in bf16; holds when its lower bound is at
    least 1.3."""
    five = _five({"fp32": fp32, "bf16": bf16})
    t32, t16 = (float(np.median(five[k])) for k in ("fp32", "bf16"))
    d = resampled_medians(five, seed)
    low, high = interval(throughput(d["fp32"], d["bf16"]))
    n = noise(five)
    holds = low >= H3C_LIMIT
    return {
        "statistic": throughput(t32, t16),
        "low": low,
        "high": high,
        "noise": n,
        "reading": reading(difference(t32, t16), n),
        "verdict": HOLDS if holds else FAILS,
        "holds": holds,
    }


def combine(parts: Sequence[bool | None]) -> str:
    """A hypothesis that needs every part: one part that fails decides it; a part that was not
    tested (None) leaves it undecided otherwise (D077)."""
    if any(p is False for p in parts):
        return FAILS
    if any(p is None for p in parts):
        return UNDECIDED
    return HOLDS


def h3c(throughput_holds: bool | None, f3_equivalent: bool | None) -> str:
    """H3c holds when the throughput ratio holds and family F3 shows equivalence."""
    return combine([throughput_holds, f3_equivalent])


H3A_CONFIGS = [
    (n, length, d) for n in (3_416, 25_600) for length in (50, 100, 200) for d in (64, 128)
]
H3B_SIZES = (25_600, 100_000)


def h3a_name(n: int, length: int, d: int) -> str:
    return f"H3a N{n} L{length} d{d}"


def h3b_name(n: int) -> str:
    return f"H3b N{n}"


H3C_NAME = "H3c"


def read_session(directory: Path) -> dict:
    """A finished session's config and the status and counted step times per condition."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "conditions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (directory / "repeats.csv").open(encoding="utf-8") as f:
        counted = {r["id"] for r in csv.DictReader(f) if r["counts"] == "True"}
    results = [
        json.loads(line) for line in (directory / "results.jsonl").read_text("utf-8").splitlines()
    ]
    conditions = {
        (r["comparison"], r["condition"]): (
            r["status"],
            [float(x) for x in r["step_s"].split()],
        )
        for r in rows
    }
    extras: dict[tuple[str, str], list[dict]] = {}
    for r in results:
        if r["id"] in counted:
            extras.setdefault((r["comparison"], r["condition"]), []).append(r)
    name = f"{config['session']['name']}/{directory.name}"
    return {"config": config, "conditions": conditions, "extras": extras, "name": name}


def _extras(repeats: list[dict]) -> dict:
    """Medians over the counted repeats of the measurements beside the step time."""

    def med(values):
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else ""

    out = {"peak_allocated_bytes": med([r.get("peak_allocated_bytes") for r in repeats])}
    phases = sorted({p for r in repeats for p in r.get("phases_s", {})})
    for p in phases:
        out[f"phase_{p}_s"] = med([r.get("phases_s", {}).get(p) for r in repeats])
    if any("phases_step_s" in r for r in repeats):
        out["phases_step_s"] = med([r.get("phases_step_s") for r in repeats])
    if any("attention" in r for r in repeats):
        out["attention_share"] = med(
            [r["attention"]["attention_share"] for r in repeats if "attention" in r]
        )
    for b in sorted({b for r in repeats for b in r.get("inference_s", {})}, key=int):
        out[f"inference_b{b}_s"] = med([r.get("inference_s", {}).get(b) for r in repeats])
    return out


def _registered(session: dict, comparison: str) -> None:
    """Decision rules read only sessions run as registered: steady state, 5 rounds and the
    long window of 9.4 without overrides."""
    s = session["config"]["session"]
    measures = {
        c["measure"] for c in session["config"]["condition"] if c["comparison"] == comparison
    }
    problems = []
    if s["regime"] != "steady":
        problems.append(f"regime {s['regime']}")
    if s["rounds"] != REPEATS:
        problems.append(f"rounds {s['rounds']}")
    if "window_min_s" in s or "window_min_steps" in s:
        problems.append("window limits overridden")
    if measures != {"window"}:
        problems.append(f"measures {sorted(measures)}")
    if problems:
        raise ValueError(
            f"{session['name']}: {comparison} is not a registered measurement: {problems}"
        )


def decide(sessions: Sequence[dict], f3_equivalent: bool | None = None) -> tuple[list, list]:
    """Rows per comparison and per hypothesis from the sessions that hold the comparisons. A
    comparison found in more than one session is refused: each is made once, on one Pod."""
    found: dict[str, tuple[dict, dict]] = {}
    for session in sessions:
        names = {c for c, _ in session["conditions"]}
        for name in names:
            if name in found:
                raise ValueError(
                    f"{name} appears in {found[name][0]['name']} and {session['name']}"
                )
            cond = {n: v for (c, n), v in session["conditions"].items() if c == name}
            found[name] = (session, cond)

    def tested(name: str):
        """The step times by condition, or None with the reason it was not tested."""
        if name not in found:
            return None, "not measured"
        session, cond = found[name]
        _registered(session, name)
        statuses = {n: s for n, (s, _) in cond.items()}
        usable = {n: v for n, (s, v) in cond.items() if s == "ok"}
        bad = {n: s for n, s in statuses.items() if s not in ("ok", "unsupported")}
        if bad:
            return None, "; ".join(f"{n}: {s}" for n, s in sorted(bad.items()))
        return usable, ""

    rows, verdicts = [], {"H3a": [], "H3b": [], "H3c throughput": []}
    plan = (
        [("H3a", h3a_name(*c)) for c in H3A_CONFIGS]
        + [("H3b", h3b_name(n)) for n in H3B_SIZES]
        + [("H3c throughput", H3C_NAME)]
    )
    for hypothesis, name in plan:
        times, why = tested(name)
        if times is None:
            rows.append(
                {"hypothesis": hypothesis, "comparison": name, "verdict": NOT_TESTED, "why": why}
            )
            verdicts[hypothesis].append(None)
            continue
        need = {"H3b": {"full", "proxy"}, "H3c throughput": {"fp32", "bf16"}}.get(hypothesis, set())
        if not need <= set(times):
            rows.append(
                {"hypothesis": hypothesis, "comparison": name, "verdict": NOT_TESTED,
                 "why": f"missing {sorted(need - set(times))}"}
            )  # fmt: skip
            verdicts[hypothesis].append(None)
            continue
        seed = seed_of(name)
        if hypothesis == "H3a":
            result = h3a_configuration(times, seed)
        elif hypothesis == "H3b":
            result = h3b_size(times["full"], times["proxy"], seed)
        else:
            result = h3c_throughput(times["fp32"], times["bf16"], seed)
        verdicts[hypothesis].append(result.pop("holds"))
        conditions = " ".join(f"{n}={statistics.median(v)!r}" for n, v in sorted(times.items()))
        rows.append(
            {"hypothesis": hypothesis, "comparison": name, **result, "medians_s": conditions}
        )
    summary = [
        {"hypothesis": "H3a", "status": combine(verdicts["H3a"])},
        {"hypothesis": "H3b", "status": combine(verdicts["H3b"])},
        {"hypothesis": "H3c throughput", "status": combine(verdicts["H3c throughput"])},
        {"hypothesis": "H3c", "status": h3c(verdicts["H3c throughput"][0], f3_equivalent)},
    ]
    return rows, summary


def describe(session: dict) -> list[dict]:
    """Descriptive cells (METHODS 9.2): the median and spread of each condition's counted step
    times; the session's noise at that length is the largest spread."""
    rows = []
    for (comparison, name), (status, values) in session["conditions"].items():
        rows.append(
            {
                "session": session["name"],
                "comparison": comparison,
                "condition": name,
                "status": status,
                "median_step_s": statistics.median(values) if values else "",
                "spread": spread(values) if values else "",
            }
            | _extras(session["extras"].get((comparison, name), []))
        )
    spreads = [r["spread"] for r in rows if r["spread"] != ""]
    for r in rows:
        r["session_noise"] = max(spreads) if spreads else ""
    return rows


def analyze(directories: Sequence[Path], out_dir: Path, f3_equivalent: bool | None = None) -> str:
    sessions = [read_session(d) for d in directories]
    decision = [
        s
        for s in sessions
        if any(c["comparison"].startswith("H3") for c in s["config"]["condition"])
    ]
    rows, summary = decide(decision, f3_equivalent)
    write_csv(out_dir / "h3_comparisons.csv", rows)
    write_csv(out_dir / "h3_hypotheses.csv", summary)
    cells = [row for s in sessions if s not in decision for row in describe(s)]
    if cells:
        write_csv(out_dir / "cells.csv", cells)
    return "\n".join(f"{r['hypothesis']}: {r['status']}" for r in summary)
