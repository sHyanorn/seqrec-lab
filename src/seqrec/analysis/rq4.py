"""RQ4's analysis (D084): which runs count, the hypothesis at the primary points, and the
descriptive tables of recall@10, the NDCG change and latency, from the files of results/rq4.

A run counts when its reproduction record passed, it has a row at every search point, its
IndexFlatIP NDCG@10 equals the exact value within 1e-4 and its query vectors give `scores()`
within 1e-5; `seqrec rq4 measure` stops on the last two, and they are checked here again from
the committed values. A run of the batch files that does not count is named in readings.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from seqrec.analysis.families import STUDIED
from seqrec.data.stats import write_csv
from seqrec.rq4.hypothesis import ARMS, MARGIN, pairs, reading
from seqrec.rq4.latency import MEASURES
from seqrec.rq4.runs import FLAT_TOLERANCE, SCORE_TOLERANCE
from seqrec.rq4.search import KINDS, primary_point, search_points

TABLES = ("checks", "points", "intervals", "readings", "latency_summary")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def expected_runs(runs_dir: Path) -> dict[str, tuple[str, str]]:
    """run_id -> (dataset, arm) of the leave-one-out final runs of A1 to A4 without shuffling
    in the batch files of the studied datasets (D084)."""
    out = {}
    for d in STUDIED:
        for r in read(runs_dir / f"m3-final-{d}.csv"):
            if (r["split"], r["shuffle"], r["phase"]) == ("loo", "none", "final") and (
                r["arm"] in ARMS
            ):
                out[r["run_id"]] = (d, r["arm"])
    return out


def counted(rows: list[dict], reproduction: list[dict], expected: dict) -> tuple[set, list]:
    """The run ids that count, and those of `expected` that do not."""
    passed = {r["run_id"] for r in reproduction if r["passed"] == "True"}
    by_run: dict[str, list[dict]] = {}
    for r in rows:
        by_run.setdefault(r["run_id"], []).append(r)
    unknown = set(by_run) - set(expected)
    if unknown:
        raise ValueError(f"runs.csv holds runs outside the batch files: {sorted(unknown)}")
    good = set()
    for run_id, mine in by_run.items():
        points = sorted((r["index"], int(r["param"])) for r in mine)
        if run_id not in passed or points != sorted(search_points(int(mine[0]["items"]))):
            continue
        (flat,) = [r for r in mine if r["index"] == "flat"]  # one row per point, checked above
        if (
            abs(float(flat["ndcg@10"]) - float(flat["exact_ndcg@10"])) <= FLAT_TOLERANCE
            and float(flat["score_gap"]) <= SCORE_TOLERANCE
        ):
            good.add(run_id)
    return good, sorted(set(expected) - good)


def _sd(values: list[float]) -> float | str:
    return float(np.std(values, ddof=1)) if len(values) > 1 else ""


def checks(rows: list[dict], reproduction: list[dict], good: set) -> list[dict]:
    """Per dataset, the checks of D084 over the runs that count."""
    out = []
    for d in STUDIED:
        rep = [r for r in reproduction if r["dataset"] == d and r["run_id"] in good]
        flat = [
            r for r in rows if (r["dataset"], r["index"]) == (d, "flat") and r["run_id"] in good
        ]
        out.append({
            "dataset": d,
            "runs": len(rep),
            "largest_validation_difference": max(abs(float(r["difference"])) for r in rep),
            "flat_recall@10_min": min(float(r["recall@10"]) for r in flat),
            "largest_flat_ndcg_difference": max(
                abs(float(r["ndcg@10"]) - float(r["exact_ndcg@10"])) for r in flat
            ),
            "largest_score_gap": max(float(r["score_gap"]) for r in flat),
        })  # fmt: skip
    return out


def points(rows: list[dict], good: set) -> list[dict]:
    """Per dataset, search point and arm: recall@10, the NDCG change and the share of short
    lists over the runs that count, mean and sample standard deviation."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["run_id"] in good:
            groups.setdefault((r["dataset"], r["index"], int(r["param"]), r["arm"]), []).append(r)
    out = []
    for d in STUDIED:
        for kind in KINDS:
            params = sorted({p for (d_, k, p, _) in groups if (d_, k) == (d, kind)})
            for p in params:
                for a in ARMS:
                    mine = groups.get((d, kind, p, a))
                    if not mine:
                        continue
                    (dim,) = {int(r["dim"]) for r in mine}
                    recall = [float(r["recall@10"]) for r in mine]
                    delta = [float(r["delta_ndcg@10"]) for r in mine]
                    short = [float(r["short_list_share"]) for r in mine]
                    out.append({
                        "dataset": d, "index": kind, "param": p,
                        "primary": p == primary_point(kind, int(mine[0]["items"])),
                        "arm": a, "dim": dim, "runs": len(mine),
                        "recall@10_mean": float(np.mean(recall)), "recall@10_sd": _sd(recall),
                        "delta_ndcg@10_mean": float(np.mean(delta)),
                        "delta_ndcg@10_sd": _sd(delta),
                        "exact_ndcg@10_mean": float(np.mean([float(r["exact_ndcg@10"])
                                                             for r in mine])),
                        "short_list_share_max": max(short),
                    })  # fmt: skip
    return out


def position(low: float | None, high: float | None, margin: float = MARGIN) -> str:
    """Where a pair's interval lies against +-margin, unrounded, as the readings use it."""
    if low is None:
        return "no interval"
    if low > margin:
        return "above"
    if high < -margin:
        return "below"
    if low >= -margin and high <= margin:
        return "within"
    return "crosses"


def hypothesis(rows: list[dict], good: set, left_out: dict[str, list]) -> tuple[list, list]:
    """The intervals of the 6 pairs and the reading, per dataset and index at its primary
    point (D084); `left_out` names each dataset's runs that do not count."""
    intervals, readings = [], []
    for d in STUDIED:
        for kind in ("hnsw", "ivf"):
            mine = [r for r in rows if (r["dataset"], r["index"], r["primary"]) == (d, kind, "True")
                    and r["run_id"] in good]  # fmt: skip
            (param,) = {int(r["param"]) for r in mine}
            recall = {a: [float(r["recall@10"]) for r in mine if r["arm"] == a] for a in ARMS}
            found = pairs(recall)
            for p in found:
                a, b = recall[p["arm_a"]], recall[p["arm_b"]]
                intervals.append({
                    "dataset": d, "index": kind, "param": param,
                    "arm_a": p["arm_a"], "arm_b": p["arm_b"], "n_a": len(a), "n_b": len(b),
                    "difference": float(np.mean(a) - np.mean(b)) if a and b else "",
                    "low": "" if p["low"] is None else p["low"],
                    "high": "" if p["high"] is None else p["high"],
                    "position": position(p["low"], p["high"]),
                })  # fmt: skip
            readings.append({
                "dataset": d, "index": kind, "param": param, "reading": reading(found),
                "runs": " ".join(str(len(recall[a])) for a in ARMS),
                "left_out": " ".join(left_out[d]),
            })  # fmt: skip
    return intervals, readings


def latency_summary(latency: list[dict], good: set) -> list[dict]:
    """Per dataset and index at its primary point: each measure's median, lowest and highest
    value over the runs that count, and the largest spread over rounds of any run and
    measure."""
    out = []
    for d in STUDIED:
        for kind in KINDS:
            mine = [r for r in latency if (r["dataset"], r["index"]) == (d, kind)
                    and r["run_id"] in good]  # fmt: skip
            (param,) = {int(r["param"]) for r in mine}
            dims = [int(r["dim"]) for r in mine]
            row = {"dataset": d, "index": kind, "param": param, "runs": len(mine),
                   "dim_min": min(dims), "dim_max": max(dims)}  # fmt: skip
            for m in MEASURES:
                values = [float(r[m]) for r in mine]
                row |= {f"{m}_median": float(np.median(values)), f"{m}_min": min(values),
                        f"{m}_max": max(values)}  # fmt: skip
            spreads = [float(r[m.rsplit("_", 1)[0] + "_spread"]) for r in mine for m in MEASURES]
            out.append(row | {"largest_spread": max(spreads)})
    return out


def analyze(rq4_dir: Path, runs_dir: Path, out_dir: Path) -> str:
    """Write the tables of TABLES to `out_dir`; return the readings as text."""
    rows = read(rq4_dir / "runs.csv")
    reproduction = read(rq4_dir / "reproduction.csv")
    expected = expected_runs(runs_dir)
    good, left_out = counted(rows, reproduction, expected)
    by_dataset = {d: [r for r in left_out if expected[r][0] == d] for d in STUDIED}
    intervals, readings = hypothesis(rows, good, by_dataset)
    tables = {
        "checks": checks(rows, reproduction, good),
        "points": points(rows, good),
        "intervals": intervals,
        "readings": readings,
        "latency_summary": latency_summary(read(rq4_dir / "latency.csv"), good),
    }
    for name in TABLES:
        write_csv(out_dir / f"{name}.csv", tables[name])
    lines = [f"{r['dataset']} {r['index']} {r['param']}: {r['reading']}" for r in readings]
    if left_out:
        lines.append(f"left out: {' '.join(left_out)}")
    return "\n".join(lines)
