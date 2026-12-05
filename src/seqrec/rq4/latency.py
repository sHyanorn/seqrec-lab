"""Latency of the three indexes at their primary points, descriptive (D084).

Only faiss's `search` call is timed, on query vectors computed beforehand by `seqrec rq4
measure --save-dir`. Each round measures every run and index in an order drawn for the round.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import faiss
import numpy as np

from seqrec.data.stats import write_csv
from seqrec.rq4.search import KINDS, K, faiss_threads, primary_point, search_params

SINGLE_USERS = 2000
WARMUP = 200
BATCH_USERS = 256
BATCHES = 100
ROUNDS = 3
SINGLE_THREADS = 1
BATCH_THREADS = 4
MEASURES = ("single_median_us", "single_p95_us", "batch_median_ms")


def latency_users(
    n_users: int, single: int = SINGLE_USERS, batch: int = BATCH_USERS, batches: int = BATCHES
) -> tuple[np.ndarray, np.ndarray]:
    """Validation users by position in the split: `single` distinct users, then one untimed and
    `batches` timed batches of `batch` distinct users each, from one generator seeded 0."""
    rng = np.random.default_rng(0)
    first = rng.choice(n_users, single, replace=False)
    groups = np.stack([rng.choice(n_users, batch, replace=False) for _ in range(batches + 1)])
    return first, groups


def time_single(index, kind: str, param: int, queries: np.ndarray, warmup: int = WARMUP):
    """Nanoseconds of each query searched alone on one thread, after `warmup` untimed ones."""
    params = search_params(kind, param)
    out = np.empty(len(queries), dtype=np.int64)
    with faiss_threads(SINGLE_THREADS):
        for i in range(warmup):
            index.search(queries[i : i + 1], K, params=params)
        for i in range(len(queries)):
            q = queries[i : i + 1]
            t0 = time.perf_counter_ns()
            index.search(q, K, params=params)
            out[i] = time.perf_counter_ns() - t0
    return out


def time_batches(index, kind: str, param: int, batches: np.ndarray, threads: int = BATCH_THREADS):
    """Nanoseconds of each batch after the first, which is untimed."""
    params = search_params(kind, param)
    out = np.empty(len(batches) - 1, dtype=np.int64)
    with faiss_threads(threads):
        index.search(batches[0], K, params=params)
        for i, q in enumerate(batches[1:]):
            t0 = time.perf_counter_ns()
            index.search(q, K, params=params)
            out[i] = time.perf_counter_ns() - t0
    return out


def machine() -> dict:
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        models = [x for x in cpuinfo.read_text().splitlines() if x.startswith("model name")]
        cpu = models[0].split(":", 1)[1].strip() if models else cpu
    return {
        "cpu": cpu,
        "cpus": os.cpu_count(),
        "platform": platform.platform(),
        "faiss": faiss.__version__,
        "faiss_compile_options": faiss.get_compile_options(),
        "numpy": np.__version__,
        "single_threads": SINGLE_THREADS,
        "batch_threads": BATCH_THREADS,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_latency(save_dir: Path, out_dir: Path, rounds: int = ROUNDS, log=print) -> list[dict]:
    """Measure every saved run and index in `rounds` rounds; write the rounds, the summary
    (median over rounds and spread) and the machine record to `out_dir`."""
    record = machine()
    heads = {p.name.removesuffix(".json"): json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(save_dir.glob("*.json"))}  # fmt: skip
    if not heads:
        raise FileNotFoundError(f"{save_dir} holds no saved run; run `seqrec rq4 measure`")
    entries = sorted((run_id, kind) for run_id in heads for kind in KINDS)
    raw = []
    for r in range(rounds):
        for i in np.random.default_rng(r).permutation(len(entries)):
            run_id, kind = entries[i]
            index = faiss.read_index(str(save_dir / f"{run_id}.{kind}.faiss"))
            with np.load(save_dir / f"{run_id}.queries.npz") as z:
                single, batches, n_items = z["single"], z["batches"], int(z["n_items"])
            param = primary_point(kind, n_items)
            one = time_single(index, kind, param, single, WARMUP)
            many = time_batches(index, kind, param, batches)
            raw.append(
                heads[run_id] | {
                    "round": r, "index": kind, "param": param,
                    "single_median_us": float(np.median(one) / 1e3),
                    "single_p95_us": float(np.percentile(one, 95) / 1e3),
                    "batch_median_ms": float(np.median(many) / 1e6),
                }
            )  # fmt: skip
        log(f"[rq4] latency round {r + 1} of {rounds} done")
    record["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = summarize(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "latency_rounds.csv", raw)
    write_csv(out_dir / "latency.csv", summary)
    (out_dir / "latency_machine.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return summary


def summarize(raw: list[dict]) -> list[dict]:
    """Per run and index: the median over rounds and the spread (max - min) / median."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in raw:
        groups.setdefault((row["run_id"], row["index"]), []).append(row)
    out = []
    for (_, _), rows in sorted(groups.items()):
        first = {k: v for k, v in rows[0].items() if k not in MEASURES and k != "round"}
        for m in MEASURES:
            values = np.array([r[m] for r in rows])
            med = float(np.median(values))
            first[m] = med
            first[m.rsplit("_", 1)[0] + "_spread"] = float((values.max() - values.min()) / med)
        out.append(first | {"rounds": len(rows)})
    return out
