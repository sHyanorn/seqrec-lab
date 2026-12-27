"""The two-level percentile bootstrap of METHODS 7.6, from the per-user ranks that a final
run keeps on the volume after its test read (D051). It reads no test data.

A resample draws, with replacement, each arm's runs from its own seeds, and the test users
from all of them. One draw of users serves every arm, so the arms stay paired by user. A run's
value is y = log of its mean NDCG@10 over the drawn users (METHODS 7.1), and a difference is
the mean y of arm a minus that of arm b over the drawn runs. The interval runs from the 2.5th
to the 97.5th percentile of 10,000 resamples. It is descriptive: the tests of METHODS 7.3
decide. With five to ten seeds the draw over seeds understates the variation between runs
(METHODS 7.6).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from seqrec.analysis import families
from seqrec.analysis.table import format_table
from seqrec.data.registry import EXTENSION, FREE, RQ5_ARMS
from seqrec.data.stats import write_csv
from seqrec.runner.export import run_row

RESAMPLES = 10_000
CUTOFF = 10  # NDCG@10, the primary metric (METHODS 6)


def ndcg(ranks: np.ndarray) -> np.ndarray:
    """Each user's NDCG@10 from the rank of the target (METHODS 6)."""
    ranks = np.asarray(ranks, dtype=float)
    return np.where(ranks <= CUTOFF, 1.0 / np.log2(ranks + 1.0), 0.0)


def intervals(
    runs: Mapping[str, np.ndarray],
    pairs: Sequence[tuple[str, str]],
    resamples: int = RESAMPLES,
    seed: int | np.random.Generator = 0,
) -> list[tuple[float, float, float]]:
    """For each pair (a, b): the difference in mean y and its percentile interval. `runs`
    holds, per arm, each user's NDCG@10 with one row per run; every row lists the same users
    in the same order."""
    arms = sorted({arm for pair in pairs for arm in pair})
    n = runs[arms[0]].shape[1]
    rng = np.random.default_rng(seed)
    observed = {arm: np.log(runs[arm].mean(axis=1)).mean() for arm in arms}
    draws = np.empty((resamples, len(pairs)))
    for i in range(resamples):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        mean = {}
        for arm in arms:
            y = np.log(runs[arm] @ counts / n)
            mean[arm] = y[rng.integers(0, len(y), len(y))].mean()
        draws[i] = [mean[a] - mean[b] for a, b in pairs]
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return [
        (float(observed[a] - observed[b]), float(lo), float(hi))
        for (a, b), lo, hi in zip(pairs, low, high, strict=True)
    ]


def read_runs(batch_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    """Per dataset and arm, each user's NDCG@10 in the tested final runs of a batch on
    leave-one-out with the order kept, one row per run in seed order. Every run of a dataset
    lists its test users in the order of the split (D051). As in the analysis, a run that is
    trained and not tested yet, or whose test read did not complete (D031), stops the
    bootstrap, and runs that failed stay out."""
    found = defaultdict(dict)
    for path in sorted(batch_dir.glob("*/config.json")):
        row = run_row(path.parent)
        if row["dataset"] in EXTENSION:
            raise ValueError(f"{row['run_id']}: RQ4's large catalogue has no F1 or F2 (D085)")
        if row["arm"] in RQ5_ARMS:
            raise ValueError(f"{row['run_id']}: RQ5's arms have no F1 or F2 (D087)")
        if (row["phase"], row["split"], row["shuffle"], row["tag"]) != ("final", "loo", "none", ""):
            continue
        if row["status"] in ("trained", "unfinished", "test_failed"):
            raise ValueError(f"{row['run_id']} is {row['status']}, not tested")
        if row["status"] == "tested":
            with np.load(path.parent / "test_ranks.npz") as ranks:
                found[row["dataset"], row["arm"]][row["seed"]] = ndcg(ranks["test"])
    if not found:
        raise ValueError(f"{batch_dir}: no tested final run on leave-one-out")
    return {key: np.stack([by_seed[s] for s in sorted(by_seed)]) for key, by_seed in found.items()}


def free_report(rows: list[tuple[Path, dict]], out: Path, resamples: int) -> str:
    """The table of a free plan (D125): every pair of its tested arms on one dataset, split and
    order, the higher first, written to `out` and returned as text. Runs of one arm with other
    tags are other arms."""
    found = defaultdict(lambda: defaultdict(list))
    for run_dir, row in rows:
        if row["phase"] == "tune":
            continue
        if row["status"] in ("trained", "unfinished", "test_failed"):
            raise ValueError(f"{row['run_id']} is {row['status']}, not tested")
        if row["status"] == "tested":
            arm = "-".join(filter(None, (row["arm"], row["tag"])))
            with np.load(run_dir / "test_ranks.npz") as ranks:
                found[row["dataset"], row["split"], row["shuffle"]][arm].append(ndcg(ranks["test"]))
    table = []
    for (dataset, split, shuffle), runs in sorted(found.items()):
        arms = {arm: np.stack(x) for arm, x in runs.items()}
        pairs = list(combinations(sorted(arms, key=lambda a: -arms[a].mean()), 2))
        for (a, b), (estimate, low, high) in zip(
            pairs, intervals(arms, pairs, resamples) if pairs else [], strict=True
        ):
            table.append(
                {
                    "plan": FREE, "dataset": dataset, "split": split, "shuffle": shuffle,
                    "a": a, "b": b, "seeds_a": len(arms[a]), "seeds_b": len(arms[b]),
                    "users": arms[a].shape[1], "resamples": resamples,
                    "test_ndcg@10_a": arms[a].mean(), "test_ndcg@10_b": arms[b].mean(),
                    "estimate": estimate, "low": low, "high": high,
                }
            )  # fmt: skip
    if not table:
        raise ValueError("no two arms with a tested run on one dataset and split")
    write_csv(out, table)
    for row in table:
        of = [f"{100 * math.expm1(row[k]):+.1f}%" for k in ("estimate", "low", "high")]
        row["a over b (95% interval)"] = f"{of[0]} ({of[1]} to {of[2]})"
    shown = [k for k in table[0] if k not in ("resamples", "estimate", "low", "high")]
    return format_table(table, shown) + (
        "\n\nA free plan: its seeds and its test reads are its owner's choice, and none of this is "
        "a result of the study (D125).\nThe intervals draw the test users and each arm's seeds "
        "anew. Fewer than five seeds understate how much training varies (METHODS 7.6)."
    )


def report(batch_dir: Path, out: Path, resamples: int = RESAMPLES) -> str:
    """The interval of every F1 and F2 difference (METHODS 7.4) of each dataset in a batch,
    written to `out` and returned as text. A free plan has a table of its own."""
    every = [(p.parent, run_row(p.parent)) for p in sorted(batch_dir.glob("*/config.json"))]
    if any(row.get("plan") for _, row in every):
        return free_report(every, out, resamples)
    runs = read_runs(batch_dir)
    rows = []
    for dataset in sorted({d for d, _ in runs}):
        compared = [c for f in ("F1", "F2") for c in families.family(f) if c.dataset == dataset]
        arms = {arm: runs[dataset, arm] for c in compared for arm in (c.a, c.b)}
        found = intervals(arms, [(c.a, c.b) for c in compared], resamples)
        for c, (estimate, low, high) in zip(compared, found, strict=True):
            rows.append(
                {
                    "dataset": dataset, "family": c.family, "test": c.kind, "a": c.a, "b": c.b,
                    "n_a": len(arms[c.a]), "n_b": len(arms[c.b]), "users": arms[c.a].shape[1],
                    "resamples": resamples, "estimate": estimate, "low": low, "high": high,
                }
            )  # fmt: skip
    write_csv(out, rows)
    return format_table(
        rows, ["dataset", "family", "a", "b", "n_a", "n_b", "estimate", "low", "high"]
    )
