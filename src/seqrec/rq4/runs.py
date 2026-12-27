"""Load a final run, check that it reproduces, and measure its indexes (D084).

A run directory needs config.json, manifest.json, summary.json and best.pt, the files copied
from the archive; nothing in it is written. The test split is replaced by the stand-in that
raises on any access, and the full sequences are not read: their fingerprint comes from the
dataset statistics. Output CSVs are replaced whole after every run, so a stopped command
resumes with the runs not yet written.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import torch

from seqrec.data.registry import label
from seqrec.data.splits import EvalSplit, SealedOff
from seqrec.data.stats import write_csv
from seqrec.data.store import load_log, load_splits
from seqrec.eval.ranking import DeviceSplit, eval_autocast, model_inputs
from seqrec.rq4.latency import latency_users
from seqrec.rq4.search import (
    CPU,
    KINDS,
    build,
    exact_scores,
    item_vectors,
    measure,
    search_points,
    validation_queries,
)
from seqrec.runner.config import RunConfig
from seqrec.runner.run import ARMS, max_len_of

ARMS_RQ4 = ("sasrec-bce", "sasrec-ce", "sasrec-ss", "gsasrec")
NDCG_TOLERANCE = 1e-3  # CPU against the Pods' GPU kernels (D084)
FLAT_TOLERANCE = 1e-4  # IndexFlatIP against the exact scores (D084)
SCORE_TOLERANCE = 1e-5  # relative to the largest absolute score
SCORE_CHECK_USERS = 1024


class ReproductionError(RuntimeError):
    """A run does not reproduce its training record; RQ4 stops until the cause is known."""


@dataclass(frozen=True)
class Run:
    cfg: RunConfig
    summary: dict
    manifest: dict
    checkpoint_hash: str  # of the bytes the model was loaded from
    model: object
    train_fingerprint: str
    log_fingerprint: str  # of the log the splits were built from
    validation: EvalSplit

    @property
    def max_len(self) -> int:
        return max_len_of(self.cfg)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _log_fingerprint(data_dir: Path, dataset: str) -> str:
    return load_log(data_dir, dataset).fingerprint()


def load(run_dir: Path, data_dir: Path) -> Run:
    from seqrec import models  # noqa: F401  registers the arms

    cfg = RunConfig(**_json(run_dir / "config.json"))
    if (cfg.arm, cfg.split, cfg.shuffle, cfg.phase) not in {
        (arm, "loo", "none", "final") for arm in ARMS_RQ4
    }:
        raise ValueError(
            f"{run_dir.name}: RQ4 takes leave-one-out final runs of {', '.join(ARMS_RQ4)} "
            f"without shuffling, found {cfg.arm}, {cfg.split}, {cfg.shuffle}, {cfg.phase}"
        )
    summary = _json(run_dir / "summary.json")
    checkpoint = (run_dir / "best.pt").read_bytes()  # hashed and loaded from the same bytes
    digest = hashlib.sha256(checkpoint).hexdigest()[:16]  # as `file_hash` in runner/run.py
    if digest != summary["checkpoint_hash"]:
        raise ReproductionError(
            f"{cfg.run_id}: best.pt should hash to {summary['checkpoint_hash']}, found {digest}"
        )
    splits, _ = load_splits(data_dir, cfg.dataset, cfg.split)
    splits = replace(splits, test=SealedOff())
    model = ARMS[cfg.arm](cfg, splits.train, CPU)
    # The Pods saved the weights from the GPU; here they load onto the CPU.
    weights = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return Run(
        cfg,
        summary,
        _json(run_dir / "manifest.json"),
        digest,
        model,
        splits.train.fingerprint,
        _log_fingerprint(data_dir, cfg.dataset),
        splits.validation,
    )


def fingerprints(stats_csv: Path) -> dict[tuple[str, str], str]:
    with stats_csv.open(encoding="utf-8") as f:
        return {(r["dataset"], r["split"]): r["fingerprint"] for r in csv.DictReader(f)}


def verify(run: Run, committed: dict, prepared: dict) -> tuple[dict, np.ndarray]:
    """The reproduction record of D084, after `load` has checked the checkpoint's hash, and
    the validation users' query vectors from the same forward pass. `passed` is False when
    any check fails."""
    ds = run.cfg.dataset
    queries, result = validation_queries(run.model.net, run.validation, run.max_len)
    stored = run.summary["validation"]
    record = {
        "run_id": run.cfg.run_id,
        "dataset": ds,
        "arm": run.cfg.arm,
        "seed": run.cfg.seed,
        **label(run.cfg.batch),
        "checkpoint_hash": run.checkpoint_hash,
        "data": committed.get((ds, "log")) == run.log_fingerprint
        and all(
            committed.get((ds, s)) is not None and prepared.get((ds, s)) == committed[ds, s]
            for s in ("log", "loo")
        ),
        "full_fingerprint": run.manifest["full_fingerprint"] == committed.get((ds, "loo")),
        "train_fingerprint": run.manifest["train_fingerprint"] == run.train_fingerprint,
        "users": result.users == stored["users"],
        "validation_ndcg@10": result.metrics["ndcg@10"],
        "summary_ndcg@10": stored["ndcg@10"],
        "difference": result.metrics["ndcg@10"] - stored["ndcg@10"],
    }
    checks = ("data", "full_fingerprint", "train_fingerprint", "users")
    record["passed"] = all(record[c] for c in checks) and abs(record["difference"]) <= (
        NDCG_TOLERANCE
    )
    return record, queries


def check_scores(run: Run, queries: np.ndarray, items: np.ndarray) -> float:
    """Largest difference, over the first SCORE_CHECK_USERS users, between query times item
    table and the model's own `scores()`, relative to the largest absolute score; raises
    above SCORE_TOLERANCE."""
    ds = DeviceSplit.of(run.validation, CPU)
    b = min(SCORE_CHECK_USERS, len(run.validation))
    with eval_autocast(CPU):
        direct = run.model.score(model_inputs(ds, 0, b, run.max_len))[:, 1 : len(items) + 1]
    ours = exact_scores(queries[:b], items)[:, 1:]
    gap = float((direct - ours).abs().max() / direct.abs().max())
    if gap > SCORE_TOLERANCE:
        raise ReproductionError(
            f"{run.cfg.run_id}: query times item table should equal scores() within "
            f"{SCORE_TOLERANCE} of the largest score, found {gap:.3g}"
        )
    return gap


def measure_run(
    run: Run, queries: np.ndarray, exact_ndcg: float, save_dir: Path | None = None
) -> list[dict]:
    """Rows of `runs.csv` for one reproduced run; with `save_dir`, also its indexes and the
    query vectors of the latency users."""
    items = item_vectors(run.model.net)
    gap = check_scores(run, queries, items)
    indexes = {kind: build(kind, items) for kind in KINDS}
    rows = measure(indexes, queries, items, run.validation)
    flat = next(r for r in rows if r["index"] == "flat")
    if abs(flat["ndcg@10"] - exact_ndcg) > FLAT_TOLERANCE:
        raise ReproductionError(
            f"{run.cfg.run_id}: IndexFlatIP's NDCG@10 should equal the exact {exact_ndcg} "
            f"within {FLAT_TOLERANCE}, found {flat['ndcg@10']}"
        )
    head = {
        "run_id": run.cfg.run_id,
        "dataset": run.cfg.dataset,
        "arm": run.cfg.arm,
        "seed": run.cfg.seed,
        "dim": int(items.shape[1]),
        "items": int(items.shape[0]),
    } | label(run.cfg.batch)
    extra = {"exact_ndcg@10": exact_ndcg, "score_gap": gap}
    out = [head | r | extra | {"delta_ndcg@10": r["ndcg@10"] - exact_ndcg} for r in rows]
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for kind, index in indexes.items():
            faiss.write_index(index, str(save_dir / f"{run.cfg.run_id}.{kind}.faiss"))
        single, batches = latency_users(len(run.validation))
        np.savez(
            save_dir / f"{run.cfg.run_id}.queries.npz",
            single=queries[single],
            batches=queries[batches],
            n_items=len(items),
        )
        (save_dir / f"{run.cfg.run_id}.json").write_text(json.dumps(head), encoding="utf-8")
    return out


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _replace_csv(path: Path, rows: list[dict]) -> None:
    """Write the whole file beside it, then put it in place: a stop leaves the old or the new."""
    tmp = path.with_name(path.name + ".tmp")
    write_csv(tmp, rows)
    os.replace(tmp, path)


def _run_id(run_dir: Path) -> str:
    return RunConfig(**_json(run_dir / "config.json")).run_id


def verify_runs(
    run_dirs: list[Path], data_dir: Path, committed_stats: Path, prepared_stats: Path, out: Path
) -> list[dict]:
    """Verify each run not yet in `out`, writing `out` after every run; returns the records of
    `out` that did not pass."""
    committed, prepared = fingerprints(committed_stats), fingerprints(prepared_stats)
    records = _rows(out)
    done = {r["run_id"] for r in records}
    for run_dir in run_dirs:
        run_id = _run_id(run_dir)
        if run_id in done:
            continue
        try:
            record, _ = verify(load(run_dir, data_dir), committed, prepared)
        except ReproductionError as e:
            record = {"run_id": run_id, "passed": False, "error": str(e)}
        records.append(record)
        _replace_csv(out, records)
    return [r for r in records if str(r["passed"]) != "True"]


def measure_runs(
    run_dirs: list[Path],
    data_dir: Path,
    committed_stats: Path,
    prepared_stats: Path,
    out: Path,
    save_dir: Path | None = None,
    log=print,
) -> None:
    """Measure each run not yet in `out`, writing `out` after every run, so that a stopped job
    resumes. A run that does not reproduce stops the command before it is measured."""
    committed, prepared = fingerprints(committed_stats), fingerprints(prepared_stats)
    rows = _rows(out)
    done = Counter(r["run_id"] for r in rows)
    items = {r["run_id"]: int(r["items"]) for r in rows}
    for run_id, n in done.items():  # a run counts as done only with a row for every point
        if n != len(search_points(items[run_id])):
            raise ValueError(f"{out} holds {n} rows of {run_id}, expected one per search point")
    for run_dir in run_dirs:
        if _run_id(run_dir) in done:
            continue
        run = load(run_dir, data_dir)
        record, queries = verify(run, committed, prepared)
        if not record["passed"]:
            raise ReproductionError(f"{run.cfg.run_id} does not reproduce: {record}")
        rows += measure_run(run, queries, record["validation_ndcg@10"], save_dir)
        _replace_csv(out, rows)
        log(f"[rq4] {run.cfg.run_id}: measured")
