"""The measurement registered in D128: does the first choice of `seqrec compare` stay the same when
nothing from after one date is learned from?

usage: python scripts/date_cut.py run WORK SHOP FILE [--arms ARM ...]
       python scripts/date_cut.py table WORK

FILE is a shop's orders as `seqrec compare` takes them. `run` makes the comparison twice with the
same models, in WORK/SHOP as the command itself does it, and in WORK/SHOP-date with the cut by date
of `cut_by_date`. The same command goes on after a stop. `table` reads both for every SHOP in WORK
and writes to results/simple-settings/date-cut.csv the scores of each model, its difference to the
simple model ahead on validation, and which model the result names to use. It prints for each shop
the choice of either way, among the simple models and among all, and says with the rule of D128
whether it is the same, changed, or cannot be told.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from seqrec import models  # noqa: F401  registers the arms
from seqrec.analysis.bootstrap import intervals, ndcg
from seqrec.analysis.report import interval
from seqrec.data import store
from seqrec.data.preprocess import Log, csr_from_sorted, kcore_mask
from seqrec.data.splits import EvalSplit, SplitSet, TestHandle, TrainSplit, select, time_quantile
from seqrec.data.stats import write_csv
from seqrec.runner import compare
from seqrec.runner.config import SIMPLE, load_plan
from seqrec.runner.run import REPO_ROOT, run_dir_of

SHOPS = ("uci", "electronics", "cosmetics", "video-games")
OUT = REPO_ROOT / "results" / "simple-settings" / "date-cut.csv"
Q = 0.9  # of the rows lie before a cut, as in the study's temporal split (METHODS 3.2)


def cut_by_date(log: Log, k: int, asked_k: int) -> SplitSet:
    """In place of `last_orders_out`. The rows up to a first date are learned from, and their
    k-core gives the users and the items. A user with an order between the first date and the
    second is asked for the first such order with all rows up to the first date as the input, for
    validation. One with an order after the second date is asked for the first such order with all
    rows up to the second date, for the test. The target is the order's first row in the log."""
    last = time_quantile(log.ts, Q)
    first = time_quantile(log.ts[log.ts <= last], Q)
    early = log.ts <= first
    core = kcore_mask(log.user[early], log.item[early], k)
    items, users = (np.unique(x[early][core]) for x in (log.item, log.user))
    keep = np.isin(log.item, items) & np.isin(log.user, users)
    number = np.searchsorted(items, log.item[keep]) + 1
    full = csr_from_sorted(log.user[keep], number, log.ts[keep], len(items))
    owner = np.repeat(np.arange(full.n_users), full.lengths())

    def asked(phase: str, begin: int, end: int) -> EvalSplit:
        rows = np.flatnonzero((full.ts > begin) & (full.ts <= end))
        who, at = np.unique(owner[rows], return_index=True)
        dense = np.zeros(full.n_users, dtype=np.int64)
        dense[who] = np.arange(len(who))
        inputs = select(full, dense[owner], (full.ts <= begin) & np.isin(owner, who), len(who))
        target = rows[at]
        return EvalSplit(phase, len(items), inputs, full.items[target], full.ts[target], target)

    validation, test = asked("validation", first, last), asked("test", last, log.ts.max())
    meta = {
        "users": full.n_users, "items": len(items), "interactions": len(full.items),
        "asked": len(test), "candidates": len(items), "first": first, "last": last,
        "longest_input": int(test.inputs.lengths().max(initial=0)),
    }  # fmt: skip
    train = TrainSplit(len(items), select(full, owner, full.ts <= first, full.n_users))
    return SplitSet(f"orders{k}", full, train, validation, TestHandle(test), meta)


def check(splits: SplitSet, log: Log, k: int) -> list[str]:
    """In place of `check_split`: nothing from after a date is learned from or given."""
    first, last = splits.meta["first"], splits.meta["last"]
    test = splits.test.unseal("check")
    assert splits.train.seqs.ts.max() <= first < last
    for split, begin, end in ((splits.validation, first, last), (test, last, log.ts.max())):
        assert (split.inputs.ts <= begin).all() and (split.inputs.lengths() > 0).all()
        assert ((split.target_ts > begin) & (split.target_ts <= end)).all()
    return ["cut by date"]


def question(splits: SplitSet) -> str:
    first, last = (np.datetime64(splits.meta[k], "ms").astype("datetime64[m]")
                   for k in ("first", "last"))  # fmt: skip
    return (f"learned from the rows up to {first}; {len(splits.validation):,} users are asked for "
            f"their first order after it and up to {last}, for validation, and "
            f"{splits.meta['asked']:,} for their first order after that, for the test")  # fmt: skip


def run(work: Path, shop: str, file: Path, arms: list[str]) -> None:
    def one(at: Path) -> None:
        store.load_splits.cache_clear()
        if compare.compare(file, at, torch.device("cpu"), {}, arms):
            raise SystemExit(f"{at}: the comparison failed")

    one(work / shop)
    store.last_orders_out, store.check_split, compare.question = cut_by_date, check, question
    one(work / f"{shop}-date")


def read(at: Path) -> tuple[list[dict], dict[str, np.ndarray], dict[str, str]]:
    """The rows of one comparison, each test user's NDCG@10 by model, and the model to use among
    the simple ones and, with networks, among all."""
    cfgs, runs_dir = load_plan(at / "plan.toml").runs, at / "runs"
    summaries, tests, score, _ = compare.scores(cfgs, runs_dir, True)
    ranks = {}
    for cfg in cfgs:
        with np.load(run_dir_of(cfg, runs_dir) / "test_ranks.npz") as kept:
            ranks[cfg.arm] = ndcg(kept["test"])[None]
    simple, networks = ([a for a in score if (a in SIMPLE) == s] for s in (True, False))
    pairs = [(a, simple[0]) for a in score if a != simple[0]]
    against = dict(zip(pairs, intervals(ranks, pairs), strict=True))
    use = {"simple models": simple[0]}
    if networks:  # as `against_simple` says it (D111)
        wins = against[networks[0], simple[0]][1] > 0
        use["all models"] = networks[0] if wins else simple[0]
    rows = []
    for cfg in sorted(cfgs, key=lambda c: -score[c.arm]):
        row = {
            "model": cfg.arm, "setting": compare.setting(cfg),
            "validation_users": summaries[cfg.arm][0]["validation"]["users"],
            "test_users": ranks[cfg.arm].shape[1],
            "validation_ndcg@10": score[cfg.arm],
            "test_ndcg@10": tests[cfg.arm][0]["ndcg@10"], "test_hr@10": tests[cfg.arm][0]["hr@10"],
            "to_use": cfg.arm == list(use.values())[-1],
        }  # fmt: skip
        if cfg.arm != simple[0]:
            row |= dict(zip(("estimate", "low", "high"), against[cfg.arm, simple[0]], strict=True))
        rows.append(row)
    return rows, ranks, use


def answer(a: str, b: str, ranks: dict[str, np.ndarray]) -> str:
    """The rule of D128 for the choice `a` by the last order and `b` by the date, with each test
    user's NDCG@10 after the date."""
    if a == b:
        return "the same"
    (found,) = intervals(ranks, [(b, a)])
    said = "cannot tell" if found[1] <= 0 <= found[2] else "changed"
    between = interval(dict(zip(("estimate", "low", "high"), found, strict=True)))
    return f"{said}, {b} against {a} on {ranks[a].shape[1]:,} later test items {between}"


def table(work: Path) -> None:
    out = []
    for shop in [s for s in SHOPS if (work / f"{s}-date" / "result.md").exists()]:
        rows, _, now = read(work / shop)
        later, ranks, then = read(work / f"{shop}-date")
        out += [{"shop": shop, "cut": cut} | r
                for cut, part in (("last order", rows), ("date", later)) for r in part]  # fmt: skip
        for among, a in now.items():
            b = then[among]
            print(f"{shop}, {among}: {a} by the last order, {b} by the date: {answer(a, b, ranks)}")
    write_csv(OUT, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run")
    sub.add_argument("work", type=Path)
    sub.add_argument("shop", choices=SHOPS)
    sub.add_argument("file", type=Path)
    sub.add_argument("--arms", nargs="+", choices=compare.ARMS, default=list(compare.ARMS))
    commands.add_parser("table").add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.work, args.shop, args.file, args.arms)
    else:
        table(args.work)


if __name__ == "__main__":
    main()
