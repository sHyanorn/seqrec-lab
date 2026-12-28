"""The measurement registered in D120 and D126: which settings of BM25, ALS and EASE should
`seqrec compare` try?

usage: python scripts/simple_settings.py count WORK SHOP FILE [MODEL ...] [--jobs 4]
       python scripts/simple_settings.py choose WORK
       python scripts/simple_settings.py left-out
       python scripts/simple_settings.py starts WORK FILE
       python scripts/simple_settings.py reader WORK FILE
       python scripts/simple_settings.py study WORK
       python scripts/simple_settings.py memory WORK
       python scripts/simple_settings.py time WORK CHECKOUT FILE...

FILE is a shop's orders as `seqrec compare` takes them. `count` splits them as that command does
and scores every setting of the grid on validation and test data, or those of each MODEL named:
bm25, als, ease. It keeps the ranks in WORK/SHOP, and the same command goes on after a stop. EASE
holds a matrix of items by items for each job, so at a large shop give it `--jobs 1` and four
threads with OPENBLAS_NUM_THREADS=4. `choose` reads the ranks of all shops, writes the scores of
the models that were counted to results/simple-settings/grid.csv and prints the lists of D120: on
validation the best one of each length, and then what the test data say of it. `left-out` reads
grid.csv, makes the lists by the same rule from three shops and prints what they take at the
fourth. `starts` fits ALS on FILE from nine random starts, the first of them that of `seqrec
compare`, and writes the scores beside BM25's to results/simple-settings/starts.csv. `reader`
prints EASE as a reader had run it before D126, beside ALS. `study` is the measurement of D130: it
fits the settings of BM25, ALS and EASE on two datasets of the study, which `seqrec data prepare`
made, and writes the scores of the best on validation beside the study's own to
results/simple-settings/study.csv. `memory` makes up four shops and writes
to memory.csv beside it what each simple model takes there, and what the check of `seqrec compare`
names for it; it needs Linux and 16 GB, and leaves EASE out where its matrix is larger than 8 GiB.
`time` runs the five simple models of the seqrec in CHECKOUT, a clone at some commit, on each FILE
and on the 100,000 rows of its customers with the lowest CRC-32, and then writes the lists of BM25,
of ALS and of EASE. It adds the seconds of each whole command to results/simple-settings/times.csv,
and wants the machine for itself.
"""

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, product
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # each setting has one thread, --jobs at a time

import numpy as np
import torch

from seqrec import models  # noqa: F401  registers the arms
from seqrec.analysis.bootstrap import intervals, ndcg
from seqrec.data.registry import OWN, SPECS
from seqrec.data.stats import write_csv
from seqrec.data.store import load_splits
from seqrec.eval.ranking import evaluate
from seqrec.eval.test_access import read_test
from seqrec.models import baselines
from seqrec.runner.compare import TRIED, needed_bytes, prepare
from seqrec.runner.config import SIMPLE, WHOLE, RunConfig
from seqrec.runner.run import ARMS, REPO_ROOT, git_commit

CPU = torch.device("cpu")
SHOPS = ("uci", "electronics", "cosmetics", "video-games")
OUT = REPO_ROOT / "results" / "simple-settings" / "grid.csv"
ALL = 10**9  # more neighbours than any item has
# With K1 0 or B 0 the weight of a purchase is the same for any value of the other.
WEIGHTS = [(1.2, 0), *product((1.2, 100), (0.25, 0.75))]
GRID = {
    "bm25": [dict(k1=k1, b=b, neighbours=n) for (k1, b), n in product(WEIGHTS, (20, 200, ALL))],
    "als": [
        dict(factors=f, regularization=r, alpha=a, rounds=n)
        for f, r, a, n in product((32, 64, 128, 256), (0.05, 5, 50, 200), (1, 10, 100), (5, 15, 30))
    ],
    "ease": [
        dict(regularization=r)
        for r in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
    ],
}
TODAY = {arm: ARMS[arm].settings for arm in GRID}
MOST = 6  # settings of a model in the list
NEAR = 0.99  # of the score of the whole grid's best


def name(arm: str, setting: dict) -> str:
    return "-".join([arm, *(f"{v:g}" for v in setting.values())])


def count_one(job) -> None:
    data, kept, arm, setting = job
    torch.set_num_threads(1)
    splits, _ = load_splits(data, OWN, "orders5")
    longest = splits.meta["longest_input"] if arm in WHOLE else SPECS[OWN].max_len
    cfg = RunConfig("grid", OWN, "orders5", arm, 1, "final", params=setting)
    start = time.perf_counter()
    model = ARMS[arm](cfg, splits.train, CPU)
    fitted = time.perf_counter() - start
    test = read_test(splits.test, phase="final", log_path=kept.parents[1] / "test_access.jsonl",
                     run_id=kept.stem, git_commit=git_commit(), checkpoint_hash="",
                     earlier_anchor_reads=0)  # fmt: skip
    ranks = {}
    for part, split in (("validation", splits.validation), ("test", test)):
        ranks[part] = evaluate(model.score, split, longest, CPU).ranks.astype(np.int32)
    part = kept.with_name(f"{kept.stem}.part.npz")
    np.savez(part, fit_s=fitted, all_s=time.perf_counter() - start, **ranks)
    part.replace(kept)


def count(work: Path, shop: str, file: Path, arms: list[str], jobs: int) -> None:
    at = work / shop
    (at / "ranks").mkdir(parents=True, exist_ok=True)
    prepare(file, {}, at, None, 5, print)
    todo = [(at / "data", at / "ranks" / f"{name(arm, s)}.npz", arm, s)
            for arm in arms or GRID for s in GRID[arm]]  # fmt: skip
    todo = [job for job in todo if not job[1].exists()]
    print(f"{shop}: {len(todo)} settings to count", flush=True)
    with get_context("spawn").Pool(jobs) as pool:
        for n, _ in enumerate(pool.imap_unordered(count_one, todo), 1):
            if n % 10 == 0 or n == len(todo):
                print(f"{shop}: {n} of {len(todo)}", flush=True)


def best_lists(ratio: np.ndarray) -> list[tuple[int, ...]]:
    """Of each length the list whose worst shop reaches the largest share of the grid's best on
    validation; of equals the one with the largest mean share, then the first of the grid.
    `ratio` has a row for each shop and a column for each setting."""
    shops, n = ratio.shape
    found = []
    for length in range(1, min(MOST, shops - 1) + 1):
        lists = np.array(list(combinations(range(n), length)))
        share = np.max([ratio[:, lists[:, k]] for k in range(length)], axis=0)
        found.append(lists[np.lexsort((-share.mean(0).round(12), -share.min(0).round(12)))[0]])
    each = sorted(set(ratio.argmax(1)))  # with every shop's best nothing is lost
    return [tuple(map(int, x)) for x in found if len(x) < len(each)] + [tuple(map(int, each))]


def choose(work: Path) -> None:
    score, ranks = {}, {}
    grid = {arm: settings for arm, settings in GRID.items()
            if (work / SHOPS[0] / "ranks" / f"{name(arm, settings[0])}.npz").exists()}  # fmt: skip
    with OUT.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] not in grid]
    for shop, (arm, settings) in product(SHOPS, grid.items()):
        for setting in settings:
            with np.load(work / shop / "ranks" / f"{name(arm, setting)}.npz") as x:
                row = {"shop": shop, "model": arm, "setting": name(arm, setting)}
                for part in ("validation", "test"):
                    ranks[shop, row["setting"], part] = x[part]
                    row[f"{part}_ndcg@10"] = ndcg(x[part]).mean()
                    row[f"{part}_hr@10"] = (x[part] <= 10).mean()
                rows.append(row | {"users": len(x["test"]), "fit_s": round(float(x["fit_s"]), 1)})
            score[shop, row["setting"]] = row["validation_ndcg@10"], row["test_ndcg@10"]
    write_csv(OUT, rows)
    for arm, settings in grid.items():
        names = [name(arm, s) for s in settings]
        today = name(arm, TODAY[arm])
        validation, test = (np.array([[score[s, n][k] for n in names] for s in SHOPS])
                            for k in (0, 1))  # fmt: skip
        best = validation.argmax(1)
        print(f"\n{arm}: the grid's best on validation, its score there and on test data, today's "
              "two scores, and the highest test score in the grid")  # fmt: skip
        now = names.index(today)
        for k, shop in enumerate(SHOPS):
            print(f"  {shop}: {names[best[k]]} {validation[k, best[k]]:.4f} "
                  f"{test[k, best[k]]:.4f}; today {validation[k, now]:.4f} {test[k, now]:.4f}; "
                  f"{names[test[k].argmax()]} {test[k].max():.4f}")  # fmt: skip
        for chosen in best_lists(validation / validation.max(1, keepdims=True)):
            print(f"  {len(chosen)}: {', '.join(names[i] for i in chosen)}")
            passed = True
            for k, shop in enumerate(SHOPS):
                pick = max(chosen, key=lambda i, k=k: validation[k, i])
                share = test[k, pick] / test[k, best[k]]
                passed &= share >= NEAR
                pair = {x: ndcg(ranks[shop, x, "test"])[None] for x in (names[pick], today)}
                (d, low, high), = intervals(pair, [(names[pick], today)])  # fmt: skip
                print(f"     {shop}: {names[pick]}, validation "
                      f"{validation[k, pick] / validation[k].max():.3f} of the grid's best, test "
                      f"{share:.3f}; against today's on test data {np.expm1(d):+.1%} "
                      f"({np.expm1(low):+.1%} to {np.expm1(high):+.1%})")  # fmt: skip
            print(f"     within 1% on test data at every shop: {'yes' if passed else 'no'}")
            if passed:
                break


def left_out() -> None:
    """The rule of D120 on three shops, and what its list takes at the fourth."""
    with OUT.open(encoding="utf-8") as f:
        found = {(r["shop"], r["setting"]): r for r in csv.DictReader(f)}
    taken = defaultdict(list)
    for arm, settings in GRID.items():
        names = [name(arm, s) for s in settings]
        now = names.index(name(arm, TODAY[arm]))
        validation, test = (np.array([[float(found[s, n][k]) for n in names] for s in SHOPS])
                            for k in ("validation_ndcg@10", "test_ndcg@10"))  # fmt: skip
        for k, shop in enumerate(SHOPS):
            seen, judge = np.delete(validation, k, 0), np.delete(test, k, 0)
            for made in best_lists(seen / seen.max(1, keepdims=True)):
                picks = [max(made, key=lambda i, v=v: v[i]) for v in seen]
                if all(
                    x[i] >= NEAR * x[v.argmax()] for x, v, i in zip(judge, seen, picks, strict=True)
                ):
                    break
            pick = max(made, key=lambda i, k=k: validation[k, i])
            taken[shop].append((validation[k, pick], names[pick], test[k, pick]))
            share = test[k, pick] / test[k, validation[k].argmax()]
            print(f"{arm} without {shop}: {', '.join(names[i] for i in made)}; there "
                  f"{names[pick]}, validation {validation[k, pick]:.4f}, test {test[k, pick]:.4f}, "
                  f"{share:.3f} of the grid's best, {test[k, pick] / test[k, now] - 1:+.1%} "
                  "against today's")  # fmt: skip
    for shop, both in taken.items():
        print(f"{shop}: ahead on validation {max(both)[1]}, test {max(both)[2]:.4f}")


def starts(work: Path, file: Path) -> None:
    (work / "starts").mkdir(parents=True, exist_ok=True)
    splits, _, _ = prepare(file, {}, work / "starts", None, 5, print)
    test = read_test(splits.test, phase="final", log_path=work / "starts" / "test_access.jsonl",
                     run_id="starts", git_commit=git_commit(), checkpoint_hash="",
                     earlier_anchor_reads=0)  # fmt: skip
    rows = []
    for arm, start in [("bm25", 1), *(("als", s) for s in range(1, 10))]:
        baselines.SEED, tried = start, []
        for setting in TRIED[arm]:
            cfg = RunConfig("starts", OWN, splits.kind, arm, 1, "final", params=setting)
            longest = splits.meta["longest_input"] if arm == "bm25" else SPECS[OWN].max_len
            model = ARMS[arm](cfg, splits.train, CPU)
            score = evaluate(model.score, splits.validation, longest, CPU).metrics["ndcg@10"]
            tried.append((score, name(arm, setting), model))
        score, setting, model = max(tried, key=lambda x: x[0])
        rows.append(
            {
                "model": arm,
                "start": start,
                "setting": setting,
                "validation_ndcg@10": score,
                "test_ndcg@10": evaluate(model.score, test, longest, CPU).metrics["ndcg@10"],
            }
        )
        print(rows[-1], flush=True)
    write_csv(OUT.with_name("starts.csv"), rows)


def reader(work: Path, file: Path) -> None:
    """The run that D126 knew before: EASE with lambda 100 on the last 50 items of a history."""
    (work / "reader").mkdir(parents=True, exist_ok=True)
    splits, _, _ = prepare(file, {}, work / "reader", None, 5, print)
    test = read_test(splits.test, phase="final", log_path=work / "reader" / "test_access.jsonl",
                     run_id="reader", git_commit=git_commit(), checkpoint_hash="",
                     earlier_anchor_reads=0)  # fmt: skip
    longest, ranks = SPECS[OWN].max_len, {}

    def score(arm: str, setting: dict) -> tuple[float, np.ndarray]:
        cfg = RunConfig("reader", OWN, splits.kind, arm, 1, "final", params=setting)
        model = ARMS[arm](cfg, splits.train, CPU)
        seen = evaluate(model.score, splits.validation, longest, CPU).metrics["ndcg@10"]
        return seen, ndcg(evaluate(model.score, test, longest, CPU).ranks)[None]

    ranks["als"] = max((score("als", s) for s in TRIED["als"]), key=lambda x: x[0])[1]
    ranks["ease"] = score("ease", {"regularization": 100})[1]
    ((d, low, high),) = intervals(ranks, [("ease", "als")])
    both = ", ".join(f"{arm} {x.mean():.4f}" for arm, x in ranks.items())
    print(f"{file.name.split('.')[0]}: {both}, {np.expm1(d):+.1%} ({np.expm1(low):+.1%} to "
          f"{np.expm1(high):+.1%})")  # fmt: skip


def study(work: Path) -> None:
    """Of each model the setting ahead on validation alone reads test data (D130)."""
    rows = []
    for dataset in ("ml-1m", "video-games"):
        splits, _ = load_splits(REPO_ROOT / "data", dataset, "loo")
        for arm in GRID:
            whole = int(splits.full.lengths().max())
            longest = whole if arm in WHOLE else SPECS[dataset].max_len
            tried = []
            for setting in TRIED[arm]:
                cfg = RunConfig("simple-study", dataset, "loo", arm, 1, "final", params=setting)
                model = ARMS[arm](cfg, splits.train, CPU)
                score = evaluate(model.score, splits.validation, longest, CPU).metrics["ndcg@10"]
                tried.append((score, name(arm, setting), model))
                print(dataset, tried[-1][1], f"validation {score:.4f}", flush=True)
            score, setting, model = max(tried, key=lambda x: x[0])
            test = read_test(splits.test, phase="final", log_path=work / "test_access.jsonl",
                             run_id=f"{dataset}-{setting}", git_commit=git_commit(),
                             checkpoint_hash="", earlier_anchor_reads=0)  # fmt: skip
            tested = evaluate(model.score, test, longest, CPU).metrics["ndcg@10"]
            rows.append({"dataset": dataset, "model": arm, "setting": setting, "runs": 1,
                         "validation_ndcg@10": score, "test_ndcg@10": tested})  # fmt: skip
        with (REPO_ROOT / "results" / "analysis" / "arms.csv").open(encoding="utf-8") as f:
            rows += [
                {"dataset": dataset, "model": r["arm"], "setting": "the study's", "runs": r["runs"]}
                | {k: float(r[f"{k}_mean"]) for k in ("validation_ndcg@10", "test_ndcg@10")}
                for r in csv.DictReader(f)
                if (r["dataset"], r["split"], r["shuffle"]) == (dataset, "loo", "none")
            ]
    rows.sort(key=lambda r: (r["dataset"], -r["validation_ndcg@10"]))
    for r in rows:
        print(*(f"{x:.4f}" if isinstance(x, float) else x for x in r.values()))
    write_csv(OUT.with_name("study.csv"), rows)


def made_up(rows: int, items: int, users: int, file: Path) -> None:
    """Orders of customers with five rows or more, on items of falling popularity."""
    random = np.random.default_rng(0)
    often, active = 1 / np.arange(1, items + 1) ** 0.8, random.pareto(2, users) + 1
    more = random.choice(users, rows - 5 * users, p=active / active.sum())
    item = random.permutation(items)[random.choice(items, rows, p=often / often.sum())]
    day = random.integers(0, 300, rows)
    with file.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["user_id", "item_id", "timestamp"])
        user = np.concatenate([np.repeat(np.arange(users), 5), more])
        out.writerows(zip(user, item, 1_600_000_000 + 86_400 * day, strict=True))


def resident(key: str) -> int:
    lines = Path("/proc/self/status").read_text().splitlines()
    return next(int(x.split()[1]) * 1024 for x in lines if x.startswith(key))


def taken(job) -> tuple[float, ...]:
    """The most memory of a fit, and of scoring 4,096 users after it, above that before the
    fit, and the memory that `compare` names. Each in a process of its own."""
    data, arm = job
    splits, _ = load_splits(data, OWN, "orders5")
    params = TRIED.get(arm, [{}])[0] | ({"rounds": 1} if arm == "als" else {})
    cfg = RunConfig("memory", OWN, "orders5", arm, 1, "final", params=params)
    asked, n = splits.validation, 4096
    asked = replace(asked, inputs=replace(asked.inputs, indptr=asked.inputs.indptr[: n + 1]),
                    targets=asked.targets[:n])  # fmt: skip
    named, before, peaks = needed_bytes(cfg, splits.train)[0], resident("VmRSS"), []
    model = None
    for step in ("fit", "score"):
        Path("/proc/self/clear_refs").write_text("5")  # the peak starts anew
        if step == "fit":
            model = ARMS[arm](cfg, splits.train, CPU)
        else:
            evaluate(model.score, asked, SPECS[OWN].max_len, CPU)
        peaks.append(resident("VmHWM") - before)
    return *peaks, named


def memory(work: Path) -> None:
    rows = []
    for shop in ((1_000_000, 10_000, 100_000), (3_000_000, 40_000, 300_000),
                 (3_000_000, 40_000, 60_000), (3_000_000, 100_000, 300_000)):  # fmt: skip
        at = work / "-".join(map(str, shop))
        at.mkdir(parents=True, exist_ok=True)
        made_up(*shop, at / "orders.csv")
        prepare(at / "orders.csv", {}, at, None, 5, print)
        for arm in SIMPLE:
            if arm == "ease" and 4 * shop[1] ** 2 > 2**33:
                continue  # its matrix alone is larger than 8 GiB
            with get_context("spawn").Pool(1) as pool:
                found = pool.apply(taken, ((at / "data", arm),))
            gib = {k: round(x / 2**30, 2) for k, x in
                   zip(("fit_gib", "scoring_gib", "named_gib"), found, strict=True)}  # fmt: skip
            rows.append(dict(zip(("rows", "items", "users"), shop, strict=True), model=arm) | gib)
            print(rows[-1], flush=True)
    write_csv(OUT.with_name("memory.csv"), rows)


def sample(file: Path, out: Path, rows: int = 100_000) -> Path:
    """The rows of the customers with the lowest CRC-32 of their id, as many as fit."""
    with gzip.open(file, "rt", encoding="utf-8", newline="") as f:
        header, *lines = csv.reader(f)
    by_user = defaultdict(list)
    for line in lines:
        by_user[line[header.index("user_id")]].append(line)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for user in sorted(by_user, key=lambda u: zlib.crc32(u.encode())):
            if (rows := rows - len(by_user[user])) < 0:
                break
            writer.writerows(by_user[user])
    return out


def time_all(work: Path, checkout: Path, files: list[Path]) -> None:
    times = OUT.with_name("times.csv")
    rows = list(csv.DictReader(times.open(encoding="utf-8"))) if times.exists() else []
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=checkout, capture_output=True,
                            text=True, check=True).stdout.strip()  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    for file in files:
        name = file.name.split(".")[0]
        for part in (sample(file, work / f"{name}-100000.csv"), file):
            shutil.rmtree(work / "timed", ignore_errors=True)
            simple = ["compare", part, "--dir", work / "timed", "--arms", "mostpop", "transition"]
            for command in ([*simple, *GRID],
                            *(["lists", part, "--model", m, "--out", work / "timed" / "lists.csv"]
                              for m in GRID)):  # fmt: skip
                start = time.perf_counter()
                subprocess.run([sys.executable, "-m", "seqrec.cli", *command], check=True, cwd=work,
                               env=env | {"PYTHONPATH": str(checkout / "src")},
                               stdout=subprocess.DEVNULL)  # fmt: skip
                took = round(time.perf_counter() - start, 1)
                said = command[0] if command[0] == "compare" else f"lists --model {command[3]}"
                rows.append({"commit": commit, "command": said, "file": part.name.split(".")[0],
                             "cores": len(os.sched_getaffinity(0)), "seconds": took})  # fmt: skip
                print(rows[-1], flush=True)
                write_csv(times, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("count")
    sub.add_argument("work", type=Path)
    sub.add_argument("shop", choices=SHOPS)
    sub.add_argument("file", type=Path)
    sub.add_argument("models", nargs="*", metavar="MODEL", help=f"of {', '.join(GRID)}")
    sub.add_argument("--jobs", type=int, default=4)
    commands.add_parser("choose").add_argument("work", type=Path)
    commands.add_parser("left-out")
    sub = commands.add_parser("starts")
    sub.add_argument("work", type=Path)
    sub.add_argument("file", type=Path)
    sub = commands.add_parser("reader")
    sub.add_argument("work", type=Path)
    sub.add_argument("file", type=Path)
    commands.add_parser("study").add_argument("work", type=Path)
    commands.add_parser("memory").add_argument("work", type=Path)
    sub = commands.add_parser("time")
    sub.add_argument("work", type=Path)
    sub.add_argument("checkout", type=Path)
    sub.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "count":
        count(args.work, args.shop, args.file, args.models, args.jobs)
    elif args.command == "time":
        time_all(args.work, args.checkout.resolve(), args.files)
    elif args.command == "left-out":
        left_out()
    elif args.command == "starts":
        starts(args.work, args.file)
    elif args.command == "reader":
        reader(args.work, args.file)
    elif args.command == "study":
        study(args.work)
    elif args.command == "memory":
        memory(args.work)
    else:
        choose(args.work)


if __name__ == "__main__":
    main()
