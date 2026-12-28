"""`seqrec compare FILE`: the study's losses on a reader's own interactions (D103).

The file is read by `seqrec.data.own` and split by whole orders, each user's last for test and
the one before it for validation (D106). From there on everything is the study's: a plan file,
`run_batch` to train it and `test_batch` to read test data once per run, and the bootstrap over
users and seeds of D056 for the intervals. Everything is written to one directory,
`own/<name of the file>` unless --dir names another:

    data/processed/own/log.npz   the interactions, deduplicated and sorted
    bad-rows.csv                 every row that could not be used, with its line and the reason
    plan.toml, runs/compare/     the runs, as `seqrec run` keeps them
    tuning.toml                  the runs that choose the settings of BM25, ALS and EASE (D122) and,
                                 with --settings all, those of each loss
    result.md                    what the command prints at its end, and what it read
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from seqrec.analysis.bootstrap import intervals, ndcg
from seqrec.analysis.families import STUDIED
from seqrec.analysis.report import ARM_NAMES, DATASET_NAMES, interval, listing, read, span, table
from seqrec.data.own import BadFile, by_event, parse_time, read_own, returns
from seqrec.data.preprocess import Log, build_log, kcore_mask
from seqrec.data.registry import OWN, OWN_SPLITS, SPECS
from seqrec.data.splits import EvalSplit, SplitSet, TrainSplit
from seqrec.data.stats import preparation_lines
from seqrec.data.store import K_CORE, build_splits, load_splits, log_path
from seqrec.eval.ranking import NonFiniteScores, evaluate
from seqrec.models.baselines import ROWS, shared_pairs
from seqrec.models.trainer import BATCH_SIZE
from seqrec.runner import run
from seqrec.runner.batch import run_batch, test_batch
from seqrec.runner.config import SIMPLE, WHOLE, RunConfig, load_plan
from seqrec.runner.final_plan import _value
from seqrec.runner.run import REPO_ROOT, config_conflicts, duration, git_commit, run_dir_of

ARMS = ("sasrec-ce", "sasrec-ss", "sasrec-bce", *SIMPLE)
REFERENCE = "sasrec-ce"  # the arm the others are compared with where none of SIMPLE is there
# What each of SIMPLE goes by, for the reader who should use it (D111, D113).
GOES_BY = {
    "mostpop": "the best sellers",
    "transition": "what customers bought right after an item",
    "bm25": "which items the same customers bought",
    "als": "a vector for each item and each customer, fitted to who bought what",
    "ease": "a weight for each pair of items, fitted to who bought what",
}
# The settings that these three are fitted with (D121, D127). Validation keeps one of each, of
# equals the first, and the first is taken where there is nothing to choose on (D123).
TRIED = {
    "bm25": [dict(k1=100, b=0.25, neighbours=math.inf), dict(k1=1.2, b=0, neighbours=math.inf)],
    "als": [dict(factors=256, regularization=200, alpha=100, rounds=15),
            dict(factors=256, regularization=50, alpha=10, rounds=5)],
    "ease": [dict(regularization=200), dict(regularization=50)],
}  # fmt: skip
BATCH = "compare"
KIND = {core: kind for kind, core in OWN_SPLITS.items()}
DEFAULT = "video-games"  # whose settings a file gets without --settings (D106)
ALL = "all"  # each loss gets the best of the three studied settings for it
# Seeds per arm from which a difference speaks for the loss and not only for the trained
# models: the study's own minimum (METHODS 7.5) and the number its bootstrap's coverage was
# measured at (D056). With fewer, D103 gives the coverage.
ENOUGH_SEEDS = 5
# Epochs an arm of ARMS gets to beat 1.5 times MostPop before it stops (D035). The study's 300
# or 600 cost a small file hours, and D103 measured with 80. BERT4Rec and gSASRec keep the
# study's: gSASRec needed about 80 epochs to pass there.
START_LIMIT = 80
TIMED_STEPS = 20  # of a model that is dropped, to say how long the training will take (D105)
BYTES_PER_ROW = 300  # reading, sorting and splitting; 270 measured on 4.6 million rows (D103)
FEW = 0.1  # below this share of the file's customers the verdict is about regulars (D117)
AHEAD = "it was ahead on validation, the order before each customer's last"  # so chosen (D119)
FAR = 2.0  # a catalogue this many times beyond the study's smallest or largest is far outside


class Stop(Exception):
    """The command stops before or after training, and the message says what to do."""


def study_runs(dataset: str) -> dict[str, RunConfig]:
    """The final leave-one-out run of each arm in the study's plan for `dataset`: the settings
    its tuning selected and the limits they were trained with."""
    plan = load_plan(REPO_ROOT / "configs" / "plans" / f"m3-final-{dataset}.toml")
    return {r.arm: r for r in reversed(plan.runs) if (r.split, r.shuffle) == ("loo", "none")}


def study_sizes() -> dict[str, tuple[int, float]]:
    """The items and the interactions per user of each studied dataset after preprocessing."""
    rows = read(REPO_ROOT / "results" / "data" / "stats.csv")
    return {r["dataset"]: (int(r["items"]), int(r["interactions"]) / int(r["users"]))
            for r in rows if r["split"] == "loo" and r["dataset"] in STUDIED}  # fmt: skip


def free_bytes(device: torch.device) -> int | None:
    """Memory free for this process on the device, or on the host for a CPU: the smallest of
    what the system and the process's control groups leave. None where the system does not say."""
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[0]
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(x.split()[1]) * 1024 for x in lines if x.startswith("MemAvailable"))
    except OSError:  # not Linux: the physical memory is the bound
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            return None
    return min([free, *left_by_groups(Path("/proc/self/cgroup"), Path("/sys/fs/cgroup"))])


def left_by_groups(of: Path, root: Path) -> list[int]:
    """What the memory limits of the control groups that `of` names leave, those of the groups
    above each included, in cgroup v2 and v1 under `root` (D131). The file cache that the kernel
    can drop at once (inactive_file) counts as free, as it does in MemAvailable. In a container
    the path may be the host's, and its own group is then the top one here."""
    try:
        lines = of.read_text().splitlines()
    except OSError:
        return []
    left = []
    for number, names, path in (line.split(":", 2) for line in lines):
        if "memory" in names.split(","):
            top, files = root / "memory", ("memory.limit_in_bytes", "memory.usage_in_bytes")
            cache = "total_inactive_file"
        elif number == "0":
            top, files, cache = root, ("memory.max", "memory.current"), "inactive_file"
        else:
            continue
        group = top / path.lstrip("/")
        for at in (group, *group.parents):
            with suppress(OSError, ValueError):  # no such group here, or no limit: "max"
                limit, used = (int((at / f).read_text()) for f in files)
                stat = dict(x.split() for x in (at / "memory.stat").read_text().splitlines())
                left.append(limit - used + int(stat.get(cache, 0)))
            if at == top:
                break
    return left


def _gib(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def check_reading(rows: int) -> None:
    """Stops the reading of a file whose rows will not fit once they are sorted and split."""
    free, need = free_bytes(torch.device("cpu")), rows * BYTES_PER_ROW
    if free is not None and need > free:
        raise Stop(
            f"{rows:,} rows are read and preparing them takes about {_gib(need)}, with "
            f"{_gib(free)} free; --since YYYY-MM-DD reads the rows from that day on only"
        )


def simple_bytes(cfg: RunConfig, train: TrainSplit) -> float:
    """About the most memory that fitting a simple model takes, or scoring 1,024 users with it.
    The bytes per element are fitted to runs on made-up shops (D122)."""
    users, n = len(train.seqs), train.n_items + 1
    scores = 1024 * n
    if cfg.arm == "bm25":  # its table, twice while it is joined, and then a part of it sorted or
        pairs = shared_pairs(train)  # scores, for which the first copy may not be free yet
        return 24 * pairs + max(100 * pairs * min(ROWS / n, 1), 44 * scores)
    if cfg.arm == "als":  # the vectors of the customers and of the items, with copies
        one = 8 * cfg.params["factors"]
        return max(one * (3 * max(users, n) + min(users, n)), one * 2 * n + 21 * scores)
    if cfg.arm == "ease":  # its matrix of items by items, which is inverted in place
        return 4 * n**2 + 21 * scores
    return (52 if cfg.arm == "transition" else 17) * scores


def needed_bytes(cfg: RunConfig, train: TrainSplit) -> tuple[float, float]:
    """About the most memory training and scoring take, and the part of it that is full
    cross-entropy's scores, one per labelled position and item. The bytes per element are
    fitted to runs on a CPU (D103)."""
    if cfg.arm in SIMPLE:
        return 0.3 * 2**30 + simple_bytes(cfg, train), 0
    n, dim = train.n_items, cfg.params["dim"]
    lengths = np.minimum(train.seqs.lengths() - 1, cfg.max_len)
    # Of a random batch: its mean and four standard deviations.
    positions = BATCH_SIZE * lengths.mean() + 4 * math.sqrt(BATCH_SIZE) * lengths.std()
    if cfg.arm == "bert4rec":
        positions *= cfg.params["mask_prob"]
    elif cfg.arm != "sasrec-ce":
        positions = 0
    if chunk := cfg.params.get("ce_chunk"):
        positions = min(positions, chunk)
    logits = 16 * positions * n  # scores, their fp32 copy, the softmax and its gradient
    tables = 32 * n * dim  # weights, gradient, Adam's two moments, and the checkpoints' copies
    layers = 64 * BATCH_SIZE * cfg.max_len * dim * (cfg.params.get("blocks", 0) + 1)
    scoring = 17 * 1024 * n  # evaluation scores 1,024 users at a time
    return 0.3 * 2**30 + tables + max(logits + layers, scoring), logits


def unscored(cfgs: list[RunConfig], runs_dir: Path, tested: bool) -> list[RunConfig]:
    """The runs of the arms that do not have all their scores in `runs_dir`: of each run on
    validation, and of the setting ahead there on test data. The others take no memory any more."""

    def scored(arm: str) -> bool:
        runs = [c for c in cfgs if c.arm == arm]
        has = lambda f, of: all((run_dir_of(c, runs_dir) / f).exists() for c in of)  # noqa: E731
        if not has("summary.json", runs):
            return False
        kept = choose([c for c in runs if c.seed == runs[0].seed], runs_dir)[0][arm]
        return not tested or has("test.json", [c for c in runs if c.tag == kept])

    return [c for c in cfgs if not scored(c.arm)]


def without_ease(
    cfgs: list[RunConfig], waiting: list[RunConfig], train: TrainSplit
) -> tuple[list[RunConfig], list[str]]:
    """The runs without those of EASE where they are among the `waiting` and its matrix does not
    fit into the memory of the host, and the line that says so (D127). Where EASE is all there
    is, `check_training` stops."""
    others = [c for c in cfgs if c.arm != "ease"]
    ease = [c for c in waiting if c.arm == "ease"]
    free = free_bytes(torch.device("cpu"))
    if not others or not ease or free is None:
        return cfgs, []
    need = max(needed_bytes(c, train)[0] for c in ease)
    if need <= free:
        return cfgs, []
    return others, [
        f"EASE is left out: its matrix of {train.n_items:,} by {train.n_items:,} items may take "
        f"{_gib(need)}, with {_gib(free)} free"
    ]


def check_training(cfgs: list[RunConfig], train: TrainSplit, device: torch.device, log) -> None:
    """Stops before any training when an arm will not fit, and names the flag that helps. BM25,
    ALS and EASE are fitted and scored on the CPU, whatever the device."""
    most = {}
    for cfg in {(c.arm, c.tag): c for c in cfgs}.values():
        where = torch.device("cpu") if cfg.arm in TRIED else device
        free = free_bytes(where)
        if free is None:
            log("[compare] the free memory of this system is unknown; not checked")
            return
        need, logits = needed_bytes(cfg, train)
        if need <= free:
            most[where.type] = max((need, free), most.get(where.type, (0, 0)))
            continue
        if cfg.arm == "sasrec-ce" and need - logits < free:
            chunk = int((free - need + logits) / 2 / (16 * train.n_items))
            help_ = f"--ce-chunk {2 ** max(chunk, 1).bit_length() // 2} computes the same loss in "
            help_ += "slices, more slowly; or leave the arm out with --arms"
        else:
            help_ = "leave the arm out with --arms, or give fewer rows with --since"
        raise Stop(f"{cfg.arm} may take {_gib(need)} for {train.n_items:,} items, with "
                   f"{_gib(free)} free: {help_}")  # fmt: skip
    for where, (need, free) in most.items():
        log(f"[compare] memory ({where}): at most about {_gib(need)} of {_gib(free)} free")


def epoch_seconds(
    cfg: RunConfig, train: TrainSplit, device: torch.device, scored: EvalSplit | None = None
) -> float:
    """About the seconds of an epoch on this machine and, with `scored`, of the scoring after
    it, from a few steps of a model that is then dropped."""
    model = run.ARMS[cfg.arm](cfg, train, device)
    rows = model.data.rows
    steps = math.ceil(len(rows) / BATCH_SIZE)

    def seconds(n: int) -> float:
        model.data.rows = rows[:: max(1, len(rows) // (n * BATCH_SIZE))][: n * BATCH_SIZE]
        start = time.perf_counter()
        model.train_epoch(train, 0)
        return (time.perf_counter() - start) / math.ceil(len(model.data.rows) / BATCH_SIZE)

    seconds(2)  # the first steps are slower than the rest
    total = seconds(TIMED_STEPS) * steps
    if scored is not None:
        n = min(len(scored), 1024)  # users scored at a time
        inputs = replace(scored.inputs, indptr=scored.inputs.indptr[: n + 1])
        start = time.perf_counter()
        with suppress(NonFiniteScores):  # the run itself will say so
            evaluate(model.score, replace(scored, inputs=inputs, targets=scored.targets[:n]),
                     cfg.max_len, device)  # fmt: skip
        total += (time.perf_counter() - start) * len(scored) / n
    return total


def say_time(cfgs: list[RunConfig], splits: SplitSet, runs_dir: Path, device, log) -> None:
    """Before the first run: how long an epoch of each arm takes here, and about how long all
    runs do, from the earliest end that their patience allows to their last epoch. With several
    settings an arm's later seeds have those that its first seed keeps, so they count with the
    mean of its times."""
    waiting = [c for c in cfgs if c.arm not in SIMPLE
               and not (run_dir_of(c, runs_dir) / "summary.json").exists()]  # fmt: skip
    if not waiting:
        return
    first = {}  # one run for each arm and settings
    for cfg in waiting:
        first.setdefault((cfg.arm, cfg.tag), cfg)
    arms = {}  # of each run the seconds of an epoch, of the shortest run and of the longest
    for (arm, _), cfg in first.items():
        epochs = np.array([1, min(cfg.patience + 1, cfg.max_epochs), cfg.max_epochs])
        pace = epoch_seconds(cfg, splits.train, device, splits.validation)
        arms.setdefault(arm, []).append(pace * epochs)
    seeds = len({c.seed for c in waiting})
    whole = sum(sum(t) + (seeds - 1) * sum(t) / len(t) for t in arms.values())
    each = listing([f"{duration(sum(t)[0] / len(t))} for {ARM_NAMES[a]}" for a, t in arms.items()])
    in_all = " to ".join(dict.fromkeys(duration(x) for x in whole[1:]))
    patience, last = (" or ".join(str(n) for n in sorted({getattr(c, k) for c in waiting}))
                      for k in ("patience", "max_epochs"))  # fmt: skip
    log(f"[compare] an epoch takes about {each} on this machine. A run ends {patience} epochs "
        f"after its best validation score, and after {last} in any case, so all runs take about "
        f"{in_all}. On a shop with 3,615 customers they took 92 to 192 epochs. After a stop the "
        "same command goes on")  # fmt: skip


def prepare(
    path: Path, flags: dict, out: Path, since: str | None, core: int, log
) -> tuple[SplitSet, list[str], int]:
    """Read the file, say what was dropped and why, and split it by orders. Also returns what it
    said, which the result repeats, and the number of the file's customers."""
    after = parse_time(since) if since else None
    if since and after is None:
        raise Stop(f"--since {since!r} is no time; write 2024-01-31")
    more = {"since": after[0]} if after else {}
    df, info = read_own(path, flags, out / "bad-rows.csv", check=check_reading, **more)
    events = build_log(by_event(df))
    first, last = df["ts"].min(), df["ts"].max()
    twice = [x for role in ("user", "item") if (x := written_twice(role, df[role].unique()))]
    del df
    stored = log_path(out / "data", OWN)
    if stored.exists() and Log.load(stored, keys=False).fingerprint() != events.fingerprint():
        raise Stop(
            f"{out} was started with other rows; name another --dir, or give the file, the "
            "columns and --since it was started with"
        )
    kept = kcore_mask(events.user, events.item, K_CORE)
    if not kept.any():
        raise Stop(
            f"nothing is left of {len(events):,} interactions after the 5-core: the study needs "
            f"users and items with {K_CORE} interactions or more each"
        )
    if not stored.exists():
        part = stored.with_name("part.npz")
        events.save(part)
        part.replace(stored)  # whole or not there, wherever the command is stopped
    load_splits.cache_clear()
    splits, _ = load_splits(out / "data", OWN, KIND[core])
    if not len(splits.validation):
        raise Stop(
            "no user has three orders with items new to them, and the comparison asks for the "
            "last two; rows of one user and time are one order"
        )
    twice += returns(path, info)
    named = ", ".join(f"{role} from {name!r}" for role, name in info["columns"].items())
    units = " and ".join(f"{n:,} in {unit}" for unit, n in info["notations"].items())
    dates = " to ".join(str(np.datetime64(int(t), "ms").astype("datetime64[D]"))
                        for t in (first, last))  # fmt: skip
    rows, repeats, dropped, left = preparation_lines(info, events, splits.meta, f"{core}-core")
    said = [f"{named}; times: {units}, {dates}", rows]
    records, long = info["long"]
    for reason, lines in info["lines"].items():
        n = info["skipped"][reason]
        said.append(f"{reason}: line {', '.join(lines)}{', ...' if n > len(lines) else ''}")
    if info["lines"]:
        said.append(f"every such row is in {out / 'bad-rows.csv'}")
    said.append(repeats)
    if info["rows_read"] - info["rows_skipped"] > len(events):
        said.append(
            "a repeat is a customer coming back to an item. The study recommends only items new "
            "to the customer, so this comparison says nothing about repeat purchases"
        )
    said += [dropped, left, *twice]
    if records:
        said.append(
            f"rows that span several lines: {records:,}, with {long:,} lines in all. If your "
            "file has one row per line, a stray quote joined them: export the user, item and time "
            "columns only"
        )
    for line in [*said, question(splits)]:
        log(f"[compare] {line}")
    return splits, said, len(events.user_keys)


def written_twice(role: str, ids: np.ndarray) -> str:
    """A warning when ids differ only by a `.0`, as programs write whole numbers in a column
    with gaps: each such pair counts as two."""
    pairs = sorted(set(ids) & {f"{i}.0" for i in ids})
    if not pairs:
        return ""
    return (
        f"WARNING: {len(pairs):,} {role} ids are there twice, with and without .0 at the end, as "
        f"{pairs[0][:-2]} and {pairs[0]}, and each counts as two {role}s. Write them in one way "
        "and run again with another --dir"
    )


def question(splits: SplitSet) -> str:
    """What the scores measure, and for how many users."""
    n, users, core = splits.meta["asked"], splits.meta["users"], OWN_SPLITS[splits.kind]
    also = "" if core == K_CORE else (
        f" Users and items asked about are those of the {K_CORE}-core, so the validation scores "
        f"can be set beside those of --core {K_CORE}, to choose between the two."
    )  # fmt: skip
    return (
        f"The question is what a user's next order holds. {n:,} of {users:,} users have the three "
        "orders it takes: the last is the test, the one before it validation, and the history is "
        "all rows from before the order. Rows of one user and time are one order. The item asked "
        "for is one of the order that the user had not bought before, the first by event id. The "
        "models have also learned from what other customers bought after that order, which nobody "
        "has yet on the day the lists are written." + also
    )


def settings(splits: SplitSet, dataset: str | None) -> tuple[tuple[str, ...], list[str]]:
    """The studied datasets whose settings are trained, and what the result says of them."""
    sizes, n = study_sizes(), splits.n_items
    if dataset == ALL:
        used, said = STUDIED, ["no other settings than these were tried on your file"]
    else:
        used = (dataset or DEFAULT,)
        rule = "as --settings asks" if dataset else "which every file gets without --settings"
        said = [
            f"the networks' settings are those the study tuned on {DATASET_NAMES[used[0]]}, "
            f"{rule}. That they suit your file is a guess: none of them was tuned on it",
            "every loss had the settings of this one dataset. On some of the four shops' files "
            "this was measured on, another choice turned the order of full cross-entropy and "
            f"sampled softmax round. `--settings {ALL}` gives each loss its own best of the "
            "study's three on validation, and trains the first seed three times for it",
        ]
    items = [x for x, _ in sizes.values()]
    low, high = min(items), max(items)
    if not low / FAR <= n <= high * FAR:
        said.append(
            f"your {n:,} items lie far outside the study's {low:,} to {high:,}, so its settings "
            "are a weak guess"
        )
    return used, said


def configs(
    splits: SplitSet, datasets, arms, seeds, max_epochs: int | None, ce_chunk: int | None
) -> list[RunConfig]:
    """For each of the datasets one run per arm and seed: the study's final run of that arm on
    it, on the file, with the dataset as its tag. A simple model runs once with each setting of
    TRIED, and BM25 and EASE read whole histories. The inputs of the others are as long as the
    study's, or as the longest history when that is shorter, which cuts padding only."""
    longest = splits.meta["longest_input"]
    source = {d: study_runs(d) for d in datasets}
    out = []
    for dataset, seed, arm in product(datasets, seeds, arms):
        cfg = replace(source[dataset]["mostpop" if arm in SIMPLE else arm], arm=arm,
                      batch=BATCH, dataset=OWN, split=splits.kind, seed=seed)  # fmt: skip
        if arm in SIMPLE:
            if (dataset, seed) == (datasets[0], seeds[0]):
                whole = longest if arm in WHOLE else SPECS[OWN].max_len
                for params in TRIED.get(arm, [{}]):
                    tag = "-".join(f"{v:g}" for v in params.values())
                    out.append(replace(cfg, max_len=whole, tag=tag, params=params))
            continue
        more = {"ce_chunk": ce_chunk} if ce_chunk and arm == "sasrec-ce" else {}
        limits = {"start_limit": START_LIMIT} if arm in ARMS else {}
        if max_epochs:
            limits = {"start_limit": max_epochs, "max_epochs": max_epochs}
        out.append(replace(
            cfg, tag=dataset, params=cfg.params | more, **limits,
            max_len=min(SPECS[dataset].max_len, longest),
        ))  # fmt: skip
    return out


def as_begun(cfg: RunConfig, runs_dir: Path) -> RunConfig:
    """The run with the start limit it was begun with, where that was another default."""
    path = run_dir_of(cfg, runs_dir) / "config.json"
    if not path.exists():
        return cfg
    return replace(cfg, start_limit=json.loads(path.read_text(encoding="utf-8"))["start_limit"])


def plan_text(cfgs: list[RunConfig]) -> str:
    """The runs as a plan that `seqrec run` reads."""
    fields = ("arm", "split", "seed", "tag", "max_epochs", "patience", "start_limit", "guard_hours",
              "max_len")  # fmt: skip
    lines = [
        "# Written by `seqrec compare`. The tag names the settings of a run: the studied dataset "
        "they come from, or those of BM25, ALS and EASE.",
        f'batch = "{BATCH}"\n\n[defaults]\ndataset = "{OWN}"\nphase = "final"',
    ]
    for cfg in cfgs:
        params = ", ".join(f"{k} = {_value(v)}" for k, v in cfg.params.items())
        body = "\n".join(f"{f} = {_value(getattr(cfg, f))}" for f in fields)
        lines.append(f"\n[[runs]]\n{body}\nparams = {{ {params} }}")
    return "\n".join(lines) + "\n"


def read_summary(cfg: RunConfig, runs_dir: Path) -> dict:
    return json.loads((run_dir_of(cfg, runs_dir) / "summary.json").read_text(encoding="utf-8"))


def setting(cfg: RunConfig) -> str:
    """The settings of a run in words: the dataset they come from, or the numbers of BM25, ALS and
    EASE; empty for an arm that has none."""
    if cfg.arm not in TRIED:
        return DATASET_NAMES.get(cfg.tag, "")
    s = cfg.params
    if cfg.arm == "bm25":
        near = "all" if s["neighbours"] == math.inf else s["neighbours"]
        return f"K1 {s['k1']:g}, B {s['b']:g}, {near} neighbours"
    if cfg.arm == "ease":
        return f"lambda {s['regularization']:g}"
    return (f"{s['factors']} factors, regularization {s['regularization']:g}, alpha "
            f"{s['alpha']:g}, {s['rounds']} rounds")  # fmt: skip


def highest(cfgs: Sequence[RunConfig], score: dict[tuple[str, str], float]) -> RunConfig:
    """The run of one arm with the highest score by its arm and tag, of equals the first. One
    without a score comes last."""
    return max(cfgs, key=lambda c: score.get((c.arm, c.tag), -1))


def choose(cfgs: list[RunConfig], runs_dir: Path) -> tuple[dict[str, str], list[str]]:
    """For each arm the tag of the settings that gave it the highest validation NDCG@10, and all
    these scores: the losses in a table, a simple model in a line. A run that diverged has none,
    and one that stopped at a limit has its epochs beside it, since the settings not kept are
    named nowhere else."""
    found = {(c.arm, c.tag): read_summary(c, runs_dir) for c in cfgs}
    score = {k: s["validation"]["ndcg@10"] for k, s in found.items() if s["status"] == "trained"}
    limited = {k for k in score if found[k]["truncated"]}
    arms = {c.arm: [x for x in cfgs if x.arm == c.arm] for c in cfgs}
    kept = {a: highest(x, score).tag for a, x in arms.items()}

    def cell(k: tuple[str, str]) -> str:
        if k not in score:
            return "diverged"
        epochs = f" ({found[k]['best_epoch'] + 1} of {found[k]['epochs']})" if k in limited else ""
        return f"{score[k]:.4f}{epochs}"

    lines, losses = [], [a for a in arms if a not in SIMPLE]
    if losses:
        rows = [[ARM_NAMES[a], *(cell((a, d)) for d in STUDIED)] for a in losses]
        said = f"Each loss kept the settings that scored highest for it, on seed {cfgs[0].seed}:"
        header = ["Validation NDCG@10", *(DATASET_NAMES[d] for d in STUDIED)]
        lines += ["", said, "", table(header, rows)]
    if limited:
        lines += ["", "In brackets, for a run that stopped at a limit and not by patience: its "
                  "best epoch and its last. Where the two are close, more epochs may raise the "
                  "score."]  # fmt: skip
    for arm in [a for a in arms if a in SIMPLE]:
        each = "; ".join(f"{cell((arm, c.tag))} with {setting(c)}" for c in arms[arm])
        lines += ["", f"{ARM_NAMES[arm]} kept the setting that scored highest for it on "
                  f"validation, NDCG@10: {each}."]  # fmt: skip
    return kept, lines


def kept_setting(arm: str, events: Log, kind: str) -> tuple[dict, str]:
    """The setting of a simple model that `compare` keeps on these rows, and what to say of it.
    `seqrec lists` has no directory of a comparison, so it makes the same split, fits, scores and
    choice again (D123). Where no user has three orders there is nothing to choose on."""
    if arm not in TRIED:
        return {}, ""
    asked = kcore_mask(events.user, events.item, K_CORE).any()
    splits = build_splits(events, kind)[0] if asked else None
    if not asked or not len(splits.validation):
        cfg = RunConfig(BATCH, OWN, kind, arm, 1, "final", params=TRIED[arm][0])
        return cfg.params, (f"{ARM_NAMES[arm]} has the setting {setting(cfg)}: no customer has "
                            "the three orders that a choice takes")  # fmt: skip

    def scored(cfg: RunConfig) -> float:  # its model is gone before the next one is fitted
        model = run.ARMS[arm](cfg, splits.train, torch.device("cpu"))
        return evaluate(model.score, splits.validation, cfg.max_len).metrics["ndcg@10"]

    cfgs = configs(splits, STUDIED[:1], (arm,), (1,), None, None)
    score = {(arm, c.tag): scored(c) for c in cfgs}
    kept = highest(cfgs, score)
    return kept.params, (
        f"{ARM_NAMES[arm]} has the setting {setting(kept)}: of {len(cfgs)} it scored highest on "
        f"the validation orders of these files, NDCG@10 {score[arm, kept.tag]:.4f}. `seqrec "
        "compare` chooses in the same way"
    )


def mean(rows: list[dict], metric: str) -> float:
    return float(np.mean([r[metric] for r in rows]))


def scores(
    cfgs: list[RunConfig], runs_dir: Path, tested: bool
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, float], list[str]]:
    """Each arm's summaries and test scores, a seed each; its mean NDCG@10 on validation, the
    highest first, since what is chosen is chosen there (D119); and a line for each run without
    one."""
    summaries, tests, lost = {}, {}, []
    for cfg in cfgs:
        summary = read_summary(cfg, runs_dir)
        if summary["status"] != "trained":  # diverged at its first epoch: no scores at all
            lost.append(f"{cfg.run_id} {summary['status']} and is left out.")
            continue
        summaries.setdefault(cfg.arm, []).append(summary)
        if tested:
            text = (run_dir_of(cfg, runs_dir) / "test.json").read_text(encoding="utf-8")
            tests.setdefault(cfg.arm, []).append(json.loads(text)["test"])
    if not summaries:
        raise Stop(f"no run gave a score: {' '.join(lost)}")
    means = {a: mean([s["validation"] for s in x], "ndcg@10") for a, x in summaries.items()}
    return summaries, tests, {a: means[a] for a in sorted(means, key=means.get, reverse=True)}, lost


def lists_command(
    paths: Sequence[Path], flags: dict[str, str | None], core: int, since: str | None
) -> str:
    """The `seqrec lists` that fits a simple model as the comparison did; the model's name goes
    at its end (D113)."""
    words = ["uv", "run", "seqrec", "lists", *map(str, paths)]
    if any(p.suffix == ".parquet" for p in paths):
        words[2:2] = ["--with", "pyarrow"]
    given = flags | {"core": core if core != K_CORE else None, "since": since}
    words += [w for k, v in given.items() if v for w in (f"--{k}", str(v))]
    return (shlex.join if os.name == "posix" else subprocess.list2cmdline)([*words, "--model"])


def result(
    cfgs: list[RunConfig], runs_dir: Path, tested: bool, splits: SplitSet, lists: str,
    customers: int,
) -> list[str]:  # fmt: skip
    """What the runs show: first whether the best trained network beats the best of the simple
    models, with its seeds, then what to use, what the intervals cover and the table. The best
    are those ahead on validation, and the test data judge them (D119). `lists` is the command
    that writes a simple model's lists, and `customers` the number in the file."""
    summaries, tests, score, lost = scores(cfgs, runs_dir, tested)
    ranks = {}
    for cfg in cfgs if tested else []:
        if read_summary(cfg, runs_dir)["status"] == "trained":
            with np.load(run_dir_of(cfg, runs_dir) / "test_ranks.npz") as kept:  # D056
                ranks.setdefault(cfg.arm, []).append(ndcg(kept["test"]))
    test = {a: mean(x, "ndcg@10") for a, x in tests.items()}
    trained = [a for a in score if a not in SIMPLE]
    simple = [a for a in score if a in SIMPLE]
    users = len(splits.validation)
    reference = next(iter(simple or [a for a in trained if a == REFERENCE] or trained))
    used = {c.arm: setting(c) for c in cfgs}
    seeds = [len(summaries[a]) for a in trained]

    def rival(arm: str, arms: list[str]) -> list[tuple[str, str]]:
        """The pair of `arm` and the highest of the others on the test items, if there are any."""
        others = [a for a in arms if a != arm]
        return [(arm, max(others, key=test.get))] if others else []

    pairs = []
    if tested:
        pairs = [(a, reference) for a in summaries if a != reference]
        pairs += [x for kind in (trained, simple) if kind for x in rival(kind[0], kind)]
        pairs += rival(trained[0], simple) if trained else []
        pairs = list(dict.fromkeys(pairs))
    found = {}
    if pairs:
        with np.errstate(divide="ignore", invalid="ignore"):
            rows = intervals({a: np.stack(x) for a, x in ranks.items()}, pairs)
        if users == 1:  # each resample is that one user, so the interval has no width
            rows = [(math.nan,) * 3] * len(pairs)
        found = {x: dict(zip(("estimate", "low", "high"), row, strict=True))
                 for x, row in zip(pairs, rows, strict=True)}  # fmt: skip

    def row(a: str) -> list[str]:
        runs = summaries[a]
        cells = [ARM_NAMES[a], used[a], str(len(runs)), f"{score[a]:.4f}"]
        if tested:
            against = "reference"
            if a != reference:
                d = found[a, reference]
                against = interval(d) if whole(d) else "no interval: too few hits"
            cells += [f"{test[a]:.4f}", f"{mean(tests[a], 'hr@10'):.4f}", against]
        epochs = "" if a in SIMPLE else (
            f"{span([s['best_epoch'] + 1 for s in runs], 'd')} of "
            f"{span([s['epochs'] for s in runs], 'd')}")  # fmt: skip
        stops = "" if a in SIMPLE else ", ".join(dict.fromkeys(s["stop_reason"] for s in runs))
        # A simple model is fitted before its one epoch, which only scores.
        seconds = sum(s["wall_s"] + s.get("build_s", 0) for s in runs)
        return [*cells, epochs, stops, f"{seconds / 60:.1f}"]

    asked = f"on the test items of {users:,} users"

    def judged(arm: str, arms: list[str]) -> str:
        return "".join(f" {against_next(*x, found[x], asked)}" for x in rival(arm, arms))

    best = next(iter(score))
    if tested and trained and simple:
        network = trained[0]
        verdict, so = against_simple(network, reference, found[network, reference],
                                     len(summaries[network]), asked)  # fmt: skip
        head = [verdict]
        if so:
            head += [f"{so} use {ARM_NAMES[reference]}: of the simple models {AHEAD}."
                     f"{judged(reference, simple)}", use(reference, used[reference], lists),
                     f"Of the trained networks {ARM_NAMES[network]} was ahead on validation."
                     f"{judged(network, trained)}" if len(trained) > 1 else ""]  # fmt: skip
        else:
            head.append(f"So use {ARM_NAMES[network]}: of the trained networks {AHEAD}."
                        f"{judged(network, trained)}")  # fmt: skip
            if rival(network, simple) != [(network, reference)]:
                head[-1] += judged(network, simple)
    elif tested:
        begin = f"With {count_seeds(len(summaries[best]))}, use" if trained else "Use"
        head = [f"{begin} {ARM_NAMES[best]}: {AHEAD}.{judged(best, list(score))}"]
        if len(score) == 1:
            head = [f"{ARM_NAMES[best]} alone has a score on this file, so nothing was compared."]
        head += [use(best, used[best], lists)] if simple else []
    else:
        with_ = f" with {count_seeds(len(summaries[best]))}" if best in trained else ""
        head = [f"{ARM_NAMES[best]}{with_} scored highest on this file, on validation, of "
                f"{users:,} users."]  # fmt: skip
    head[0] += f" {reach(users, customers, splits)}"
    header = ["Arm", "Settings", "Seeds", "Validation NDCG@10"]
    if tested:
        header += ["Test NDCG@10", "Test HR@10", f"Against {ARM_NAMES[reference]} (95% interval)"]
    header += ["Best epoch", "Stopped by", "Minutes"]
    below = [table(header, [row(a) for a in score]).rstrip("\n"), "", *lost]
    if not tested:
        chosen = "Each arm's best epoch was chosen on these same users, so no interval is given. "
        head.append(
            (chosen if seeds else "")
            + "Without --validation-only the command reads test data, once per run."
        )
    elif found:
        head.append(seeds_line(seeds, users))
    limited = [ARM_NAMES[a] for a, x in summaries.items() if any(s["truncated"] for s in x)]
    if limited:
        below.append(f"{listing(limited)} stopped at a limit, not by patience, which counts once "
                     "a run beats MostPop by half. Where the best epoch is near the last one, more "
                     "epochs may raise the score: `--max-epochs` sets the limit, in another "
                     "`--dir`.")  # fmt: skip
    return [x for line in head if line for x in (line, "")] + below


def reach(asked: int, customers: int, splits: SplitSet) -> str:
    """Of how many of the file's customers the verdict speaks (D117)."""
    said = f"The comparison speaks of {asked:,} of the {customers:,} customers in the file"
    if asked >= FEW * customers:
        return f"{said}."
    said += (f", {asked / customers:.1%}: the regulars, each with three orders and five different "
             "items or more. ")  # fmt: skip
    if OWN_SPLITS[splits.kind] == K_CORE:
        return (f"{said}`--core 2` lets the models learn from more customers and asks about the "
                "same regulars.")  # fmt: skip
    return f"{said}The models learned from {splits.meta['users']:,} customers."


def whole(difference: dict) -> bool:
    return all(math.isfinite(v) for v in difference.values())


def count_seeds(n: int) -> str:
    return "one seed" if n == 1 else f"{n} seeds"


def use(simple: str, chosen: str, lists: str) -> str:
    """What a simple model goes by, its setting, how to get lists from it, and what to do for a
    server."""
    with_ = f"Validation chose {chosen}. " if chosen else ""
    again = ", with the setting that it chooses in the same way," if chosen else ""
    return (
        f"{ARM_NAMES[simple]} goes by {GOES_BY[simple]}. {with_}`{lists} {simple}` fits it to all "
        f"rows{again} and writes ten items for each customer. `--for-sale FILE` keeps the lists "
        "to what you still sell. recserve serves lists live, and they differ from these: its "
        "default bundle needs no training and joins ALS, in a setting of its own, with counts of "
        "items bought close together and with best sellers. In a clone of "
        "https://github.com/sHyanorn/recserve, "
        "`make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its "
        "lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether "
        "they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md."
    )


def gap(difference: dict) -> tuple[str, str]:
    """A difference of mean log NDCG@10 in words, and its interval."""
    estimate, low, high = (100 * math.expm1(difference[k]) for k in ("estimate", "low", "high"))
    by = f"{abs(estimate):.1f}% {'higher' if estimate >= 0 else 'lower'} in NDCG@10"
    return by, f"95% interval {low:+.1f}% to {high:+.1f}%"


def against_simple(
    network: str, simple: str, difference: dict, seeds: int, asked: str
) -> tuple[str, str]:
    """The shop's question: whether the best trained network beats the best of the simple
    models. Where that is not shown, also how to begin the sentence that names the latter."""
    begin = f"With {count_seeds(seeds)}, "
    rival = f"{ARM_NAMES[simple]}, which is fitted in minutes"
    if not whole(difference):
        return (f"{begin}there are too few hits {asked} to say whether a trained network beats "
                f"{rival}.", "Until more is known,")  # fmt: skip
    verdict, so = "is not shown to beat", "Until it is,"
    if difference["low"] > 0:
        verdict, so = "beats", ""
    elif difference["high"] < 0:
        verdict, so = "does not beat", "So"
    by, within = gap(difference)
    return (f"{begin}the best trained network {verdict} the best simple model on this file: "
            f"{ARM_NAMES[network]} scores {by} than {rival} ({within}), {asked}.", so)  # fmt: skip


def against_next(arm: str, other: str, difference: dict, asked: str) -> str:
    """Whether the test items separate the arm ahead on validation from another (D119)."""
    a, b = ARM_NAMES[arm], ARM_NAMES[other]
    if not whole(difference):
        return f"There are too few hits {asked} to separate {a} from {b}."
    by, within = gap(difference)
    if difference["low"] <= 0 <= difference["high"]:
        return f"This file does not separate {a} from {b}: {asked} {a} scores {by} ({within})."
    said = f"O{asked[1:]} {a} scores {by} than {b} ({within}), so they "
    if difference["low"] > 0:
        return f"{said}bear the choice out."
    return f"{said}speak against the choice: compare again when newer orders are in."


def seeds_line(seeds: list[int], users: int) -> str:
    """What the intervals cover with these numbers of seeds, one for each arm that learns. A
    diverged run leaves its arm with fewer than the others."""
    if not seeds:
        return f"The intervals draw the {users:,} test users anew."
    if max(seeds) == 1:
        return (
            f"The intervals hold for these trained models: they draw the {users:,} test users "
            f"anew and know one seed per arm. Whether the loss makes the difference with these "
            f"settings takes {ENOUGH_SEEDS} seeds: --seeds 1 2 3 4 5."
        )
    n = span(seeds, "d")
    text = f"The intervals draw the {users:,} test users and the {n} seeds of each arm anew."
    if min(seeds) < ENOUGH_SEEDS:
        text += (
            f" Fewer than {ENOUGH_SEEDS} seeds understate how much training varies, so they still "
            "speak for these trained models more than for the loss."
        )
    return text


def compare(
    path: Path,
    out: Path,
    device: torch.device,
    flags: dict[str, str | None],
    arms=ARMS,
    seeds=(1,),
    dataset: str | None = None,
    since: str | None = None,
    max_epochs: int | None = None,
    ce_chunk: int | None = None,
    validation_only: bool = False,
    core: int = K_CORE,
    log=print,
) -> int:
    """The command; returns its exit status. Run again with the same flags it goes on where it
    stopped, and with more arms or seeds it trains only those."""
    if out.resolve().is_relative_to((REPO_ROOT / "results").resolve()):
        raise Stop("--dir must lie outside results/, which holds the study's results only")
    if not path.is_file():
        raise Stop(f"there is no file {path}")
    try:
        git_commit()  # which every run records
    except RuntimeError as err:
        raise Stop(f"{err}; a ZIP download has no commit: clone it with git") from err
    try:
        splits, facts, customers = prepare(path, flags, out, since, core, log)
    except BadFile as err:
        raise Stop(str(err)) from err
    arms, seeds = tuple(dict.fromkeys(arms)), tuple(dict.fromkeys(seeds))
    if all(a in SIMPLE for a in arms):  # which have no settings
        used, said = STUDIED[:1], []
    else:
        used, said = settings(splits, dataset)
    cfgs = configs(splits, used, arms, seeds, max_epochs, ce_chunk)
    runs_dir = out / "runs"
    waiting = unscored(cfgs, runs_dir, not validation_only)
    cfgs, left_out = without_ease(cfgs, waiting, splits.train)
    for line in left_out:
        log(f"[compare] {line}")
    said = left_out + said
    if not max_epochs:
        cfgs = [as_begun(c, runs_dir) for c in cfgs]
    if clash := config_conflicts(cfgs, runs_dir):
        raise Stop(f"{out} holds {clash[0]} from other flags; give those it was started with, or "
                   "name another --dir")  # fmt: skip
    check_training(unscored(cfgs, runs_dir, not validation_only), splits.train, device, log)
    say_time(cfgs, splits, runs_dir, device, log)

    def train(cfgs: list[RunConfig], plan: Path) -> None:
        plan.write_text(plan_text(cfgs), encoding="utf-8")
        log(f"[compare] the runs and their settings are in {plan}")
        if run_batch(plan, runs_dir, out / "data", device, log=log):
            raise Stop(
                "a run failed and no test data were read; error.txt in its directory under "
                f"{runs_dir} says why. Delete that directory to train the run anew"
            )

    tried = []
    first = [c for c in cfgs if c.seed == seeds[0]]
    several = [c for c in first if [x.arm for x in first].count(c.arm) > 1]
    if several:  # the first seed chooses, and only the runs kept go on to test data
        train(several, out / "tuning.toml")
        kept, tried = choose(several, runs_dir)
        cfgs = [c for c in cfgs if kept.get(c.arm, c.tag) == c.tag]
    plan = out / "plan.toml"
    train(cfgs, plan)
    if not validation_only and test_batch(plan, runs_dir, out / "data", device, log=log):
        raise Stop("a test read failed or was refused, as the lines above say")
    lists = lists_command([path], flags, core, since)
    lines = result(cfgs, runs_dir, not validation_only, splits, lists, customers) + tried
    at = next(n for n, line in enumerate(lines) if line.startswith("|"))
    lines[at:at] = [question(splits), ""]
    lines += ["", *(f"{line[0].upper()}{line[1:]}." for line in said)]
    lines += ["", "What was read:", "", *(f"- {line[0].upper()}{line[1:]}." for line in facts)]
    text = "\n".join(lines) + "\n"
    (out / "result.md").write_text(text, encoding="utf-8")
    log("\n" + text)
    return 0
