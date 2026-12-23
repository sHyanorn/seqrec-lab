"""The measurement registered in D110: does SASRec with full cross-entropy rank a user's next
order better when it is trained on later orders and no longer on the next row?

usage: python scripts/next_order.py FILE OUT --seeds 1 2 3 [--ways order every both]

FILE is a shop's file as `seqrec compare` takes it. Each run is one of `compare`, on validation
data only, with a thread of its own, four at a time. The same command goes on after a stop. At
the end, and with --report alone, it prints the table of D110.
"""

import argparse
import json
import multiprocessing
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from seqrec import models  # noqa: F401  registers the arms
from seqrec.analysis.bootstrap import ndcg
from seqrec.data.registry import OWN
from seqrec.data.splits import EvalSplit, Sequences
from seqrec.data.store import load_splits
from seqrec.eval.ranking import evaluate
from seqrec.models.batches import WAYS, Orders
from seqrec.runner.compare import configs, prepare
from seqrec.runner.run import ARMS, execute, run_dir_of

CPU = torch.device("cpu")
TODAY = "row"
RESAMPLES = 10_000


def runs(splits, ways, seeds):
    """One run for each seed and way. An epoch is a pass over the users that give a pair, fewer
    with "order" and "every", so their limits in epochs are those of the same number of steps."""
    lengths = splits.train.seqs.lengths()
    more = (lengths >= 2).sum() / len(Orders(splits.train, CPU).several)
    out = []
    for cfg in configs(splits, ("video-games",), ("sasrec-ce",), seeds, None, None):
        for way in (TODAY, *ways):
            factor = more if way in ("order", "every") else 1
            limits = {k: round(getattr(cfg, k) * factor)
                      for k in ("max_epochs", "patience", "start_limit")}  # fmt: skip
            params = cfg.params if way == TODAY else cfg.params | {"pairs": way}
            out.append(replace(cfg, tag=way, params=params, **limits))
    return out


def train(job):
    cfg, out = job
    torch.set_num_threads(1)
    execute(cfg, out / "runs", out / "data", CPU, log=lambda s: print(s, flush=True))


def whole_orders(split, full) -> tuple[EvalSplit, np.ndarray]:
    """The validation questions with each row of the order as the target in turn, and the user
    of each question."""
    owner = np.repeat(np.arange(full.n_users), full.lengths())
    users, targets = [], []
    for n, pos in enumerate(split.target_pos):
        row = pos
        while row < len(owner) and owner[row] == owner[pos] and full.ts[row] == full.ts[pos]:
            if full.items[row] <= split.n_items:
                users.append(n)
                targets.append(row)
            row += 1
    users, targets, seqs = np.array(users), np.array(targets), split.inputs
    lengths = seqs.lengths()[users]
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    at = np.repeat(seqs.indptr[users] - indptr[:-1], lengths) + np.arange(indptr[-1])
    inputs = Sequences(indptr, seqs.items[at], seqs.ts[at], seqs.pos[at])
    return replace(split, inputs=inputs, targets=full.items[targets], target_ts=full.ts[targets],
                   target_pos=targets), users  # fmt: skip


def report(cfgs, out, splits) -> None:
    asked, users = whole_orders(splits.validation, splits.full)
    first = np.concatenate([[True], users[1:] != users[:-1]])
    found, lines = {}, []
    for cfg in cfgs:
        run_dir = run_dir_of(cfg, out / "runs")
        summary = json.loads((run_dir / "summary.json").read_text())
        kept = run_dir / "validation_orders.npy"
        if not kept.exists():
            model = ARMS[cfg.arm](cfg, splits.train, CPU)
            model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False))
            score = ndcg(evaluate(model.score, asked, cfg.max_len, CPU).ranks)
            assert np.isclose(score[first].mean(), summary["validation"]["ndcg@10"])
            np.save(kept, np.bincount(users, score) / np.bincount(users))
        found.setdefault(cfg.tag, {})[cfg.seed] = np.load(kept)
        lines.append(f"{cfg.tag} seed {cfg.seed}: {found[cfg.tag][cfg.seed].mean():.4f}, the "
                     f"command's {summary['validation']['ndcg@10']:.4f}, best epoch "
                     f"{summary['best_epoch'] + 1} of {summary['epochs']}, "
                     f"{summary['stop_reason']}, {summary['wall_s'] / 60:.0f} min")  # fmt: skip
    print("\n".join(lines))
    today = found.pop(TODAY)
    n = len(splits.validation)
    draws = np.random.default_rng(0).integers(0, n, (RESAMPLES, n))
    tail = 5 / max(len(found), 1) / 2
    base = np.mean(list(today.values()))
    print(f"{n:,} users; {TODAY}: {base:.5f}, by seed "
          f"{', '.join(f'{x.mean():.4f}' for x in today.values())}")  # fmt: skip
    for way, by_seed in found.items():
        difference = np.mean([by_seed[s] - today[s] for s in by_seed], axis=0)
        means = np.array([difference[d].mean() for d in draws])
        low, high = np.percentile(means, [tail, 100 - tail])
        seeds = ", ".join(f"{by_seed[s].mean() / today[s].mean() - 1:+.1%}" for s in by_seed)
        print(f"{way}: {base + difference.mean():.5f}, {difference.mean():+.5f}, "
              f"{100 - 2 * tail:.1f}% interval over users {low:+.5f} to {high:+.5f}, "
              f"as shares of {TODAY} {difference.mean() / base:+.1%} ({low / base:+.1%} to "
              f"{high / base:+.1%}); by seed {seeds}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    prepare(args.file, {}, out, None, 5, print)
    splits, _ = load_splits(out / "data", OWN, "orders5")
    cfgs = runs(splits, args.ways, args.seeds)
    for cfg in cfgs[: len(args.ways) + 1]:
        print(cfg.tag, "limits:", cfg.max_epochs, cfg.patience, cfg.start_limit, flush=True)
    if not args.report:
        os.environ["OMP_NUM_THREADS"] = "1"
        with multiprocessing.get_context("spawn").Pool(4) as pool:
            for _ in pool.imap_unordered(train, [(cfg, out) for cfg in cfgs]):
                pass
    report(cfgs, out, splits)


if __name__ == "__main__":
    main()
