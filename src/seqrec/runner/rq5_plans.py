"""The plans of RQ5 (docs/RQ5-NEW-ARMS.md, section 4), written by rule.

- `rq5-pilot` (section 4.1): on each of RQ5's datasets, A6, A7 and A2 at the two timing sizes
  that `configs/plans/m2-pilot.toml` gives A2, eSASRec with feed-forward multiplier 4 at both;
  seed 0, phase `tune`, 3 epochs, each with full validation. The 18 runs go in one random
  permutation (`order = "shuffled"`, `order_seed = 0`, drawn by `load_plan`), which balances
  no arm's place on a dataset: a drift of the Pod over the batch can enter the ratios of epoch
  times that section 7 reads.
- `rq5-tune-<dataset>` (section 4.3): one study of 20 trials per new arm, as A2 had it.
- `rq5-final-<dataset>` (section 4.4): each new arm's best trial trained again with seeds 1 to
  n, n being A2's final seed count on the dataset; seeds as rounds and the two arms in an order
  drawn within each seed from a generator seeded by the batch's name; an arm whose study has a
  truncated share above 0.2 has its four limits doubled.

The anchors of section 4.2 are written with each source's sampled softmax, which they need.
"""

from __future__ import annotations

import random

from seqrec.data.registry import RQ5_ARMS, RQ5_SEEDS
from seqrec.runner.final_plan import _entry, _study, _value

COMPARATOR = "sasrec-ce"  # A2
TRIALS = 20
WARMUP_S = 180
PILOT_EPOCHS = 3
# A2's two timing configurations of the M2 pilot (configs/plans/m2-pilot.toml).
TIMING = {
    "time-small": {
        "lr": 0.001, "dim": 64, "blocks": 2, "heads": 1, "dropout": 0.1,
        "weight_decay": 0.0, "shared_output": True,
    },
    "time-large": {
        "lr": 0.001, "dim": 256, "blocks": 3, "heads": 2, "dropout": 0.1,
        "weight_decay": 0.0, "shared_output": False,
    },
}  # fmt: skip
ARM_PARAMS = {"esasrec": {"ffn_mult": 4}}  # the largest of its authors' grid, at both sizes


def _inline(params: dict) -> str:
    return "{ " + ", ".join(f"{k} = {_value(v)}" for k, v in params.items()) + " }"


def pilot_plan() -> str:
    """The text of `rq5-pilot`: 18 timing runs, which read no test data."""
    head = (
        "# RQ5 pilot (docs/RQ5-NEW-ARMS.md, section 4.1), written by `seqrec rq5-plan pilot`.\n"
        "# Epoch times of A6, A7 and A2 at the two timing sizes of the M2 pilot, on one Pod, for\n"
        "# the re-projections of section 7. Not tuning trials; no test data are read.\n"
        'batch = "rq5-pilot"\n'
        f"warmup_s = {WARMUP_S}\n"
        'order = "shuffled"\n'
        "order_seed = 0\n\n"
        '[defaults]\nsplit = "loo"\nphase = "tune"\nseeds = [0]\n'
        f"max_epochs = {PILOT_EPOCHS}\npatience = {PILOT_EPOCHS}\n"
    )
    entries = []
    for dataset in RQ5_SEEDS:
        for tag, params in TIMING.items():
            for arm in (*RQ5_ARMS, COMPARATOR):
                entries.append(
                    f'[[runs]]\ndataset = "{dataset}"\narm = "{arm}"\ntag = "{tag}"\n'
                    f"params = {_inline(params | ARM_PARAMS.get(arm, {}))}\n"
                )
    return head + "\n" + "\n".join(entries)


def tune_plan(dataset: str) -> str:
    """The text of `rq5-tune-<dataset>`: one study of 20 trials per new arm."""
    if dataset not in RQ5_SEEDS:
        raise ValueError(f"{dataset} is not a dataset of RQ5")
    head = (
        f"# RQ5 tuning on {dataset} (docs/RQ5-NEW-ARMS.md, section 4.3), written by\n"
        "# `seqrec rq5-plan tune`: one study per new arm, 20 trials, training seed 0, the limits\n"
        "# of METHODS 5.2 and the start limit of D035, as A2 had them.\n"
        f'batch = "rq5-tune-{dataset}"\nwarmup_s = {WARMUP_S}\n\n'
        f'[defaults]\ndataset = "{dataset}"\ntrials = {TRIALS}\n'
    )
    return head + "".join(f'\n[[studies]]\narm = "{arm}"\n' for arm in RQ5_ARMS)


def final_plan(best_rows: list[dict], dataset: str) -> str:
    """The text of `rq5-final-<dataset>` from the rows of tuning_best.csv of its tuning batch."""
    if dataset not in RQ5_SEEDS:
        raise ValueError(f"{dataset} is not a dataset of RQ5")
    tuning, batch = f"rq5-tune-{dataset}", f"rq5-final-{dataset}"
    studies = {arm: _study(best_rows, dataset, tuning, arm) for arm in RQ5_ARMS}
    order = random.Random(batch)
    runs = [
        (arm, seed)
        for seed in range(1, RQ5_SEEDS[dataset] + 1)
        for arm in order.sample(RQ5_ARMS, len(RQ5_ARMS))
    ]
    head = (
        f"# RQ5 final runs on {dataset} (docs/RQ5-NEW-ARMS.md, section 4.4), written by\n"
        f"# `seqrec rq5-plan final` from the studies of {tuning}: each new arm's best trial with\n"
        f"# seeds 1 to {RQ5_SEEDS[dataset]}, seeds as rounds and the arms in a random order "
        "within each.\n"
        f'batch = "{batch}"\nwarmup_s = {WARMUP_S}\norder = "listed"\n\n'
        f'[defaults]\ndataset = "{dataset}"\nsplit = "loo"\nphase = "final"\n\n'
    )
    return head + "\n".join(_entry(arm, "loo", "none", s, *studies[arm]) for arm, s in runs)
