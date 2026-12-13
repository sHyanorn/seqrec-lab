"""The plans of RQ5 and their writer (docs/RQ5-NEW-ARMS.md, sections 4.1, 4.3 and 4.4)."""

import csv
import json
import random
from pathlib import Path

import pytest
import torch
from conftest import random_frame

from seqrec import models  # noqa: F401  registers the arms
from seqrec.data.preprocess import build_log
from seqrec.data.registry import RQ5_ARMS, RQ5_SEEDS
from seqrec.data.store import build_splits
from seqrec.runner import rq5_plans
from seqrec.runner.batch import require_rq5_seeds
from seqrec.runner.config import RunConfig, load_plan
from seqrec.runner.run import ARMS
from seqrec.runner.tune import load_tuning_plan

REPO = Path(__file__).resolve().parents[1]
PLANS = REPO / "configs" / "plans"
CPU = torch.device("cpu")


def committed_text(name: str) -> str:
    return (PLANS / f"{name}.toml").read_text(encoding="utf-8")


def test_every_committed_plan_of_rq5_is_the_writers():
    """No plan of RQ5 is edited by hand: each is what `seqrec rq5-plan` writes, a final plan
    from the tuning_best.csv of the volume in use."""
    found = sorted(p.stem for p in PLANS.glob("rq5-*.toml"))
    assert {"rq5-pilot", "rq5-tune-ml-1m", "rq5-tune-video-games"} <= set(found)
    for name in found:
        kind, _, dataset = name.removeprefix("rq5-").partition("-")
        if kind == "pilot":
            expected = rq5_plans.pilot_plan()
        elif kind == "tune":
            expected = rq5_plans.tune_plan(dataset)
        elif kind == "final":
            with (REPO / "results" / "runs" / "tuning_best.csv").open(newline="") as f:
                expected = rq5_plans.final_plan(list(csv.DictReader(f)), dataset)
        else:
            continue  # the anchors come with each source's sampled softmax (section 4.2)
        assert committed_text(name) == expected, name


def m2_timing_params() -> dict:
    plan = load_plan(PLANS / "m2-pilot.toml")
    found = {(r.dataset, r.tag): r.params for r in plan.runs if r.arm == "sasrec-ce"}
    return {key: params for key, params in found.items() if key[1].startswith("time-")}


def test_the_pilot_times_the_three_arms_at_a2s_two_sizes_on_every_dataset():
    plan = load_plan(PLANS / "rq5-pilot.toml")
    assert (plan.batch, plan.warmup_s, len(plan.runs)) == ("rq5-pilot", 180, 18)
    arms = (*RQ5_ARMS, "sasrec-ce")
    tags = ("time-small", "time-large")
    assert sorted((r.dataset, r.arm, r.tag) for r in plan.runs) == sorted(
        (d, a, t) for d in RQ5_SEEDS for a in arms for t in tags
    )
    m2 = m2_timing_params()
    for r in plan.runs:
        assert (r.split, r.shuffle, r.seed, r.phase) == ("loo", "none", 0, "tune"), r.run_id
        assert (r.max_epochs, r.patience) == (3, 3), r.run_id
        extra = {"ffn_mult": 4} if r.arm == "esasrec" else {}
        assert r.params == m2[(r.dataset, r.tag)] | extra, r.run_id
    assert [r.arm for r in plan.runs[:3]] != ["hstu", "esasrec", "sasrec-ce"]  # shuffled


@pytest.fixture(scope="module")
def train():
    splits, _ = build_splits(build_log(random_frame()), "loo")
    return splits.train


def test_every_configuration_of_the_pilot_builds_its_model(train):
    """An unknown or misspelt hyperparameter would fail on the Pod; here it fails first."""
    for r in load_plan(PLANS / "rq5-pilot.toml").runs:
        small = RunConfig("b", r.dataset, "loo", r.arm, 0, "tune", params=r.params, max_len=8)
        ARMS[r.arm](small, train, CPU)


@pytest.mark.parametrize("dataset", ["ml-1m", "video-games"])
def test_each_tuning_plan_holds_one_study_of_20_trials_per_new_arm(dataset):
    batch, warmup, studies = load_tuning_plan(PLANS / f"rq5-tune-{dataset}.toml")
    assert (batch, warmup) == (f"rq5-tune-{dataset}", 180)
    assert [(s.arm, s.dataset, s.trials) for s in studies] == [
        (arm, dataset, 20) for arm in RQ5_ARMS
    ]
    for s in studies:  # the limits of METHODS 5.2 and the start limit of D035, as A2's
        cfg = s.config(0, {})
        assert (cfg.max_epochs, cfg.patience, cfg.start_limit, cfg.guard_hours) == (
            300, 30, 300, 8.0
        )  # fmt: skip


def best_rows(dataset: str, shares: dict, batch: str | None = None) -> list[dict]:
    params = {
        "hstu": {"lr": 0.002, "dim": 128, "blocks": 2, "heads": 2, "dropout": 0.3},
        "esasrec": {"lr": 0.0005, "dim": 64, "blocks": 3, "heads": 1, "ffn_mult": 2},
    }
    return [
        {
            "batch": batch or f"rq5-tune-{dataset}", "dataset": dataset, "arm": arm,
            "best_params": json.dumps(params[arm]), "truncated_share": share,
        }
        for arm, share in shares.items()
    ]  # fmt: skip


def write_plan(tmp_path, dataset, rows) -> Path:
    path = tmp_path / f"rq5-final-{dataset}.toml"
    path.write_text(rq5_plans.final_plan(rows, dataset), encoding="utf-8")
    return path


@pytest.mark.parametrize("dataset", ["ml-1m", "video-games", "steam"])
def test_the_final_plan_trains_each_best_trial_with_the_comparators_seeds(tmp_path, dataset):
    rows = best_rows(dataset, {"hstu": "0.2", "esasrec": "0.25"})
    plan = load_plan(write_plan(tmp_path, dataset, rows))
    n = RQ5_SEEDS[dataset]
    assert (plan.batch, plan.warmup_s, len(plan.runs)) == (f"rq5-final-{dataset}", 180, 2 * n)
    require_rq5_seeds(plan)  # one leave-one-out run per arm and seed 1 to n
    rounds = [sorted((r.arm, r.seed) for r in plan.runs[2 * i : 2 * i + 2]) for i in range(n)]
    assert rounds == [[("esasrec", s), ("hstu", s)] for s in range(1, n + 1)]
    order = random.Random(f"rq5-final-{dataset}")
    assert [r.arm for r in plan.runs] == [a for _ in range(n) for a in order.sample(RQ5_ARMS, 2)]
    for r in plan.runs:
        assert r.params == json.loads(next(x for x in rows if x["arm"] == r.arm)["best_params"])
        assert (r.phase, r.split, r.shuffle, r.tag) == ("final", "loo", "none", "")
        # A share of 0.2 is not above 0.2 (METHODS 5.2); 0.25 is, and doubles all four limits.
        doubled = r.arm == "esasrec"
        limits = (600, 60, 600, 16.0) if doubled else (300, 30, 300, 8.0)
        assert (r.max_epochs, r.patience, r.start_limit, r.guard_hours) == limits, r.run_id


def test_the_arm_order_is_drawn_within_each_seed():
    plan = rq5_plans.final_plan(best_rows("ml-1m", {"hstu": "0", "esasrec": "0"}), "ml-1m")
    arms = [line for line in plan.splitlines() if line.startswith("arm = ")]
    firsts = set(arms[0::2])
    assert firsts == {'arm = "hstu"', 'arm = "esasrec"'}  # neither arm always goes first


@pytest.mark.parametrize(
    "rows, match",
    [
        (best_rows("ml-1m", {"hstu": "0.1"}), "esasrec on ml-1m: 0 studies"),
        (best_rows("ml-1m", {"hstu": "0.1", "esasrec": "0.1"}, "m3-tune-ml-1m"), "0 studies"),
        (
            [r | {"best_params": ""} for r in best_rows("ml-1m", {"hstu": "0", "esasrec": "0"})],
            "no best trial",
        ),
    ],
    ids=["an arm without a study", "studies of another batch", "a study without a best trial"],
)
def test_a_final_plan_needs_a_best_trial_of_each_arm_from_its_own_tuning_batch(rows, match):
    with pytest.raises(ValueError, match=match):
        rq5_plans.final_plan(rows, "ml-1m")


def test_only_datasets_of_rq5_get_a_plan():
    with pytest.raises(ValueError, match="not a dataset of RQ5"):
        rq5_plans.tune_plan("toys-and-games")
    with pytest.raises(ValueError, match="not a dataset of RQ5"):
        rq5_plans.final_plan([], "ml-20m")
