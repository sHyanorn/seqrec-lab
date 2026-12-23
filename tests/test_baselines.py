import math
from collections import Counter

import numpy as np
import pytest
import torch
from conftest import random_frame
from test_batches import train_split

from seqrec.data.invariants import InvariantError
from seqrec.data.preprocess import build_log
from seqrec.data.store import load_splits, log_path
from seqrec.models import baselines
from seqrec.runner import run as run_mod
from seqrec.runner.config import RunConfig

CPU = torch.device("cpu")


def cfg(arm):
    return RunConfig("b", "ml-1m", "loo", arm, 1, "final", max_len=4)


def test_mostpop_scores_are_training_counts():
    train = train_split([[1, 2, 3], [2, 3], [3, 4]], 5)
    scores = baselines.MostPop(cfg("mostpop"), train, CPU).score(torch.tensor([[0, 0, 1, 2]]))
    assert scores.tolist() == [[0, 1, 2, 3, 1, 0]]


def test_transition_counts_pairs_and_breaks_ties_by_popularity():
    train = train_split([[1, 2, 3], [1, 2], [4, 3], [5, 1, 4], [6, 5]], 6)
    model = baselines.Transition(cfg("transition"), train, CPU)
    inputs = torch.tensor([[0, 0, 3, 1], [0, 0, 0, 6], [0, 0, 0, 2]])
    s = model.score(inputs)
    assert s.dtype == torch.float32
    # after 1: item 2 (count 2), item 4 (count 1), then zero-count items by popularity
    # (1: 3, 3: 2, 5: 2, 6: 1); equal count and popularity stay tied
    assert s[0].argsort(descending=True).tolist()[:2] == [2, 4]
    assert s[0, 1] > s[0, 3] == s[0, 5] > s[0, 6]
    assert s[1].argmax().item() == 5 and s[2].argmax().item() == 3


def test_item_item_is_the_bm25_model_of_implicit():
    """Against its formula written out, and against similarities that implicit 0.7.3 gave for
    these rows. Items 1 and 2 have the same users, so they tie in every score."""
    rng = np.random.default_rng(1)
    rows = [rng.choice(np.arange(3, 41), rng.integers(2, 12), replace=False).tolist()
            for _ in range(60)]  # fmt: skip
    for r in rows[::7]:
        r += [1, 2]
    model = baselines.ItemItem(cfg("bm25"), train_split(rows, 40), CPU)
    n = 40
    count = Counter(i for r in rows for i in r)
    mean = sum(count.values()) / n

    def weight(item, row):
        norm = 1 - 0.75 + 0.75 * count[item] / mean
        return 2.2 / (1.2 * norm + 1) * (math.log(n) - math.log(1 + len(row))) * (item in row)

    table = np.array([[weight(i, set(r)) for r in rows] for i in range(1, n + 1)])
    near = table @ table.T
    for i in range(n):
        nearest = sorted(range(n), key=lambda j: (-round(near[i, j], 9), j))[:20]
        near[i, [j for j in range(n) if j not in nearest]] = 0
    assert np.allclose(model.near.toarray()[1:, 1:], near, atol=1e-12)
    implicit = {
        (1, 1): 22.174017,
        (1, 2): 22.174017,
        (3, 3): 24.418747,
        (5, 9): 5.865619,
        (7, 12): 0,
    }
    assert all(np.isclose(model.near[i, j], v, atol=1e-6) for (i, j), v in implicit.items())
    history = [5, 1, 9]
    wanted = near[[i - 1 for i in history]].sum(0)
    ranks = model.score(torch.tensor([[0, 0, *history]]))[0, 1:]
    assert ranks.dtype == torch.float32 and ranks[0] == ranks[1]
    order = np.sign(np.round(wanted[:, None] - wanted, 9))
    assert np.array_equal(np.sign(ranks[:, None].numpy() - ranks.numpy()), order)


def test_als_fits_who_bought_what_as_recserve_does():
    """Against the same rounds solved a row at a time, as ridge regressions with the settings of
    recserve's build. A user's scores are their fit times the items. Item 41 is in no row."""
    rng = np.random.default_rng(1)
    rows = [rng.choice(np.arange(1, 41), rng.integers(2, 12), replace=False).tolist()
            for _ in range(60)]  # fmt: skip
    model = baselines.ALS(cfg("als"), train_split(rows, 41), CPU)
    bought = np.array([[i in r for i in range(42)] for r in rows], dtype=float)

    def fit(vectors, wanted):
        """Ridge regression: the vector that gives 1 for the rows wanted and 0 for the others."""
        padded = np.vstack([vectors, math.sqrt(0.05) * np.eye(64)])
        return np.linalg.lstsq(padded, np.append(wanted, np.zeros(64)), rcond=None)[0]

    y = np.random.default_rng(1).random((42, 64))
    for _ in range(15):
        users = np.array([fit(y, b) for b in bought])
        y = np.array([fit(users, b) for b in bought.T])
    assert np.allclose(model.items, y, atol=1e-6) and not y[0].any() and not y[41].any()
    history = [5, 1, 9]
    scores = model.score(torch.tensor([[0, 0, *history]]))
    wanted = fit(y, np.isin(np.arange(42), history)) @ y.T
    assert scores.dtype == torch.float32 and np.allclose(scores[0], wanted, atol=1e-6)


def test_dense_rank_keeps_ties_and_order():
    key = torch.tensor([[5, 1, 5, 9, 1], [10**12, 3, 10**12 + 1, 0, 3]])
    ranks = baselines.dense_rank_rows(key)
    assert ranks.tolist() == [[2.0, 1.0, 2.0, 3.0, 1.0], [3.0, 2.0, 4.0, 1.0, 2.0]]


def test_statistics_must_come_from_the_runs_training_split():
    train = train_split([[1, 2, 3], [2, 3]], 4)
    other = train_split([[1, 2, 3], [2, 4]], 4)
    for arm in (baselines.MostPop, baselines.Transition, baselines.ItemItem, baselines.ALS):
        model = arm(cfg("x"), train, CPU)
        model.train_epoch(train, 0)
        with pytest.raises(InvariantError, match="not computed from this training split"):
            model.train_epoch(other, 0)


def test_baselines_stop_after_one_epoch_in_the_runner(tmp_path):
    data = tmp_path / "data"
    build_log(random_frame()).save(log_path(data, "ml-1m"))
    load_splits.cache_clear()
    for arm in ("mostpop", "transition"):
        c = RunConfig("b", "ml-1m", "loo", arm, 1, "final")
        summary = run_mod.execute(c, tmp_path / "runs", data, CPU, log=lambda _: None)
        assert summary["stop_reason"] == "converged" and summary["epochs"] == 1
        assert not summary["truncated"] and np.isfinite(summary["validation"]["ndcg@10"])
    load_splits.cache_clear()
