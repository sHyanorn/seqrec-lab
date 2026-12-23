"""Training pairs whose target lies in a later order than their history (D110)."""

from collections import defaultdict

import pytest
import torch
from conftest import random_frame

from seqrec.data.invariants import InvariantError
from seqrec.data.preprocess import build_log
from seqrec.data.registry import OWN
from seqrec.data.splits import last_orders_out
from seqrec.models import batches
from seqrec.models.sasrec import OBJECTIVES
from seqrec.runner.config import RunConfig
from seqrec.runner.run import ARMS

CPU = torch.device("cpu")
LENGTH = 6  # shorter than many histories, and than some orders


def _train(orders=True):
    """The training rows of a shop whose orders hold one to eight rows, or one row each."""
    frame = random_frame(seed=3)
    frame = frame.assign(ts=frame["ts"] // 300 if orders else frame["row"])
    return last_orders_out(build_log(frame), 5, 5).train


def _model(train, way, arm="sasrec-ce", **more):
    params = {"dim": 16, "blocks": 1, "dropout": 0.2} | ({"pairs": way} if way else {}) | more
    cfg = RunConfig("b", OWN, "orders5", arm, 1, "final", params=params, max_len=LENGTH)
    return ARMS[arm](cfg, train, CPU)


def _found(model):
    """Each user's (history, target) pairs in one batch of all training rows."""
    batch = model.make_batch(model.data.rows, model.gen)
    model.check_batch(batch)
    found = defaultdict(list)
    for user, inputs, labels, at in zip(batch.rows.tolist(), batch.inputs, batch.labels, batch.at,
                                        strict=True):  # fmt: skip
        for label, place in zip(labels.tolist(), at.tolist(), strict=True):
            if label:
                found[user].append((tuple(i for i in inputs[: place + 1].tolist() if i), label))
    return found


def _wanted(train, way):
    """The same pairs from lists of (item, time), a user at a time. For "every" a pair's second
    part is the set of items that may be drawn."""
    wanted = {}
    for user in range(len(train.seqs)):
        span = slice(*train.seqs.indptr[user : user + 2])
        rows = list(zip(train.seqs.items[span].tolist(), train.seqs.ts[span].tolist(), strict=True))
        times = sorted({t for _, t in rows})
        before = [r for r in rows if r[1] < times[-1]] if way != "both" else rows[:-1]
        shown = before[-LENGTH:]
        pairs = []
        if way == "every":
            for n, (_, t) in enumerate(shown):
                later = times[times.index(t) + 1]
                pairs.append(
                    (tuple(i for i, _ in shown[: n + 1]), {i for i, s in rows if s == later})
                )
        else:
            for item, t in rows[-LENGTH:]:
                if history := tuple(i for i, s in shown if s < t):
                    pairs.append((history, item))
        if way == "both":
            for n in range(max(1, len(rows) - LENGTH), len(rows)):
                if rows[n - 1][1] == rows[n][1]:
                    start = max(0, len(rows) - 1 - LENGTH)
                    pairs.append((tuple(i for i, _ in rows[start:n]), rows[n][0]))
        if pairs:
            wanted[user] = pairs
    return wanted


@pytest.mark.parametrize("way", batches.WAYS)
def test_each_target_lies_in_a_later_order_than_all_its_history(way):
    train = _train()
    model = _model(train, way)
    wanted = _wanted(train, way)
    assert len(wanted) > 20
    if way != "every":
        found = _found(model)
        assert {u: sorted(p) for u, p in found.items()} == {u: sorted(p) for u, p in wanted.items()}
        return
    drawn = defaultdict(lambda: defaultdict(set))
    for _ in range(60):  # of at most eight items
        for user, pairs in _found(model).items():
            assert [h for h, _ in pairs] == [h for h, _ in wanted[user]]
            for history, item in pairs:
                drawn[user][history].add(item)
    assert {u: dict(p) for u, p in drawn.items()} == {u: dict(p) for u, p in wanted.items()}


@pytest.mark.parametrize("way", batches.WAYS)
def test_a_row_of_the_targets_own_order_in_the_history_is_refused(way, monkeypatch):
    """The fault: each row counts as an order of its own, so that the history of a target ends
    at the row before it, as in training on the next row."""
    train, made = _train(), batches.Orders.__init__

    def leaking(self, *args):
        made(self, *args)
        self.start, self.end = torch.arange(len(self.ts)), torch.arange(1, len(self.ts) + 1)

    monkeypatch.setattr(batches.Orders, "__init__", leaking)
    with pytest.raises(InvariantError, match="end before the order of its target"):
        _model(train, way).train_epoch(train, 0)


@pytest.mark.parametrize("arm", OBJECTIVES)
def test_where_each_row_has_its_own_time_nothing_changes(arm):
    train, more = (
        _train(orders=False),
        {} if arm in ("sasrec-ce", "sasrec-bce") else {"negatives": 8},
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    states = []
    for way in (None, *batches.WAYS):
        torch.manual_seed(0)
        model = _model(train, way, arm, **more)
        for epoch in range(2):
            model.train_epoch(train, epoch)
        states.append(model.state_dict()["net"])
    torch.set_num_threads(threads)
    for other in states[1:]:
        assert all(torch.equal(w, other[name]) for name, w in states[0].items())
