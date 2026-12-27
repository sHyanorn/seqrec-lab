"""The cut by date of `scripts/date_cut.py` (D128)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import random_frame

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import date_cut

from seqrec.data.preprocess import build_log


def test_nothing_from_after_the_date_is_learned_from():
    """Counted by hand from the rows of a shop whose customers come and go: who is asked, with
    what history and for which item. A row of the first cut's own time is learned from."""
    df = random_frame(users=80, items=30, per_user=(5, 20))
    df["ts"] //= 40  # several rows of a customer make one order
    log = build_log(df)
    splits = date_cut.cut_by_date(log, 5, 5)
    date_cut.check(splits, log, 5)
    first, last = splits.meta["first"], splits.meta["last"]
    assert (log.ts <= last).mean() >= 0.9 > (log.ts < last).mean()
    rows = {}  # of each customer the rows in the order of the log
    for u, i, t in zip(log.user, log.item, log.ts, strict=True):
        rows.setdefault(u, []).append((int(t), int(i)))
    seen = [(u, i) for u, r in rows.items() for t, i in r if t <= first]
    while True:  # the 5-core
        users, items = (np.unique([p[k] for p in seen], return_counts=True) for k in (0, 1))
        good = [set(v[n >= 5]) for v, n in (users, items)]
        left = [(u, i) for u, i in seen if u in good[0] and i in good[1]]
        if left == seen:
            break
        seen = left
    ids = {i: n for n, i in enumerate(sorted({i for _, i in seen}), 1)}
    known = {u: [(t, ids[i]) for t, i in rows[u] if i in ids] for u in sorted({u for u, _ in seen})}
    train = splits.train.seqs
    assert [train.row(n).tolist() for n in range(len(train))] == [
        [i for t, i in r if t <= first] for r in known.values()
    ]
    test = splits.test.unseal("check")
    for split, begin, end in ((splits.validation, first, last), (test, last, log.ts.max())):
        wanted = [([i for t, i in r if t <= begin], next(i for t, i in r if begin < t <= end))
                  for r in known.values() if any(begin < t <= end for t, _ in r)]  # fmt: skip
        assert len(wanted) > 5
        assert [(split.inputs.row(n).tolist(), int(split.targets[n]))
                for n in range(len(split))] == wanted  # fmt: skip


def test_a_row_from_after_the_date_is_found():
    log = build_log(random_frame(users=80, items=30, per_user=(5, 20)))
    splits = date_cut.cut_by_date(log, 5, 5)
    splits.meta["first"] -= 1
    with pytest.raises(AssertionError):
        date_cut.check(splits, log, 5)


def test_another_choice_counts_as_changed_only_where_the_later_test_items_separate_the_two():
    low, high = np.full((1, 400), 0.3), np.full((1, 400), 0.6)
    mixed = np.where(np.arange(400) % 2, 0.6, 0.02)[None]  # 0.31 on average, now higher, now lower
    ranks = {"als": low, "ease": high, "bm25": mixed}
    assert date_cut.answer("als", "als", ranks) == "the same"
    assert date_cut.answer("als", "ease", ranks).startswith("changed, ease against als on 400")
    assert date_cut.answer("ease", "als", ranks).startswith("changed, als against ease on 400")
    assert date_cut.answer("als", "bm25", ranks).startswith("cannot tell, bm25 against als on 400")
