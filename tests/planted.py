"""Synthetic data with a planted next-item rule (METHODS 11.2, D027; D088 for the rule that
depends on time)."""

import numpy as np
from conftest import frame


def planted_frame(n_items=200, users=1500, length=(30, 50), p=0.2, seed=0):
    """Next item = succ(current), with succ one cycle over all items. Training transitions
    follow the rule with probability p, otherwise a random unseen item; the last two
    transitions (validation and test targets) always follow it. Users whose rule-given
    target was already seen are dropped. Items within a user are distinct."""
    rng = np.random.default_rng(seed)
    cycle = rng.permutation(n_items)
    succ = np.empty(n_items, dtype=np.int64)
    succ[cycle] = np.roll(cycle, -1)
    rows = []
    for u in range(users):
        n = int(rng.integers(length[0], length[1] + 1))
        seq = [int(rng.integers(n_items))]
        seen = set(seq)
        while len(seq) < n:
            forced = len(seq) >= n - 2
            nxt = int(succ[seq[-1]]) if forced or rng.random() < p else -1
            if nxt in seen and forced:
                break
            while nxt < 0 or nxt in seen:
                nxt = int(rng.integers(n_items))
            seq.append(nxt)
            seen.add(nxt)
        if len(seq) == n:
            rows += [(f"u{u:04d}", f"i{item:03d}", t) for t, item in enumerate(seq)]
    return frame(rows)


GAPS = (1, 10, 100, 1000)  # seconds, in HSTU's time buckets 0, 7, 15 and 22


def timed_frame(n_items=200, users=1000, length=(30, 50), seed=0, gaps=GAPS, decided_by="current"):
    """Next item = succ_c(current): the items lie on one cycle and succ_c moves c + 1 places
    along it, with c the class of the time gap into the current item, drawn uniformly for
    every item. The items alone leave four candidates for each next item and nothing to
    choose between them; the gap decides. A user moves less than once round the cycle, so
    items within a user are distinct. With equal `gaps` the items are the same and the times
    say nothing. With `decided_by="next"` c is the class of the gap into the next item
    instead: the time of the item to predict decides, which no input holds."""
    assert len(gaps) * (length[1] - 1) < n_items
    rng = np.random.default_rng(seed)
    cycle = rng.permutation(n_items)
    rows = []
    for u in range(users):
        n = int(rng.integers(length[0], length[1] + 1))
        classes = rng.integers(len(gaps), size=n)  # of the gap into each item
        deciding = {"current": classes[:-1], "next": classes[1:]}[decided_by]
        steps = np.concatenate([[0], np.cumsum(deciding + 1)])
        places = (int(rng.integers(n_items)) + steps) % n_items
        times = np.cumsum(np.asarray(gaps)[classes])
        rows += [
            (f"u{u:04d}", f"i{cycle[p]:03d}", int(t)) for p, t in zip(places, times, strict=True)
        ]
    return frame(rows)
