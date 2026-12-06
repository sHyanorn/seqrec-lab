"""The exploratory hypothesis of RQ4 at one dataset and index, and its three readings
(METHODS 10, D084)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

from seqrec.analysis.inference import welch_interval

ARMS = ("sasrec-bce", "sasrec-ce", "sasrec-ss", "gsasrec")
MARGIN = 0.02
HOLDS, DOES_NOT_HOLD, NOT_DECIDED = "holds", "does not hold", "not decided"


def pairs(recall: Mapping[str, Sequence[float]], arms: Sequence[str] = ARMS) -> list[dict]:
    """Welch 95% interval of mean recall@10 of a minus that of b for each of the pairs of
    `arms`, runs as units; an arm missing from `recall` has no runs. A pair has no interval
    (low and high None) when `welch` refuses it: an arm with fewer than 2 runs, or both
    sample variances 0."""
    out = []
    for a, b in itertools.combinations(arms, 2):
        try:
            low, high = welch_interval(recall.get(a, ()), recall.get(b, ()))
        except ValueError:
            low = high = None
        out.append({"arm_a": a, "arm_b": b, "low": low, "high": high})
    return out


def position(low: float | None, high: float | None, margin: float = MARGIN) -> str:
    """Where one pair's interval lies against +-margin, unrounded: above (low > margin),
    below (high < -margin), within (both ends in [-margin, margin]), crosses, or no interval."""
    if low is None:
        return "no interval"
    if low > margin:
        return "above"
    if high < -margin:
        return "below"
    if low >= -margin and high <= margin:
        return "within"
    return "crosses"


def reading(intervals: list[dict], margin: float = MARGIN) -> str:
    """Holds when an interval lies wholly beyond +-margin; does not hold when every pair has
    an interval within [-margin, margin]; not decided otherwise."""
    where = {position(p["low"], p["high"], margin) for p in intervals}
    if where & {"above", "below"}:
        return HOLDS
    if where == {"within"}:
        return DOES_NOT_HOLD
    return NOT_DECIDED
