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


def reading(intervals: list[dict], margin: float = MARGIN) -> str:
    """Holds when an interval lies wholly beyond +-margin; does not hold when every pair has
    an interval within [-margin, margin]; not decided otherwise. Values are not rounded."""
    have = [p for p in intervals if p["low"] is not None]
    if any(p["low"] > margin or p["high"] < -margin for p in have):
        return HOLDS
    if len(have) == len(intervals) and all(
        p["low"] >= -margin and p["high"] <= margin for p in have
    ):
        return DOES_NOT_HOLD
    return NOT_DECIDED
