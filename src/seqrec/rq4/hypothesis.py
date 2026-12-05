"""The exploratory hypothesis of RQ4 at one dataset and index (METHODS 10, D084)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

from seqrec.analysis.inference import welch_interval

MARGIN = 0.02


def pairs(recall: Mapping[str, Sequence[float]], margin: float = MARGIN) -> list[dict]:
    """Welch 95% interval of the difference in mean recall@10 for every pair of arms, runs as
    units. A pair is beyond the margin when its interval lies wholly above `margin` or wholly
    below -`margin`; a pair whose two arms both have no variance has no interval."""
    out = []
    for a, b in itertools.combinations(sorted(recall), 2):
        try:
            low, high = welch_interval(recall[a], recall[b])
        except ValueError as e:
            if "no variance" not in str(e):
                raise
            low = high = None
        beyond = low is not None and (low > margin or high < -margin)
        out.append({"arm_a": a, "arm_b": b, "low": low, "high": high, "beyond": beyond})
    return out


def supported(recall: Mapping[str, Sequence[float]], margin: float = MARGIN) -> bool:
    """True when at least one pair's interval lies beyond the margin."""
    return any(p["beyond"] for p in pairs(recall, margin))
