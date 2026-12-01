"""Decision rules of RQ3 (METHODS 9.3, 9.4) on planted step times, written before any M4 data.

The bootstrap distribution of the median of 5 repeats has five atoms: the median of a resample
is at most the k-th smallest value when at least 3 of its 5 draws are, with probability
P(Bin(5, k/5) >= 3). Statistics of independent medians therefore have an exact distribution,
and the intervals of 10,000 resamples must equal its percentiles where no atom boundary lies
near 2.5% or 97.5%.
"""

import itertools
import math

import numpy as np
import pytest

from seqrec.analysis import rq3

MARGIN = 0.006  # about 4 standard errors of a 2.5% point from 10,000 resamples


def median_atoms(values):
    v = sorted(values)
    assert len(set(v)) == 5

    def at_most(k):
        p = k / 5
        return sum(math.comb(5, j) * p**j * (1 - p) ** (5 - j) for j in range(3, 6))

    return [(v[k - 1], at_most(k) - at_most(k - 1)) for k in range(1, 6)]


def exact_percentile(times, statistic, q):
    """The q-th percentile of statistic(*medians) under independent resampling, checked to be
    far enough from an atom boundary for 10,000 resamples to find it."""
    atoms = [median_atoms(times[name]) for name in times]
    dist: dict[float, float] = {}
    for combo in itertools.product(*atoms):
        value = round(float(statistic(*[v for v, _ in combo])), 12)
        dist[value] = dist.get(value, 0.0) + math.prod(p for _, p in combo)
    cum = 0.0
    for value in sorted(dist):
        before, cum = cum, cum + dist[value]
        if cum >= q / 100:
            assert q / 100 - before > MARGIN and cum - q / 100 > MARGIN, "planted data too close"
            return value
    raise AssertionError("unreachable")


FP32 = [30.1, 30.9, 31.5, 32.2, 33.0]
BF16 = [20.0, 20.4, 21.1, 21.5, 22.6]
FULL = [10.0, 10.3, 10.6, 11.0, 11.4]
PROXY = [4.0, 4.2, 4.5, 4.9, 5.2]
OVERLAPPING = {  # three backends within 5% of each other
    "efficient": [1.003, 1.010, 1.026, 1.033, 1.045],
    "flash": [1.005, 1.015, 1.025, 1.035, 1.045],
    "cudnn": [0.993, 0.999, 1.017, 1.026, 1.046],
}
TIGHT = [1.000, 1.002, 1.004, 1.006, 1.008]


def check_h3c_interval():
    result = rq3.h3c_throughput(FP32, BF16, seed=1)
    times = {"fp32": FP32, "bf16": BF16}
    assert result["statistic"] == pytest.approx(31.5 / 21.1)
    assert result["low"] == pytest.approx(exact_percentile(times, lambda a, b: a / b, 2.5))
    assert result["high"] == pytest.approx(exact_percentile(times, lambda a, b: a / b, 97.5))


def test_the_h3c_ratio_interval_is_the_exact_bootstrap_of_independent_medians():
    check_h3c_interval()


def check_h3b_interval():
    result = rq3.h3b_size(FULL, PROXY, seed=2)
    times = {"full": FULL, "proxy": PROXY}

    def share(f, p):
        return (f - p) / f

    assert result["statistic"] == pytest.approx((10.6 - 4.5) / 10.6)
    assert result["low"] == pytest.approx(exact_percentile(times, share, 2.5))
    assert result["high"] == pytest.approx(exact_percentile(times, share, 97.5))


def test_the_h3b_share_interval_is_the_exact_bootstrap_of_independent_medians():
    check_h3b_interval()


def check_h3a_reselection():
    """Backends that overlap: with the slowest and fastest chosen again in every resample, R
    is never below 1, and its interval is that of max/min over the three medians."""
    result = rq3.h3a_configuration(OVERLAPPING, seed=3)

    def r(*m):
        return max(m) / min(m)

    assert result["low"] >= 1.0
    assert result["low"] == pytest.approx(exact_percentile(OVERLAPPING, r, 2.5))
    assert result["high"] == pytest.approx(exact_percentile(OVERLAPPING, r, 97.5))
    assert result["statistic"] == pytest.approx(1.026 / 1.017)
    assert (result["fastest"], result["slowest"]) == ("cudnn", "efficient")


def test_h3a_chooses_the_slowest_and_fastest_backend_inside_every_resample():
    check_h3a_reselection()


def check_h3a_verdicts():
    """Holds below 1.10; above it, R - 1 within the noise is "not decided at this precision"."""
    a = [1.00, 1.01, 1.02, 1.03, 1.04]
    holds = rq3.h3a_configuration({"efficient": a, "flash": [x * 1.02 for x in a]}, seed=4)
    assert holds["holds"] and holds["verdict"] == rq3.HOLDS and holds["high"] < 1.10
    fails = rq3.h3a_configuration({"efficient": a, "flash": [x * 1.3 for x in a]}, seed=4)
    assert (fails["holds"], fails["verdict"], fails["reading"]) == (
        False,
        rq3.FAILS,
        rq3.DIFFERENCE,
    )
    noisy = [1.0, 1.05, 1.2, 1.3, 1.6]  # spread 0.5
    nd = rq3.h3a_configuration({"efficient": noisy, "flash": [x * 1.15 for x in noisy]}, seed=4)
    assert nd["high"] >= 1.10 and nd["statistic"] - 1 <= nd["noise"]
    assert (nd["holds"], nd["verdict"], nd["reading"]) == (
        False,
        rq3.NOT_DECIDED,
        rq3.NO_DIFFERENCE,
    )


def test_h3a_verdicts_and_the_not_decided_reading():
    check_h3a_verdicts()


def check_limits():
    """H3b needs a lower bound above 0.5; H3c a lower bound of at least 1.3."""
    assert not rq3.h3b_size([10.0] * 5, [5.0] * 5, seed=0)["holds"]  # exactly 0.5
    assert rq3.h3b_size([10.0] * 5, [4.99] * 5, seed=0)["holds"]
    assert rq3.h3c_throughput([13.0] * 5, [10.0] * 5, seed=0)["holds"]  # exactly 1.3
    assert not rq3.h3c_throughput([12.99] * 5, [10.0] * 5, seed=0)["holds"]


def test_h3b_and_h3c_limits_at_their_boundaries():
    check_limits()


def check_noise_and_reading():
    """Noise is the largest spread among the conditions; a difference equal to it is "no
    difference measured". Y has median 1.25 and spread 0.3125 / 1.25 = 0.25 = 1.25 - 1."""
    x, y = [1.0] * 5, [1.0, 1.25, 1.25, 1.25, 1.3125]
    assert rq3.noise({"x": x, "y": y}) == 0.25
    assert rq3.difference(1.0, 1.25) == 0.25 == rq3.difference(1.25, 1.0)
    assert rq3.reading(0.25, 0.25) == rq3.NO_DIFFERENCE
    assert rq3.reading(0.2500001, 0.25) == rq3.DIFFERENCE
    assert rq3.h3c_throughput(y, x, seed=0)["reading"] == rq3.NO_DIFFERENCE


def test_noise_is_the_largest_spread_and_a_difference_within_it_is_not_reported():
    check_noise_and_reading()


def test_a_rule_needs_exactly_five_repeats_and_two_fused_backends():
    with pytest.raises(ValueError, match="5 repeats"):
        rq3.h3b_size(FULL[:4], PROXY, seed=0)
    with pytest.raises(ValueError, match="two fused backends"):
        rq3.h3a_configuration({"flash": FULL}, seed=0)


def test_intervals_are_reproducible_and_resample_conditions_independently():
    a = rq3.resampled_medians({"x": FULL, "y": FULL}, seed=7)
    b = rq3.resampled_medians({"x": FULL, "y": FULL}, seed=7)
    np.testing.assert_array_equal(a["x"], b["x"])
    assert not np.array_equal(a["x"], a["y"])  # same values, own draws


def test_a_hypothesis_fails_on_one_failure_and_is_undecided_with_an_untested_part():
    assert rq3.combine([True] * 12) == rq3.HOLDS
    assert rq3.combine([True] * 11 + [None]) == rq3.UNDECIDED
    assert rq3.combine([None, False, True]) == rq3.FAILS
    assert rq3.h3c(True, None) == rq3.UNDECIDED
    assert rq3.h3c(True, True) == rq3.HOLDS
    assert rq3.h3c(True, False) == rq3.FAILS


def planted_session(name="h3", conditions=None, rounds=5, extra_session=None):
    """A finished session holding every decision comparison with planted step times."""
    conditions = conditions or {}
    rows = []
    for n, length, d in rq3.H3A_CONFIGS:
        for b in ("efficient", "flash", "cudnn"):
            rows.append((rq3.h3a_name(n, length, d), b, TIGHT))
    for n in rq3.H3B_SIZES:
        rows += [(rq3.h3b_name(n), "full", FULL), (rq3.h3b_name(n), "proxy", PROXY)]
    rows += [(rq3.H3C_NAME, "fp32", FP32), (rq3.H3C_NAME, "bf16", BF16)]
    table = {(c, n): conditions.get((c, n), ("ok", v)) for c, n, v in rows}
    session = {"name": name, "regime": "steady", "rounds": rounds} | (extra_session or {})
    config = {
        "session": session,
        "condition": [{"comparison": c, "name": n, "measure": "window"} for c, n, _ in rows],
    }
    return {"name": name, "config": config, "conditions": table, "extras": {}}


def test_decide_gives_every_comparison_and_hypothesis():
    rows, summary = rq3.decide([planted_session()])
    assert len(rows) == 15
    assert {r["hypothesis"]: r["status"] for r in summary} == {
        "H3a": rq3.HOLDS,  # three backends with the same times
        "H3b": rq3.HOLDS,  # share near 0.58 with a lower bound above 0.5
        "H3c throughput": rq3.HOLDS,
        "H3c": rq3.UNDECIDED,  # F3 pending
    }


def test_decide_marks_a_not_tested_comparison_and_leaves_its_hypothesis_undecided():
    name = rq3.h3a_name(3_416, 50, 64)
    session = planted_session(conditions={(name, "flash"): ("not tested", [])})
    rows, summary = rq3.decide([session])
    row = next(r for r in rows if r["comparison"] == name)
    assert row["verdict"] == rq3.NOT_TESTED and "flash: not tested" in row["why"]
    assert summary[0] == {"hypothesis": "H3a", "status": rq3.UNDECIDED}


def test_decide_drops_an_unsupported_backend_and_refuses_unregistered_or_repeated_sessions():
    name = rq3.h3a_name(3_416, 50, 64)
    session = planted_session(conditions={(name, "cudnn"): ("unsupported", [])})
    rows, _ = rq3.decide([session])
    assert next(r for r in rows if r["comparison"] == name)["verdict"] == rq3.HOLDS
    with pytest.raises(ValueError, match="rounds 2"):
        rq3.decide([planted_session(rounds=2)])
    with pytest.raises(ValueError, match="window limits"):
        rq3.decide([planted_session(extra_session={"window_min_s": 10.0})])
    with pytest.raises(ValueError, match="appears in"):
        rq3.decide([planted_session("a"), planted_session("b")])
