"""Planted faults in the RQ3 timing and decision rules; the listed check must fail for the
reason it states (METHODS 11.3, docs/MUTATIONS.md)."""

import statistics

import numpy as np
import pytest
from test_rq3_rules import (
    check_h3a_reselection,
    check_h3a_verdicts,
    check_h3b_interval,
    check_h3c_interval,
    check_limits,
    check_noise_and_reading,
)
from test_rq3_session import check_exclusion_rule
from test_rq3_timing import (
    check_attention_attribution,
    check_warm_up_is_not_timed,
    check_window_step_time,
)

from seqrec.analysis import rq3
from seqrec.rq3 import session, timing


def test_step_time_from_the_median_block(monkeypatch):
    median_block = property(lambda w: statistics.median(w.block_seconds) / timing.BLOCK_STEPS)
    monkeypatch.setattr(timing.Window, "step_s", median_block)
    with pytest.raises(AssertionError):
        check_window_step_time()


def test_warm_up_skipped(monkeypatch):
    monkeypatch.setattr(timing, "warm_up", lambda *args, **kwargs: 0)
    with pytest.raises(AssertionError):
        check_warm_up_is_not_timed(monkeypatch)


def test_attention_events_without_their_children(monkeypatch):
    monkeypatch.setattr(timing, "subtree", lambda event: iter([event]))
    with pytest.raises(AssertionError):
        check_attention_attribution()


def test_h3a_backends_fixed_by_their_point_medians(monkeypatch):
    def fixed(medians):
        if medians.ndim == 1:
            return medians.max() / medians.min()
        centre = np.median(medians, axis=1)
        return medians[np.argmax(centre)] / medians[np.argmin(centre)]

    monkeypatch.setattr(rq3, "slowest_over_fastest", fixed)
    with pytest.raises(AssertionError):
        check_h3a_reselection()


def test_conditions_resampled_together(monkeypatch):
    def joint(times, seed, resamples=rq3.RESAMPLES):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, rq3.REPEATS, size=(resamples, rq3.REPEATS))
        return {k: np.median(np.asarray(v)[idx], axis=1) for k, v in times.items()}

    monkeypatch.setattr(rq3, "resampled_medians", joint)
    with pytest.raises(AssertionError):
        check_h3c_interval()


def test_ninety_percent_intervals(monkeypatch):
    monkeypatch.setattr(rq3, "PERCENTILES", (5.0, 95.0))
    with pytest.raises(AssertionError):
        check_h3c_interval()


def test_h3b_share_over_the_proxy_time(monkeypatch):
    monkeypatch.setattr(rq3, "share", lambda full, proxy: (full - proxy) / proxy)
    with pytest.raises(AssertionError):
        check_h3b_interval()


def test_h3c_ratio_inverted(monkeypatch):
    monkeypatch.setattr(rq3, "throughput", lambda fp32, bf16: bf16 / fp32)
    with pytest.raises(AssertionError):
        check_h3c_interval()


@pytest.mark.parametrize("name, value", [("H3B_LIMIT", 0.49), ("H3C_LIMIT", 1.31)])
def test_limits_moved(monkeypatch, name, value):
    monkeypatch.setattr(rq3, name, value)
    with pytest.raises(AssertionError):
        check_limits()


def test_noise_as_the_mean_spread(monkeypatch):
    monkeypatch.setattr(rq3, "noise", lambda t: statistics.fmean(rq3.spread(v) for v in t.values()))
    with pytest.raises(AssertionError):
        check_noise_and_reading()


def test_noise_ignored_in_the_h3a_verdict(monkeypatch):
    monkeypatch.setattr(rq3, "noise", lambda t: 0.0)
    with pytest.raises(AssertionError):
        check_h3a_verdicts()


def test_a_difference_equal_to_the_noise_reported(monkeypatch):
    monkeypatch.setattr(rq3, "reading", lambda d, n: rq3.NO_DIFFERENCE if d < n else rq3.DIFFERENCE)
    with pytest.raises(AssertionError):
        check_noise_and_reading()


def test_clock_limit_of_ten_percent(monkeypatch):
    monkeypatch.setattr(session, "CLOCK_LIMIT", 0.10)
    with pytest.raises(AssertionError):
        check_exclusion_rule()


def test_power_brake_events_ignored(monkeypatch):
    hardware = {k: v for k, v in session.HARDWARE.items() if k != "hw_power_brake"}
    monkeypatch.setattr(session, "HARDWARE", hardware)
    with pytest.raises((AssertionError, KeyError)):
        check_exclusion_rule()
