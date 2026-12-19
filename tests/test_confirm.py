"""The confirmatory analysis on hand-made final runs: which runs feed which registered
comparison, the size of the family each is corrected in, and what is concluded from them."""

import csv
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from seqrec.analysis import confirm, families, inference
from seqrec.analysis.confirm import NOT_SUPPORTED, SUPPORTED, Outcome
from seqrec.analysis.families import A1, A2, A3, A4, A5, Comparison
from seqrec.analysis.inference import NOT_REJECTED, PENDING, REJECTED
from seqrec.analysis.power import DELTA, directional_power, equivalence_power, pooled_sd
from seqrec.cli import main as cli_main
from seqrec.data.stats import write_csv

REPO = Path(__file__).resolve().parents[1]
OFFSETS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
# Test NDCG@10 per arm on leave-one-out: A1 far below the rest, A3 and A4 within 2% of A2,
# A5 below A2 by more than 2%.
LOO = {A1: 0.100, A2: 0.150, A3: 0.151, A4: 0.152, A5: 0.130}
GTS = {A1: 0.050, A2: 0.060, A3: 0.061, A4: 0.062, A5: 0.070}  # A5 ahead here
SIGMA = 0.004


REACH = {A2: 10.0, A1: 100.0, A3: 50.0, A4: 30.0}


def final_rows(
    dataset="ml-1m", loo=LOO, gts=GTS, spread=1e-4, pod="pod1", shuffled=0.05, reach=REACH
):
    """Five seeds per arm and split; y spreads symmetrically around log(mean) in steps of
    `spread`. HR@10 is twice NDCG@10 except for A4, where it is 1.5 times. Validation climbs
    0.05, 0.12, 0.20 in three epochs of `reach[arm] + seed` seconds; an arm whose reach is
    None stays at 0.05."""
    rows = []

    def add(arm, split, shuffle, mean):
        for seed, k in enumerate(OFFSETS, start=1):
            ndcg = mean * math.exp(k * spread)
            step = reach.get(arm, 5.0)
            epoch_s = (step or 1.0) + seed
            values = [0.05, 0.12, 0.20] if step else [0.05]
            records = [[(i + 1) * epoch_s, v] for i, v in enumerate(values)]
            rows.append({
                "run_id": f"{arm}-{dataset}-{split}-s{seed}" + ("-sh" if shuffle != "none" else ""),
                "dataset": dataset, "split": split, "arm": arm, "seed": str(seed),
                "phase": "final", "shuffle": shuffle, "tag": "", "status": "tested", "pod": pod,
                "test_ndcg@10": repr(ndcg),
                "test_hr@10": repr(ndcg * (1.5 if arm == A4 else 2.0)),
                "validation_records": json.dumps(records),
                "hardware_slowdown": "False", "slow_epochs": "", "sm_mhz_median": "2000.0",
            })  # fmt: skip

    for arm, mean in loo.items():
        add(arm, "loo", "none", mean)
    for arm, mean in gts.items():
        add(arm, "gts", "none", mean)
    for arm in (A2, A5):
        add(arm, "loo", "train_eval", shuffled)
    return rows


# The batch files of the three studied datasets, as the command of D069 reads them.
COMMITTED_RUNS = [
    REPO / "results" / "volume-g2f1edjgjj" / f"m3-{p}-{d}.csv"
    for d in ("ml-1m", "video-games", "steam")
    for p in ("tune", "final")
]


def by_name(outcomes, variant="primary"):
    return {o.comparison.name: o for o in outcomes if o.variant == variant}


@pytest.fixture(scope="module")
def outcomes():
    return confirm.analyze(final_rows(), {"ml-1m": SIGMA})


def test_each_comparison_reads_the_runs_of_its_two_arms(outcomes):
    primary = by_name(outcomes)
    o = primary[f"F1 ml-1m {A2} vs {A5}"]
    assert (o.n_a, o.n_b) == (5, 5)
    assert o.estimate == pytest.approx(math.log(0.150 / 0.130))
    assert o.low < o.estimate < o.high
    y = {arm: np.log(mean) + 1e-4 * OFFSETS for arm, mean in LOO.items()}
    assert o.p == pytest.approx(inference.p_two_sided(y[A2], y[A5]), rel=1e-9, abs=0)
    w = inference.welch(y[A2], y[A5])
    from scipy import stats

    assert o.high - o.estimate == pytest.approx(stats.t.ppf(0.975, w.df) * w.se)
    assert primary[f"F1-NI ml-1m {A2} vs {A5}"].p == pytest.approx(
        inference.p_above(y[A2], y[A5], -DELTA), rel=1e-9, abs=0
    )
    assert primary[f"F1-ME ml-1m {A5} vs {A1}"].p == pytest.approx(
        inference.p_above(y[A5], y[A1], DELTA), rel=1e-9, abs=0
    )
    assert primary[f"F2 ml-1m {A3} vs {A2}"].p == pytest.approx(
        inference.p_tost(y[A3], y[A2]), rel=1e-9, abs=0
    )
    shuffled = np.log(0.05) + 1e-4 * OFFSETS
    assert primary[f"F4 ml-1m {A5} vs C1-{A5}"].p == pytest.approx(
        inference.p_above(y[A5], shuffled, DELTA), rel=1e-9, abs=0
    )


def test_one_dataset_decides_what_it_can_and_leaves_the_rest_pending(outcomes):
    """Differences far beyond the noise: every MovieLens-1M test with a tiny p is rejected in
    its whole family; tests with p near 1 are not rejected; Steam and Video_Games are pending,
    and the dropped MovieLens-20M has no rows (D070)."""
    primary = by_name(outcomes)
    assert len(primary) == 24 + 2 + 12 + 8 + 8 + 12 + 6 - (6 + 1 + 3 + 2 + 2 + 3 + 2)
    assert not any(" ml-20m " in name for name in primary)
    for name, o in primary.items():
        if " ml-1m " not in name:
            assert (o.p, o.status, o.estimate) == (None, PENDING, None), name
    assert {o.status for n, o in primary.items() if n.startswith("F1 ml-1m")} == {REJECTED}
    assert primary[f"F1-NI ml-1m {A2} vs {A5}"].status == REJECTED
    assert {o.status for n, o in primary.items() if n.startswith("F1-ME ml-1m")} == {REJECTED}
    assert {o.status for n, o in primary.items() if n.startswith("F2 ml-1m")} == {REJECTED}
    assert {o.status for n, o in primary.items() if n.startswith("F4 ml-1m")} == {REJECTED}
    # gaps of 15% to 30%: equivalence is out of reach whatever the other datasets give
    assert {o.status for n, o in primary.items() if n.startswith("F5 ml-1m")} == {NOT_REJECTED}


def test_a_p_value_between_the_strictest_and_the_loosest_step_is_pending():
    """A4 against A2 with enough spread that its directional p, the sixth of MovieLens-1M,
    lies above 0.05/19 and below 0.05/7. The six F1 tests of MovieLens-20M count with p = 1
    (D070) and the twelve of Steam and Video_Games are still to come, so Holm compares it with
    0.05/19 if those twelve come last and with 0.05/7 if they come first: it is neither
    rejected nor safe."""
    rows = final_rows(loo=LOO | {A4: 0.1508}, spread=1.4e-3)
    y2, y4 = (np.log(m) + 1.4e-3 * OFFSETS for m in (LOO[A2], 0.1508))
    p = inference.p_two_sided(y4, y2)
    assert 0.05 / 19 < p < 0.05 / 7
    o = by_name(confirm.analyze(rows, {"ml-1m": SIGMA}))
    assert o[f"F1 ml-1m {A4} vs {A2}"].p == pytest.approx(p)
    assert o[f"F1 ml-1m {A4} vs {A2}"].status == PENDING
    assert o[f"F1 ml-1m {A2} vs {A1}"].status == REJECTED


def test_the_dropped_dataset_keeps_its_places_in_f1():
    """D070: with the three studied datasets in, nothing is pending and MovieLens-20M has no
    rows, but its six F1 tests count with p = 1, so F1 keeps its registered 24. A4 against A2
    on MovieLens-1M has the largest of the 18 F1 p-values, above 0.05/7, the threshold of its
    step 18 of 24, and below 0.05, that of the last step in a family of 18: it is not
    rejected, where a family shrunk to the datasets that ran would reject it."""
    rows = [
        *final_rows(loo=LOO | {A4: 0.1508}, spread=1.5e-3),
        *final_rows("steam"),
        *final_rows("video-games"),
    ]
    y2, y4 = (np.log(m) + 1.5e-3 * OFFSETS for m in (LOO[A2], 0.1508))
    p = inference.p_two_sided(y4, y2)
    assert 0.05 / 7 < p < 0.05
    outcomes = confirm.analyze(rows, dict.fromkeys(families.STUDIED, SIGMA))
    primary = by_name(outcomes)
    f1 = {name: o.p for name, o in primary.items() if name.startswith("F1 ")}
    assert len(f1) == 18 and max(f1.values()) == pytest.approx(p)
    assert primary[f"F1 ml-1m {A4} vs {A2}"].status == NOT_REJECTED
    assert {o.status for o in outcomes} <= {REJECTED, NOT_REJECTED}
    assert not any(o.comparison.dataset == "ml-20m" for o in outcomes)


def test_the_committed_tables_follow_from_the_committed_runs(tmp_path):
    """The command of D069 on the six batch files of the three studied datasets writes the
    committed tables byte for byte. Under D070 the three comparisons that waited for
    MovieLens-20M are not rejected, so H1b does not hold on MovieLens-1M and G1 is
    inconclusive there; with the families shrunk to three datasets they would be rejected."""
    committed = REPO / "results" / "analysis"
    confirm.report(COMMITTED_RUNS, tmp_path)
    for name in ("tests", "conclusions", "arms", "times"):
        written = (tmp_path / f"{name}.csv").read_bytes()
        assert written == (committed / f"{name}.csv").read_bytes(), name
    with (tmp_path / "tests.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        tests = {(t["variant"], t["family"], t["dataset"], t["a"], t["b"]): t for t in rows}
    with (tmp_path / "conclusions.csv").open(encoding="utf-8", newline="") as f:
        result = {(c["question"], c["dataset"]): c["result"] for c in csv.DictReader(f)}
    for key in [
        ("primary", "F1", "ml-1m", A5, A1),
        ("primary", "F1-ME", "ml-1m", A5, A1),
        ("HR@10", "F2", "steam", A4, A2),
    ]:
        assert tests[key]["status"] == NOT_REJECTED, key
    assert (result["H1b", "ml-1m"], result["G1", "ml-1m"]) == (NOT_SUPPORTED, "inconclusive")
    assert {t["status"] for t in tests.values()} == {REJECTED, NOT_REJECTED}
    assert {d for _, _, d, _, _ in tests} == {d for _, d in result} == set(families.STUDIED)


def test_the_clock_that_flags_a_run_needs_the_tuning_and_final_runs_of_each_dataset(tmp_path):
    """METHODS 8 flags a run against the median SM clock of the M3 runs, tuning trials
    included, so inputs whose tuning and final runs cover different datasets would flag
    against another clock. The analysis stops instead of writing tables from it."""
    finals = [path for path in COMMITTED_RUNS if "-final-" in path.name]
    with pytest.raises(ValueError, match="tuning runs of none and final runs of ml-1m, steam"):
        confirm.report(finals, tmp_path)
    with pytest.raises(ValueError, match="tuning runs of ml-1m, steam, video-games and final"):
        confirm.report([p for p in COMMITTED_RUNS if p.name != "m3-final-steam.csv"], tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ["nan", "0", ""])
def test_a_run_without_a_usable_score_is_named(tmp_path, value):
    """A tested final run whose metric is not a number above 0 stops the analysis with its
    run_id, the column and the value, before any table is written."""
    runs = REPO / "results" / "volume-g2f1edjgjj"
    with (runs / "m3-final-ml-1m.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = next(r for r in rows if r["status"] == "tested")
    bad["test_ndcg@10"] = value
    final = tmp_path / "m3-final-ml-1m.csv"
    write_csv(final, rows)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=rf"^{bad['run_id']}: test_ndcg@10 is '{value}'"):
        confirm.report([runs / "m3-tune-ml-1m.csv", final], out)
    assert not out.exists()


def test_every_holm_correction_takes_the_whole_registered_family(tmp_path, monkeypatch):
    """D068, D070: on the committed runs each of the 15 Holm corrections gets every registered
    comparison of its family, none of them missing. Those of MovieLens-20M, and in the timing
    repeat those of Steam, where it is not run, enter with p = 1 and have no row; every other
    comparison has one."""
    calls, holm = [], inference.holm
    monkeypatch.setattr(inference, "holm", lambda p: calls.append(dict(p)) or holm(p))
    confirm.report(COMMITTED_RUNS, tmp_path)
    with (tmp_path / "tests.csv").open(encoding="utf-8", newline="") as f:
        rows = Counter((t["variant"], t["family"]) for t in csv.DictReader(f))
    order = [(v, name) for v, _, _, names in confirm.VARIANTS for name in names]
    assert len(calls) == len(order) == 15
    for (variant, name), pvalues in zip(order, calls, strict=True):
        family = families.family(name)
        never = {
            c.name
            for c in family
            if c.dataset in families.DROPPED
            or (variant == confirm.UNFLAGGED and c.dataset == "steam")
        }
        assert set(pvalues) == {c.name for c in family}, (variant, name)
        assert None not in pvalues.values() and all(pvalues[n] == 1.0 for n in never)
        assert rows[variant, name] == len(family) - len(never), (variant, name)


def test_final_runs_of_the_dropped_dataset_stop_the_analysis():
    with pytest.raises(ValueError, match="final runs of ml-20m, which D070 dropped"):
        confirm.analyze(
            [*final_rows(), *final_rows("ml-20m")], dict.fromkeys(families.DATASETS, SIGMA)
        )


def test_time_to_target_uses_the_group_of_twenty_on_one_pod():
    """Target 0.95 x 0.20 = 0.19, reached in the third epoch: 3 x (reach + seed) seconds. A4
    never reaches it. A sixth seed with a far higher validation value is outside the group,
    and so is BERT4Rec."""
    rows = final_rows(reach=REACH | {A4: None})
    extra = dict(rows[5], seed="6", run_id="extra", validation_records="[[1.0, 0.9]]")  # A2
    target, times, _ = confirm.time_group([*rows, extra], "ml-1m")
    assert target == pytest.approx(0.19)
    assert times[A2] == [33.0, 36.0, 39.0, 42.0, 45.0]
    assert times[A1] == [303.0, 306.0, 309.0, 312.0, 315.0]
    assert times[A4] == [math.inf] * 5
    assert sorted(times) == sorted([A1, A2, A3, A4])
    o = by_name(confirm.analyze(rows, {"ml-1m": SIGMA}))
    slower = o[f"F6 ml-1m {A2} vs {A1}"]
    assert slower.p == pytest.approx(1 / 252) and slower.status == REJECTED
    assert slower.estimate == pytest.approx(309 / 39)  # median of A1 over median of A2
    assert o[f"F6 ml-1m {A2} vs {A4}"].estimate == math.inf
    assert o[f"F6 steam {A2} vs {A1}"].status == PENDING


def test_a_target_between_two_records_is_reached_at_the_later_one():
    """With every A2 run ending at 0.30 the target is 0.95 x 0.30 = 0.285. The record at 0.24
    is below it, so a run reaches the target at its next record, and runs that end at 0.20
    are censored."""
    rows = final_rows()
    for r in rows:
        if r["arm"] == A2 and r["split"] == "loo" and r["shuffle"] == "none":
            r["validation_records"] = "[[4.0, 0.1], [8.0, 0.24], [20.0, 0.3]]"
        if r["arm"] == A3 and r["split"] == "loo" and r["seed"] in ("1", "2", "3"):
            r["validation_records"] = "[[4.0, 0.1], [8.0, 0.24], [20.0, 0.3]]"
    target, times, _ = confirm.time_group(rows, "ml-1m")
    assert target == pytest.approx(0.285)
    assert times[A2] == [20.0] * 5
    assert times[A3] == [20.0, 20.0, 20.0, math.inf, math.inf]
    assert times[A1] == [math.inf] * 5


def test_the_timing_repeat_leaves_out_flagged_runs():
    """METHODS 7.6 with the flags of METHODS 8 and D038. A1's fastest run overlaps A2 and is
    flagged for a hardware event, an A2 run for slow epochs and an A3 run for a clock more
    than 5% below the median of 2,000 MHz: 1,899 is flagged, 1,900 is not."""
    rows = final_rows()
    runs = {
        (r["arm"], r["seed"]): r for r in rows if r["split"] == "loo" and r["shuffle"] == "none"
    }
    runs[A1, "1"] |= {"validation_records": "[[34.0, 0.2]]", "hardware_slowdown": "True"}
    runs[A2, "5"]["slow_epochs"] = "True"
    runs[A3, "2"]["sm_mhz_median"] = "1899.0"
    runs[A3, "3"]["sm_mhz_median"] = "1900.0"
    _, times, flags = confirm.time_group(rows, "ml-1m", clock=2000.0)
    assert times[A1][0] == 34.0
    assert flags == {
        A1: [True, False, False, False, False], A2: [False, False, False, False, True],
        A3: [False, True, False, False, False], A4: [False] * 5,
    }  # fmt: skip
    assert confirm.time_group(rows, "ml-1m")[2][A3] == [False] * 5  # no clock to compare with
    outcomes = confirm.analyze(rows, {"ml-1m": SIGMA}, clock=2000.0)
    name = f"F6 ml-1m {A2} vs {A1}"
    primary, repeat = by_name(outcomes)[name], by_name(outcomes, confirm.UNFLAGGED)[name]
    # A2 is 33, 36, 39, 42, 45 and A1 34, 306, 309, 312, 315: A2 has ranks 1, 3, 4, 5, 6 with
    # sum 19, and 12 of the 252 splits have a rank sum of 19 or less (1, 1, 2, 3 and 5 splits
    # with sums 15 to 19)
    assert primary.p == pytest.approx(12 / 252) and (primary.n_a, primary.n_b) == (5, 5)
    assert (repeat.n_a, repeat.n_b) == (4, 4) and repeat.p == pytest.approx(1 / 70)
    assert len(by_name(outcomes, confirm.UNFLAGGED)) == 12 - 3  # none for MovieLens-20M (D070)


def test_the_timing_repeat_is_not_run_where_every_run_of_an_arm_is_flagged():
    """D068: with every A1 run on Steam flagged for its clock, the repeat has no A1 times
    there. It is not made on that dataset and has no rows; the primary analysis and the
    repeat on the other datasets stay as they are. The analysis used to stop on the empty
    group."""
    rows = [*final_rows(), *final_rows("steam")]
    for r in rows:
        if (r["dataset"], r["arm"], r["split"], r["shuffle"]) == ("steam", A1, "loo", "none"):
            r["sm_mhz_median"] = "1899.0"
    sigma = {"ml-1m": SIGMA, "steam": SIGMA}
    assert confirm.unrun_repeats(rows, clock=2000.0) == {"steam": [A1]}
    assert confirm.unrun_repeats(rows) == {}  # no clock to compare with
    outcomes = confirm.analyze(rows, sigma, clock=2000.0)
    repeat = by_name(outcomes, confirm.UNFLAGGED)
    assert len(repeat) == 6 and {name.split()[1] for name in repeat} == {"ml-1m", "video-games"}
    assert by_name(outcomes)[f"F6 steam {A2} vs {A1}"].p == pytest.approx(1 / 252)
    alone = by_name(
        confirm.analyze(final_rows(), {"ml-1m": SIGMA}, clock=2000.0), confirm.UNFLAGGED
    )
    for name, o in repeat.items():
        assert (o.p, o.status) == (alone[name].p, alone[name].status)


def test_a_second_run_in_the_group_is_refused_not_taken_silently():
    """A group trained again (METHODS 9.4) must not replace the first by the order of files."""
    rows = final_rows()
    again = dict(rows[5], run_id="again", pod="pod2")
    with pytest.raises(ValueError, match="second run"):
        confirm.time_group([*rows, again], "ml-1m")


def test_a_final_run_that_was_not_tested_yet_stops_the_analysis():
    """A dataset is analysed after its test reads. A run that failed or diverged stays out
    and shows in the counts; a run that only waits for its read would shrink its arm."""
    rows = final_rows()
    rows[22]["status"] = "trained"  # BERT4Rec, leave-one-out, seed 3
    with pytest.raises(ValueError, match="bert4rec-ml-1m-loo-s3.*trained"):
        confirm.analyze(rows, {"ml-1m": SIGMA})
    rows[22]["status"] = "failed"
    o = by_name(confirm.analyze(rows, {"ml-1m": SIGMA}))[f"F1 ml-1m {A2} vs {A5}"]
    assert (o.n_a, o.n_b) == (5, 4)


def test_a_final_run_whose_read_did_not_complete_stops_the_analysis():
    """Its read is recorded and cannot be made again; the case is decided by hand (D031),
    not by leaving the run out of its arm."""
    rows = final_rows()
    rows[22]["status"] = "test_failed"  # BERT4Rec, leave-one-out, seed 3
    with pytest.raises(ValueError, match="bert4rec-ml-1m-loo-s3 is test_failed"):
        confirm.analyze(rows, {"ml-1m": SIGMA})


def test_a_group_spread_over_two_pods_is_not_compared():
    rows = final_rows()
    rows[7]["pod"] = "pod2"  # one SASRec-CE run
    with pytest.raises(ValueError, match="Pods"):
        confirm.analyze(rows, {"ml-1m": SIGMA})
    rows = [r for r in final_rows() if not (r["arm"] == A3 and r["seed"] == "4")]
    with pytest.raises(ValueError, match="lacks"):
        confirm.time_group(rows, "ml-1m")


def test_the_temporal_split_and_hr_variants_read_their_own_values(outcomes):
    gts = by_name(outcomes, "temporal split")
    assert len(gts) == 24 + 2 + 12 + 8 + 8 - (6 + 1 + 3 + 2 + 2)  # no MovieLens-20M (D070)
    assert gts[f"F1 ml-1m {A2} vs {A5}"].estimate == pytest.approx(math.log(0.060 / 0.070))
    assert gts[f"F1-NI ml-1m {A2} vs {A5}"].status == NOT_REJECTED  # decided: p is near 1
    hr = by_name(outcomes, "HR@10")
    assert len(hr) == 24 + 8 - (6 + 2)
    assert hr[f"F1 ml-1m {A4} vs {A2}"].estimate == pytest.approx(math.log(0.152 * 1.5 / 0.300))
    assert hr[f"F1 ml-1m {A2} vs {A1}"].estimate == pytest.approx(math.log(1.5))


def test_power_comes_from_the_registered_functions_at_the_datasets_sigma(outcomes):
    primary = by_name(outcomes)
    assert primary[f"F1 ml-1m {A2} vs {A5}"].power == pytest.approx(directional_power(SIGMA, 5))
    assert primary[f"F2 ml-1m {A3} vs {A2}"].power == pytest.approx(equivalence_power(SIGMA, 5))
    assert primary[f"F2 ml-1m {A3} vs {A2}"].underpowered is False
    assert primary[f"F1 steam {A2} vs {A5}"].power is None


def test_supplementary_power_takes_sigma_from_the_two_arms_compared():
    """D055: beside the registered power at the sigma pooled over the five arms, every
    directional and equivalence comparison reports a power at the sigma pooled over its own
    two arms, in every variant. Nothing registered changes."""
    spreads = dict(zip(LOO, (1e-3, 2e-3, 3e-3, 4e-3, 5e-2), strict=True))  # A5 spreads most
    values = {arm: np.log(LOO[arm]) + spread * OFFSETS for arm, spread in spreads.items()}
    outcomes = confirm.analyze(final_rows(), {"ml-1m": SIGMA}, validation={"ml-1m": values})
    registered = confirm.analyze(final_rows(), {"ml-1m": SIGMA})
    assert [replace(o, supplementary_power=None) for o in outcomes] == registered
    for variant in ("primary", "temporal split", "HR@10"):
        o = by_name(outcomes, variant)
        assert o[f"F1 ml-1m {A2} vs {A5}"].supplementary_power == pytest.approx(
            directional_power(pooled_sd([values[A2], values[A5]]), 5)
        )
        assert o[f"F2 ml-1m {A3} vs {A2}"].supplementary_power == pytest.approx(
            equivalence_power(pooled_sd([values[A3], values[A2]]), 5)
        )
    primary = by_name(outcomes)
    without_a5 = primary[f"F1 ml-1m {A2} vs {A1}"].supplementary_power
    assert without_a5 > primary[f"F1 ml-1m {A2} vs {A5}"].supplementary_power
    none_reported = (
        f"F1-NI ml-1m {A2} vs {A5}", f"F1-ME ml-1m {A5} vs {A1}", f"F4 ml-1m {A2} vs C1-{A2}",
        f"F6 ml-1m {A2} vs {A1}", f"F1 steam {A2} vs {A5}",
    )  # fmt: skip
    for name in none_reported:
        assert primary[name].supplementary_power is None, name


# SHA-256 of the MovieLens-1M tables as committed with their analysis (D054), before any
# supplementary column existed. arms.csv takes its truncation share from D030 since D061: the
# floor baselines have none where D054's table gave 0.0 (cf441c7c...). Since D070, tests.csv
# and conclusions.csv have no MovieLens-20M rows, and with its p-values at 1 four comparisons
# that needed them go from pending to not rejected: F1 and F1-ME of BERT4Rec against
# SASRec-BCE, and the HR@10 repeats of F1 for BERT4Rec against SASRec-BCE and for gSASRec
# against BERT4Rec; H1b goes to not supported and G1 to inconclusive (D054: 9697c171... and
# 58977aad...).
ML_1M_TABLES = {
    "tests": "ba477fd4cafb8688af255f4eeea2ab914a26114113bb714d94ed6e039c51696d",
    "conclusions": "2d47b710c60b47ce1bbea7573e47ddb482fcf1b3e5e8c03bdffbdefd34a93d80",
    "arms": "5e634759d74d263c6e320da06f325768b16c3766ca31bae49e3f0acd27f7c397",
    "times": "b5e0614e4b90cadf7a8c4050e355ad1882e2996c5dca1d7705639b8a7070cdc0",
}


def registered_columns(path: Path) -> bytes:
    """A table as `write_csv` writes it, without its supplementary columns."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    keep = [i for i, name in enumerate(rows[0]) if not name.startswith("supplementary")]
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([[r[i] for i in keep] for r in rows])
    return out.getvalue().encode()


def test_the_movielens_1m_tables_keep_every_registered_column_byte_for_byte(tmp_path):
    runs = REPO / "results" / "volume-g2f1edjgjj"
    confirm.report([runs / "m3-tune-ml-1m.csv", runs / "m3-final-ml-1m.csv"], tmp_path)
    for name, digest in ML_1M_TABLES.items():
        assert hashlib.sha256(registered_columns(tmp_path / f"{name}.csv")).hexdigest() == digest
    with (tmp_path / "tests.csv").open(encoding="utf-8", newline="") as f:
        assert next(csv.reader(f))[-1] == "supplementary_power"


def test_the_truncation_share_of_an_arm_is_that_of_d030():
    """D030, D031, D035: truncated runs among those that stopped by patience, the epoch cap,
    the guard or the start limit, as in overview.csv. A run that diverged after its best
    checkpoint is left out; a floor baseline, which stops as converged, has no share."""

    def run(arm, stop, truncated):
        return {
            "dataset": "ml-1m", "split": "loo", "shuffle": "none", "arm": arm, "tag": "",
            "status": "trained", "stop_reason": stop, "truncated": str(truncated),
            "gpu_hours": "0.1",
        }  # fmt: skip

    rows = [run(A1, "patience", False) for _ in range(7)]
    rows += [run(A1, "no_start", True) for _ in range(2)] + [run(A1, "diverged", False)]
    rows.append(run("mostpop", "converged", False))
    shares = {r["arm"]: r["truncated_share"] for r in confirm.arms_table(rows)}
    assert shares == {A1: pytest.approx(2 / 9), "mostpop": None}


def test_a_dataset_with_final_runs_must_have_every_group():
    rows = [r for r in final_rows() if r["shuffle"] == "none"]
    with pytest.raises(ValueError, match="F4"):
        confirm.analyze(rows, {"ml-1m": SIGMA})
    rows = [r for r in final_rows() if r["split"] == "loo"]
    with pytest.raises(ValueError, match="temporal split"):
        confirm.analyze(rows, {"ml-1m": SIGMA})
    twice = final_rows() + final_rows()[:1]
    with pytest.raises(ValueError, match="second run"):
        confirm.analyze(twice, {"ml-1m": SIGMA})


def test_conclusions_of_one_dataset(outcomes):
    result = {(c["question"], c["dataset"]): c["result"] for c in confirm.conclusions(outcomes)}
    for question in ("H1a", "H1b", "H2a", "H2b sampled softmax", "H2b gBCE", "H2b BCE"):
        assert result[question, "ml-1m"] == SUPPORTED, question
    assert result[f"shuffle control {A2}", "ml-1m"] == SUPPORTED
    assert result[f"shuffle control {A5}", "ml-1m"] == SUPPORTED
    assert (f"shuffle control {A5}", "steam") not in result and ("H1a", "steam") not in result
    assert result["H1b", "steam"] == PENDING
    assert not any(dataset == "ml-20m" for _, dataset in result)  # dropped (D070)
    # A5 ahead of A1, A4 and A2 ahead of A5, as published, by far more than 2%
    assert result["G1", "ml-1m"] == result["G2", "ml-1m"] == result["G3", "ml-1m"] == "confirmed"
    assert result["G2", "steam"].startswith("pending: reversed below SESOI or reversed or")


def test_a_hypothesis_needs_all_its_tests():
    assert confirm.all_rejected([REJECTED, REJECTED, REJECTED]) == SUPPORTED
    assert confirm.all_rejected([REJECTED, PENDING, REJECTED]) == PENDING
    assert confirm.all_rejected([REJECTED, PENDING, NOT_REJECTED]) == NOT_SUPPORTED


def gap(sign, estimate, directional, tost):
    c = Comparison("F1", "ml-1m", "directional", A5, A1)
    return confirm.gap_class(
        sign,
        Outcome("primary", c, status=directional, estimate=estimate),
        Outcome("primary", c, status=tost),
    )


@pytest.mark.parametrize(
    "sign, estimate, directional, tost, expected",
    [
        (+1, -0.01, REJECTED, REJECTED, ["reversed below SESOI"]),
        (+1, -0.10, REJECTED, NOT_REJECTED, ["reversed"]),
        (+1, +0.01, REJECTED, REJECTED, ["confirmed below SESOI"]),
        (+1, +0.10, REJECTED, NOT_REJECTED, ["confirmed"]),
        (-1, -0.10, REJECTED, NOT_REJECTED, ["confirmed"]),
        (-1, +0.10, REJECTED, NOT_REJECTED, ["reversed"]),
        (+1, +0.001, NOT_REJECTED, REJECTED, ["equivalent"]),
        (+1, -0.03, NOT_REJECTED, NOT_REJECTED, ["inconclusive"]),
        (+1, +0.10, PENDING, NOT_REJECTED, ["confirmed", "inconclusive"]),
        (+1, +0.01, REJECTED, PENDING, ["confirmed below SESOI", "confirmed"]),
        (+1, -0.01, PENDING, REJECTED, ["reversed below SESOI", "equivalent"]),
        (-1, -0.01, PENDING, REJECTED, ["confirmed below SESOI", "equivalent"]),
        (
            +1,
            None,
            PENDING,
            REJECTED,
            ["reversed below SESOI", "confirmed below SESOI", "equivalent"],
        ),
        (+1, -0.01, NOT_REJECTED, PENDING, ["equivalent", "inconclusive"]),
        (+1, None, PENDING, PENDING, list(confirm.GAP_CLASSES)),
    ],
)
def test_the_class_of_a_published_gap_is_the_first_that_applies(
    sign, estimate, directional, tost, expected
):
    assert gap(sign, estimate, directional, tost) == expected


def test_rank_agreement_between_the_two_splits():
    """Leave-one-out orders the arms A1 < A5 < A2 < A3 < A4; the temporal split moves A5 to
    the top: three of the ten pairs change order, so tau = (7 - 3) / 10."""
    assert confirm.rank_agreement(final_rows(), "ml-1m") == pytest.approx(0.4)
    assert confirm.rank_agreement(final_rows(gts=LOO), "ml-1m") == pytest.approx(1.0)


def test_the_report_writes_its_tables_from_exported_batch_files(tmp_path):
    """Through the command: the four tables, the sigma of the first five seeds and the
    conclusions as text."""
    rows = final_rows()
    for i, r in enumerate(rows):
        r |= {
            "batch": "m3-final-ml-1m", "validation_ndcg@10": repr(0.2 + 0.001 * (i % 5)),
            "test_ndcg@20": r["test_ndcg@10"], "test_hr@20": r["test_hr@10"],
            "test_tie_rate": "0.01", "truncated": "False", "gpu_hours": "0.02",
            "stop_reason": "patience",
        }  # fmt: skip
    rows[0] |= {"truncated": "True", "stop_reason": "max_epochs"}  # one of five SASRec-BCE runs
    trial = dict(rows[1], phase="tune", tag="t03", run_id="a-trial")  # not a final run
    path = tmp_path / "m3-final-ml-1m.csv"
    write_csv(path, [*rows, trial])
    failed = dict(rows[0], batch="more", run_id="sixth", seed="6", status="failed", truncated="",
                  gpu_hours="", stop_reason="")  # fmt: skip
    more = tmp_path / "more.csv"  # a later file with a failed run is read like any other
    write_csv(more, [failed])
    out = tmp_path / "analysis"
    assert confirm.report([more, path], out) == confirm.report([path, more], out)
    text = confirm.report([path, more], out)
    assert "H1a supported on 1 dataset, not supported on 0, pending on 0" in text
    assert "H1b supported on 1 dataset, not supported on 0, pending on 2" in text
    assert ["H1a", "ml-1m", SUPPORTED] in [line.split() for line in text.splitlines()]
    assert "sigma of ml-1m" in text
    assert cli_main(["analyze", str(path), str(more), "--out-dir", str(out)]) == 0

    def table(name):
        with (out / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    tests = table("tests")
    assert len(tests) == 72 + 54 + 32 + 12 - 44  # no rows for MovieLens-20M (D070)
    ni = next(t for t in tests if t["variant"] == "primary" and t["family"] == "F1-NI"
              and t["dataset"] == "ml-1m")  # fmt: skip
    assert (ni["a"], ni["b"], ni["n_a"], ni["status"]) == (A2, A5, "5", REJECTED)
    assert float(ni["relative"]) == pytest.approx(0.150 / 0.130 - 1)
    assert ni["supplementary_power"] == ""  # one-sided: no power function
    # every arm has the same validation values, so its two arms pool to the registered sigma
    for t in tests:
        if t["test"] in ("directional", "equivalence") and t["dataset"] == "ml-1m":
            assert float(t["supplementary_power"]) == pytest.approx(float(t["power"]))
    timed = next(t for t in tests if t["family"] == "F6" and t["dataset"] == "ml-1m"
                 and t["b"] == A1)  # fmt: skip
    assert float(timed["estimate"]) == pytest.approx(309 / 39) and timed["reading"] == "difference"
    assert (float(timed["median_a"]), float(timed["median_b"])) == (39.0, 309.0)
    assert ni["median_a"] == ""
    control = [t for t in tests if t["family"] == "F4" and t["dataset"] == "ml-1m"]
    assert {t["b"] for t in control} == {f"C1-{A2}", f"C1-{A5}"}
    arms = {(a["split"], a["shuffle"], a["arm"]): a for a in table("arms")}
    assert len(arms) == 12
    bce = arms["loo", "none", A1]
    # six runs, five tested; the failed one never met a limit and is not in the share
    assert (bce["runs"], bce["tested"], bce["truncated_share"]) == ("6", "5", "0.2")
    assert float(bce["test_ndcg@10_mean"]) == pytest.approx(0.1, rel=1e-6)
    assert float(bce["gpu_hours"]) == pytest.approx(0.1)
    times = table("times")
    assert len(times) == 20 and {t["flagged"] for t in times} == {"False"}
    assert all(float(t["target_ndcg@10"]) == pytest.approx(0.19) for t in times)
    assert {t["result"] for t in table("conclusions") if t["dataset"] == "steam"} == {
        PENDING, "pending: " + " or ".join(confirm.GAP_CLASSES),
    }  # fmt: skip
