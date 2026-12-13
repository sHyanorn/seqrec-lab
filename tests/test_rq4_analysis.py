"""`seqrec rq4 analyze` on the committed RQ4 files (D084)."""

import csv
import shutil
from pathlib import Path

import pytest
from scipy import stats

from seqrec.analysis import report, rq4
from seqrec.cli import main as cli_main
from seqrec.data.stats import write_csv
from seqrec.rq4 import hypothesis, latency, search

REPO = Path(__file__).resolve().parents[1]
RQ4 = REPO / "results" / "rq4"
RUNS = REPO / "results" / "volume-g2f1edjgjj"
INPUTS = ("runs.csv", "reproduction.csv", "latency.csv")


def analyze(rq4_dir: Path, out_dir: Path) -> int:
    return cli_main(["rq4", "analyze", "--rq4-dir", str(rq4_dir), "--runs-dir", str(RUNS),
                     "--out-dir", str(out_dir)])  # fmt: skip


def test_the_rq4_tables_follow_from_the_committed_measures(tmp_path):
    assert analyze(RQ4, tmp_path) == 0
    for name in rq4.TABLES:
        written = (tmp_path / f"{name}.csv").read_bytes()
        assert written == (RQ4 / f"{name}.csv").read_bytes(), name


def test_every_run_of_d084_counts():
    expected = rq4.expected_runs(RUNS)
    assert len(expected) == 84
    runs = {d: " ".join([str(n)] * 4) for d, n in (("ml-1m", 10), ("video-games", 6), ("steam", 5))}
    for x in rq4.read(RQ4 / "readings.csv"):
        assert (x["runs"], x["left_out"]) == (runs[x["dataset"]], ""), x
    assert sum(int(c["runs"]) for c in rq4.read(RQ4 / "checks.csv")) == 84


def test_each_reading_follows_from_where_its_intervals_lie():
    """Holds when an interval lies wholly beyond +-0.02; does not hold when all six lie
    within; not decided otherwise (D084)."""
    intervals = rq4.read(RQ4 / "intervals.csv")
    readings = rq4.read(RQ4 / "readings.csv")
    assert len(readings) == 6 and len(intervals) == 36
    for x in readings:
        key = (x["dataset"], x["index"], x["param"])
        where = [i["position"] for i in intervals if (i["dataset"], i["index"], i["param"]) == key]
        assert len(where) == 6
        if {"above", "below"} & set(where):
            assert x["reading"] == "holds", x
        elif set(where) == {"within"}:
            assert x["reading"] == "does not hold", x
        else:
            assert x["reading"] == "not decided", x


def test_where_an_interval_lies_against_the_margin():
    assert hypothesis.position(0.0201, 0.05) == "above"
    assert hypothesis.position(-0.05, -0.0201) == "below"
    assert hypothesis.position(-0.02, 0.02) == "within"
    assert hypothesis.position(0.02, 0.05) == "crosses"
    assert hypothesis.position(-0.05, -0.02) == "crosses"
    assert hypothesis.position(-0.03, 0.01) == "crosses"
    assert hypothesis.position(None, None) == "no interval"


def test_an_interval_that_touches_the_margin_decides_nothing():
    """D084 compares unrounded values: an end exactly at +-0.02 is not wholly beyond it."""
    within = [{"low": -0.01, "high": 0.01}] * 5
    assert hypothesis.reading([*within, {"low": 0.02, "high": 0.03}]) == hypothesis.NOT_DECIDED
    assert hypothesis.reading([*within, {"low": -0.03, "high": -0.02}]) == hypothesis.NOT_DECIDED
    assert hypothesis.reading([*within, {"low": -0.02, "high": 0.02}]) == hypothesis.DOES_NOT_HOLD
    assert hypothesis.reading([*within, {"low": 0.02 + 1e-12, "high": 0.03}]) == hypothesis.HOLDS
    assert hypothesis.reading([*within, {"low": None, "high": None}]) == hypothesis.NOT_DECIDED


ITEMS = {"ml-1m": 3416, "video-games": 25612, "steam": 11961}
NEAR = (0.900, 0.901, 0.902)
PRIMARY = {  # recall@10 of three runs per arm at both primary points
    "ml-1m": {"sasrec-bce": (0.900, 0.905, 0.920), "sasrec-ce": (0.96, 0.97, 0.98),
              "sasrec-ss": (0.96, 0.97, 0.98), "gsasrec": (0.96, 0.97, 0.98)},
    "video-games": {a: NEAR for a in hypothesis.ARMS},
    "steam": {"sasrec-bce": NEAR, "sasrec-ce": NEAR, "sasrec-ss": NEAR,
              "gsasrec": (0.80, 0.90, 1.00)},
}  # fmt: skip


def _row(d: str, arm: str, seed: int, kind: str, param: int, recall: float) -> dict:
    return {
        "run_id": f"{arm}-{d}-loo-s{seed}", "dataset": d, "arm": arm, "seed": str(seed),
        "dim": "64", "items": str(ITEMS[d]), "index": kind, "param": str(param),
        "primary": str(param == search.primary_point(kind, ITEMS[d])),
        "recall@10": repr(recall), "ndcg@10": "0.1", "short_list_share": "0.0", "users": "100",
        "exact_ndcg@10": "0.1", "score_gap": "0.0", "delta_ndcg@10": "-0.001",
    }  # fmt: skip


def _known_rows() -> list[dict]:
    """Every arm at both primary points with the values of PRIMARY; at efSearch 32 all arms
    alike, so a reading taken there would not hold."""
    rows = []
    for d, arms in PRIMARY.items():
        for arm, values in arms.items():
            for seed, v in enumerate(values, 1):
                rows += [_row(d, arm, seed, "hnsw", 16, v),
                         _row(d, arm, seed, "ivf", search.primary_point("ivf", ITEMS[d]), v),
                         _row(d, arm, seed, "hnsw", 32, NEAR[seed - 1])]  # fmt: skip
    return rows


def test_the_aggregation_and_the_readings_on_known_values():
    rows = _known_rows()
    good = {r["run_id"] for r in rows}
    key = ("ml-1m", "hnsw", 16, "sasrec-bce")
    (bce,) = [
        p for p in rq4.points(rows, good) if (p["dataset"], p["index"], p["param"], p["arm"]) == key
    ]
    assert (bce["runs"], bce["primary"]) == (3, True)
    assert bce["recall@10_mean"] == pytest.approx(0.908333333333, abs=1e-9)  # the mean, not 0.905
    assert bce["recall@10_sd"] == pytest.approx(0.010408329997, abs=1e-9)  # ddof 1
    assert (bce["delta_ndcg@10_mean"], bce["delta_ndcg@10_sd"]) == pytest.approx((-0.001, 0.0))
    intervals, readings = rq4.hypothesis(rows, good, {d: [] for d in ITEMS})
    reading = {(x["dataset"], x["index"]): (x["param"], x["reading"]) for x in readings}
    assert reading == {
        ("ml-1m", "hnsw"): (16, "holds"),
        ("ml-1m", "ivf"): (6, "holds"),
        ("video-games", "hnsw"): (16, "does not hold"),
        ("video-games", "ivf"): (16, "does not hold"),
        ("steam", "hnsw"): (16, "not decided"),
        ("steam", "ivf"): (11, "not decided"),
    }
    (first,) = [i for i in intervals if (i["dataset"], i["index"], i["arm_a"], i["arm_b"])
                == ("ml-1m", "hnsw", "sasrec-bce", "sasrec-ce")]  # fmt: skip
    a, b = PRIMARY["ml-1m"]["sasrec-bce"], PRIMARY["ml-1m"]["sasrec-ce"]
    ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert (first["n_a"], first["n_b"]) == (3, 3)
    assert first["difference"] == pytest.approx(0.908333333333 - 0.97, abs=1e-9)  # a minus b
    assert (first["low"], first["high"]) == pytest.approx((ci.low, ci.high), rel=1e-9)
    assert first["position"] == "below"


def test_the_latency_summaries_over_rounds_and_over_runs():
    head = {"run_id": "r", "index": "hnsw", "param": 16}
    raw = [
        head
        | {"round": i, "single_median_us": v, "single_p95_us": 2 * v, "batch_median_ms": v / 10}
        for i, v in enumerate((1.0, 6.0, 2.0))
    ]
    (one,) = latency.summarize(raw)
    assert (one["single_median_us"], one["single_median_spread"], one["rounds"]) == (2.0, 2.5, 3)
    assert (one["single_p95_us"], one["batch_median_ms"]) == (4.0, 0.2)
    rows = []
    for d in ITEMS:
        for kind in search.KINDS:
            for i, v in enumerate((10.0, 60.0, 20.0)):
                row = {
                    "run_id": f"{d}-{kind}-{i}",
                    "dataset": d,
                    "index": kind,
                    "dim": str(64 * (i + 1)),
                    "param": str(search.primary_point(kind, ITEMS[d])),
                }
                for m in latency.MEASURES:
                    row |= {m: str(v), f"{m.rsplit('_', 1)[0]}_spread": str(i / 10)}
                rows.append(row)
    summary = rq4.latency_summary(rows, {r["run_id"] for r in rows})
    assert len(summary) == len(ITEMS) * len(search.KINDS)
    for x in summary:
        assert (x["runs"], x["dim_min"], x["dim_max"]) == (3, 64, 192)
        assert (x["single_median_us_median"], x["single_median_us_min"]) == (20.0, 10.0)
        assert (x["single_median_us_max"], x["largest_spread"]) == (60.0, 0.2)


def test_the_report_reads_the_tables_seqrec_rq4_analyze_writes():
    assert report.RQ4_TABLES == rq4.TABLES


def test_the_rq4_text_follows_other_readings_and_left_out_runs():
    r = report.Results(REPO)
    changed = {
        ("ml-1m", "hnsw"): {"reading": "does not hold"},
        ("video-games", "ivf"): {"reading": "not decided"},
        ("steam", "ivf"): {"runs": "5 5 5 4", "left_out": "gsasrec-steam-loo-s5"},
    }
    r.rq4["readings"] = [x | changed.get((x["dataset"], x["index"]), {})
                         for x in r.rq4["readings"]]  # fmt: skip
    assert "Left out: gsasrec-steam-loo-s5." in report.rq4_checks(r)
    summary = report.rq4_summary(r)
    assert "does not hold for HNSW on MovieLens-1M" in summary, summary
    assert "is not decided for IVF-Flat on Video_Games" in summary, summary
    assert "holds in 4 of the six readings" in report.rq4_readme(r)


@pytest.mark.parametrize("fault", ["not reproduced", "flat ndcg", "score gap", "missing point"])
def test_a_run_that_fails_a_check_is_left_out_and_named(tmp_path, fault):
    for name in INPUTS:
        shutil.copy(RQ4 / name, tmp_path / name)
    run_id = "sasrec-bce-steam-loo-s3"
    rows = rq4.read(tmp_path / "runs.csv")
    reproduction = rq4.read(tmp_path / "reproduction.csv")
    (flat,) = [r for r in rows if (r["run_id"], r["index"]) == (run_id, "flat")]
    if fault == "not reproduced":
        (record,) = [r for r in reproduction if r["run_id"] == run_id]
        record["passed"] = "False"
    elif fault == "flat ndcg":
        flat["ndcg@10"] = repr(float(flat["exact_ndcg@10"]) + 2e-4)
    elif fault == "score gap":
        flat["score_gap"] = "2e-05"
    else:
        rows = [r for r in rows if (r["run_id"], r["index"], r["param"]) != (run_id, "hnsw", "64")]
    write_csv(tmp_path / "runs.csv", rows)
    write_csv(tmp_path / "reproduction.csv", reproduction)
    out = tmp_path / "out"
    assert analyze(tmp_path, out) == 0
    for x in rq4.read(out / "readings.csv"):
        if x["dataset"] == "steam":
            assert (x["runs"], x["left_out"]) == ("4 5 5 5", run_id), x
        else:
            assert x["left_out"] == "", x
    with (out / "latency_summary.csv").open(encoding="utf-8") as f:
        steam = [r for r in csv.DictReader(f) if r["dataset"] == "steam"]
    assert {r["runs"] for r in steam} == {"19"}


def test_a_primary_flag_against_d084_stops_the_analysis(tmp_path):
    for name in INPUTS:
        shutil.copy(RQ4 / name, tmp_path / name)
    rows = rq4.read(tmp_path / "runs.csv")
    (row,) = [
        r
        for r in rows
        if (r["run_id"], r["index"], r["param"]) == ("gsasrec-steam-loo-s1", "hnsw", "32")
    ]
    row["primary"] = "True"
    write_csv(tmp_path / "runs.csv", rows)
    with pytest.raises(ValueError, match="against the primary points of D084"):
        analyze(tmp_path, tmp_path / "out")
