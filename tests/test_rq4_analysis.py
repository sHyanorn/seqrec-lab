"""`seqrec rq4 analyze` on the committed RQ4 files (D084)."""

import csv
import shutil
from pathlib import Path

import pytest

from seqrec.analysis import rq4
from seqrec.cli import main as cli_main
from seqrec.data.stats import write_csv

REPO = Path(__file__).resolve().parents[1]
RQ4 = REPO / "results" / "rq4"
RUNS = REPO / "results" / "runs"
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
    assert rq4.position(0.0201, 0.05) == "above"
    assert rq4.position(-0.05, -0.0201) == "below"
    assert rq4.position(-0.02, 0.02) == "within"
    assert rq4.position(0.02, 0.05) == "crosses"
    assert rq4.position(-0.03, 0.01) == "crosses"
    assert rq4.position(None, None) == "no interval"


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
