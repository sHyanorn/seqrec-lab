"""The committed run summaries and bootstrap tables against the files they come from (D081).
The four analysis tables are checked in tests/test_confirm.py. The per-user ranks stay on the
volume, so the bootstrap's resampling cannot be redone here; its estimates and counts can."""

import csv
import shutil
from collections import Counter
from pathlib import Path

import pytest

from seqrec.data.stats import write_csv
from seqrec.runner.export import SUMMARIES, summarize

RESULTS = Path(__file__).resolve().parents[1] / "results"
BOOTSTRAPS = sorted((RESULTS / "analysis").glob("bootstrap-*.csv"))


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_the_run_summaries_follow_from_the_batch_files(tmp_path):
    """`summarize` on a copy of the batch files writes both summaries of results/runs and of
    results/laptop byte for byte, and finds no test-access problem. The laptop's batch files
    count as earlier exports for results/runs, as `seqrec export` gives them. The laptop's
    overview was written before D061 added the `shuffle` column, and no job writes it again;
    it holds no shuffled run, so it is compared without that column."""
    copies = {}
    for name in ("runs", "laptop"):
        copies[name] = tmp_path / name
        copies[name].mkdir()
        for path in (RESULTS / name).glob("*.csv"):
            if path.name not in SUMMARIES:
                shutil.copy(path, copies[name])
    assert summarize(copies["laptop"]) == []
    assert summarize(copies["runs"], [copies["laptop"]]) == []
    laptop = copies["laptop"] / "overview.csv"
    rows = read(laptop)
    assert {r.pop("shuffle") for r in rows} == {"none"}
    write_csv(laptop, rows)
    for name, copy in copies.items():
        for summary in SUMMARIES:
            written = (copy / summary).read_bytes()
            assert written == (RESULTS / name / summary).read_bytes(), f"{name}/{summary}"


@pytest.mark.parametrize("path", BOOTSTRAPS, ids=lambda p: p.name)
def test_each_bootstrap_table_agrees_with_the_tests_and_the_runs(path):
    """Each row's estimate is the primary estimate in tests.csv, up to the order of summation;
    `users` is the dataset's leave-one-out user count; `n_a` and `n_b` are the tested final
    runs of each arm on leave-one-out with the order kept, and the rows are the dataset's F1
    and F2 comparisons."""
    rows = read(path)
    dataset = path.stem.removeprefix("bootstrap-m3-final-")
    tests = {
        (t["family"], t["a"], t["b"]): t
        for t in read(RESULTS / "analysis" / "tests.csv")
        if t["variant"] == "primary" and t["dataset"] == dataset and t["family"] in ("F1", "F2")
    }
    users = {s["dataset"]: int(s["users"]) for s in read(RESULTS / "data" / "stats.csv")
             if s["split"] == "loo"}  # fmt: skip
    runs = Counter(
        r["arm"]
        for r in read(RESULTS / "runs" / f"m3-final-{dataset}.csv")
        if (r["phase"], r["split"], r["shuffle"], r["tag"], r["status"])
        == ("final", "loo", "none", "", "tested")
    )
    assert {r["dataset"] for r in rows} == {dataset}
    assert sorted((r["family"], r["a"], r["b"]) for r in rows) == sorted(tests)
    for r in rows:
        t = tests[r["family"], r["a"], r["b"]]
        key = (r["family"], r["a"], r["b"])
        assert float(r["estimate"]) == pytest.approx(float(t["estimate"]), rel=0, abs=1e-9), key
        assert int(r["users"]) == users[dataset], key
        assert (int(r["n_a"]), int(r["n_b"])) == (runs[r["a"]], runs[r["b"]]), key
        assert (int(r["n_a"]), int(r["n_b"])) == (int(t["n_a"]), int(t["n_b"])), key
        assert int(r["resamples"]) == 10_000, key


def test_every_studied_dataset_has_its_bootstrap_table():
    assert [p.name for p in BOOTSTRAPS] == [
        f"bootstrap-m3-final-{d}.csv" for d in ("ml-1m", "steam", "video-games")
    ]
