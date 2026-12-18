"""The committed run summaries and bootstrap tables against the files they come from (D081).
The four analysis tables are checked in tests/test_confirm.py. The per-user ranks stay on the
volume, so the bootstrap's resampling cannot be redone here; its estimates and counts can."""

import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import pytest

from seqrec.data.registry import FIRST_VOLUME_EXPORTS
from seqrec.data.stats import write_csv
from seqrec.runner.export import SUMMARIES, earlier_exports, read_batch_files, summarize

RESULTS = Path(__file__).resolve().parents[1] / "results"
BOOTSTRAPS = sorted((RESULTS / "analysis").glob("bootstrap-*.csv"))


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_the_run_summaries_follow_from_the_batch_files(tmp_path):
    """`summarize` on a copy of the batch files writes exactly the committed summaries of every
    directory of exports, byte for byte (tuning_best.csv only after tuning), and finds no
    test-access problem: results/laptop alone, the first volume's with the laptop's as earlier
    exports, RQ5's volume with both, and results/runs, once a batch of the volume in use is
    there, with all three, as `seqrec export` gives them. The laptop's overview was written
    before D061 added the `shuffle` column, and no job writes it again; it holds no shuffled
    run, so it is compared without that column."""
    names = ["laptop", "volume-g2f1edjgjj", RQ5_VOLUME] + ["runs"] * (RESULTS / "runs").is_dir()
    copies = {}
    for name in names:
        copies[name] = tmp_path / name
        copies[name].mkdir()
        for path in (RESULTS / name).glob("*.csv"):
            if path.name not in SUMMARIES:
                shutil.copy(path, copies[name])
    for i, name in enumerate(names):
        assert summarize(copies[name], [copies[n] for n in names[:i]]) == [], name
    laptop = copies["laptop"] / "overview.csv"
    rows = read(laptop)
    assert {r.pop("shuffle") for r in rows} == {"none"}
    write_csv(laptop, rows)
    for name, copy in copies.items():
        for summary in SUMMARIES:
            written, committed = copy / summary, RESULTS / name / summary
            assert written.exists() == committed.exists(), f"{name}/{summary}"
            if written.exists():
                assert written.read_bytes() == committed.read_bytes(), f"{name}/{summary}"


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
        for r in read(RESULTS / "volume-g2f1edjgjj" / f"m3-final-{dataset}.csv")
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


# SHA-256 of each file of the first volume's exports, LF line endings, as they were in
# results/runs at 53d2826 before they were set aside (D045 amendment of 2026-12-13).
FIRST_VOLUME_FILES = {
    "m2-anchor.csv": "94919aa1e4513b4cb85ceaeb370082f4dd69931458383c0d505b0ccb72270b43",
    "m2-gsasrec.csv": "e04bb697c23fd330f60c5572710b0c16bc6196189a1088b89c7147be1c7b6b3c",
    "m2-pilot.csv": "db4530d39577d925b0b812a6ca904917cea099a2194870b53ab242f7e035cd8a",
    "m3-final-ml-1m.csv": "c7ee617a9b5652fe06688551db4e224e5d2ccbc11424ffbc0959459edb7acdee",
    "m3-final-steam.csv": "ace1549d5fc3a556fc59bbe760f8896fb4fb3c3294d0571e69e269422a1d55f9",
    "m3-final-video-games.csv": "66371593482628607961fb277e08ed7252efadbf4fcdbf6a31c3934cfe6f76a7",
    "m3-tune-ml-1m.csv": "76dc69039bda791cce2124cdc6a1dde0cf7175868e8ae5e012000ba7d041e109",
    "m3-tune-steam.csv": "6e767bbfb1f06bc7c8b36a7732e38a75849e6fb58acdd8c2a74c8def7eeff57a",
    "m3-tune-video-games.csv": "1ca2db5d77ed49a130bf17eb4645e49a7dc984ab54ddbc5e6ba7874c773e8e87",
    "overview.csv": "b70bf76cd0d4770f4e2638fc013de73b6c7d185b36ffea9288ff87dfb1b580c6",
    "seeds-ml-1m.json": "7d7caef711c80305128ba732b42ee2fb950f7172aa66801de32dcfa496942520",
    "seeds-steam.json": "3e7f5b4d37e08f3fb34d9fcf2d26ded01c432f8b6cb7ab34b028e86d4257c3c6",
    "seeds-video-games.json": "5154f6a3c383c0462eb78ac569b1582f902963da329bfe648feb34c61013472e",
    "tuning_best.csv": "4d7a400b78f291adf389ad0ab255470dace8b3bb3b10dff8966e772ffca6fe95",
}


def test_the_first_volume_exports_are_set_aside_byte_for_byte():
    """The first volume's batch files, summaries and seed records moved whole and unchanged:
    a file left behind or edited on the way would change what its reads and results say."""
    directory = RESULTS.parent / FIRST_VOLUME_EXPORTS
    found = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in directory.iterdir()
    }
    assert found == FIRST_VOLUME_FILES


# RQ5's volume, 9wcg0a9w2z, deleted on 2026-12-15 (D089): its exports as they were in
# results/runs at 5b2f9c6 before they were set aside (D089 amendment of 2026-12-18).
RQ5_VOLUME = "volume-9wcg0a9w2z"
RQ5_VOLUME_FILES = {
    "overview.csv": "072169826edb450bb831940200a95ceaf425b3b264a39329e882f27ffd3cd1e7",
    "rq5-pilot.csv": "7622f9badf0778515bb57a7a53a3b5b1dc3f5e6ea6105a43f08b0027f295b022",
}


def test_the_exports_of_rq5s_volume_are_set_aside_byte_for_byte():
    """The volume of the next part starts with an empty results/runs, which holds the exports
    of the volume in use only (D045); RQ5's pilot and its overview moved unchanged."""
    directory = RESULTS / RQ5_VOLUME
    found = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in directory.iterdir()
    }
    assert found == RQ5_VOLUME_FILES


def test_no_run_of_rq5s_volume_is_among_the_exports_of_the_volume_in_use():
    if not (RESULTS / "runs").is_dir():
        return
    earlier = read_batch_files(RESULTS / RQ5_VOLUME)
    here = read_batch_files(RESULTS / "runs")
    assert not {r["batch"] for r in earlier} & {r["batch"] for r in here}
    for name in RQ5_VOLUME_FILES.keys() - set(SUMMARIES):
        assert not (RESULTS / "runs" / name).exists(), name


def test_no_run_of_the_first_volume_is_among_the_exports_of_the_volume_in_use():
    """A batch file of the first volume in results/runs would record test reads that the
    volume in use never made, and every job of the batch workflow would stop at its read
    check (D045)."""
    if not (RESULTS / "runs").is_dir():
        return
    first = read_batch_files(RESULTS.parent / FIRST_VOLUME_EXPORTS)
    here = read_batch_files(RESULTS / "runs")
    # Run ids hold no batch name: a run of a first-volume plan made again here keeps its id.
    assert not {r["batch"] for r in first} & {r["batch"] for r in here}
    # Every export writes its own summaries; the first test checks them against its batch files.
    for name in FIRST_VOLUME_FILES.keys() - set(SUMMARIES):
        assert not (RESULTS / "runs" / name).exists(), name


def test_the_first_volume_counts_as_an_earlier_export():
    """Its anchor reads still count toward the limit of METHODS 11.5, and a final run read
    there is not read again (D045)."""
    assert RESULTS.parent / FIRST_VOLUME_EXPORTS in earlier_exports(RESULTS)
    assert RESULTS / "laptop" in earlier_exports(RESULTS)
    assert RESULTS / RQ5_VOLUME in earlier_exports(RESULTS)
