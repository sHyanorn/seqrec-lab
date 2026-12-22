import csv
import gzip
import itertools
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import frame, random_frame

from seqrec.analysis import families
from seqrec.cli import main as cli_main
from seqrec.data import prepare as prepare_mod
from seqrec.data import readers
from seqrec.data import splits as splits_mod
from seqrec.data.invariants import (
    InvariantError,
    check_split,
    item_popularity,
    require_from_train,
)
from seqrec.data.preprocess import Log, build_log, kcore_mask, leave_one_out_interactions
from seqrec.data.registry import CORE_DATASETS, DATASETS
from seqrec.data.splits import Sequences, shuffle_eval_inputs, shuffle_order
from seqrec.data.stats import write_csv
from seqrec.data.store import build_splits


def test_build_log_sorts_stably_and_keeps_earliest_repeat():
    log = build_log(frame([("b", "x", 5), ("a", "y", 3), ("a", "x", 3), ("a", "y", 9)]))
    # user a: tie at ts 3 keeps file order (y before x); the repeat of y at ts 9 is dropped
    assert list(log.user_keys[log.user]) == ["a", "a", "b"]
    assert list(log.item_keys[log.item]) == ["y", "x", "x"]
    assert list(log.ts) == [3, 3, 5]


def test_kcore_peels_a_chain_until_stable():
    """With k = 2, user 0 has one item; removing it drops item 1 below k, then user 1, item 2,
    user 2 and item 3 in turn. A single pass on the raw counts removes only user 0's row."""
    user = np.array([0, 1, 1, 2, 2, 3, 3, 3, 4, 4])
    item = np.array([1, 1, 2, 2, 3, 3, 4, 5, 4, 5])
    assert list(kcore_mask(user, item, 2)) == [False] * 6 + [True] * 4


def test_leave_one_out_passes_invariants(toy_frame):
    splits, checks = build_splits(build_log(toy_frame), "loo")
    assert "loo: test input equals training sequence plus validation item" in checks
    full = splits.full
    assert len(splits.validation) == len(splits.test.unseal("check")) == full.n_users
    assert splits.train.seqs.lengths().sum() == len(full.items) - 2 * full.n_users


def test_leave_one_out_rows_are_those_the_whole_logs_5_core_keeps():
    """A peeled chain: user p has four interactions, and item x loses its fifth user with
    p. The split keeps the other rows, and the comparison with the log passes."""
    rows = [(f"u{u}", f"c{(u + j) % 12}", 10 * j + u % 10) for u in range(30) for j in range(8)]
    rows += [(f"u{u}", "x", 5 + u) for u in range(4)]
    rows += [("p", f"c{j}", 1 + j) for j in range(3)] + [("p", "x", 4)]
    log = build_log(frame(rows))
    splits, checks = build_splits(log, "loo")
    assert "loo: sequence lengths" in checks
    assert (splits.full.n_users, splits.full.n_items) == (30, 12)
    assert len(splits.full.items) == 30 * 8


def test_the_split_checks_keep_their_number():
    """`invariants_passed` in results/data/stats.csv is the count for each split (D049, D060)."""
    log = build_log(random_frame())
    loo, loo_checks = build_splits(log, "loo")
    assert len(loo_checks) == len(build_splits(log, "gts")[1]) == 34
    assert len(check_split(shuffle_order(loo, seed=1))) == 26


def test_global_temporal_split_handles_ties_and_new_users():
    rows = []
    for u in range(30):
        rows += [(f"u{u}", f"i{(u + j) % 12}", 10 * j) for j in range(8)]
    rows += [("late", "i1", 75), ("late", "i2", 80), ("late", "new-item", 90)]
    log = build_log(frame(rows))
    splits, checks = build_splits(log, "gts")
    cutoff = splits.meta["cutoff"]
    test = splits.test.unseal("check")
    assert (test.target_ts > cutoff).all()
    assert "gts: test targets after cutoff" in checks
    late = int(np.flatnonzero(log.user_keys == "late")[0])
    assert splits.full.indptr[late + 1] - 1 in test.target_pos  # user first seen after the cutoff
    assert splits.meta["test_oov_target_share"] > 0  # "new-item" is outside the vocabulary


def test_shuffled_splits_keep_contents_and_pass_invariants(toy_frame):
    splits, _ = build_splits(build_log(toy_frame), "loo")
    mixed = shuffle_order(splits, seed=3)
    assert np.array_equal(mixed.train.seqs.items, mixed.validation.inputs.items)
    assert not np.array_equal(mixed.train.seqs.items, splits.train.seqs.items)
    from seqrec.data.invariants import check_split

    assert check_split(mixed)
    test = splits.test.unseal("check")
    only_test = shuffle_eval_inputs(test, 3, len(splits.full.items))
    assert np.array_equal(np.sort(only_test.inputs.pos), np.sort(test.inputs.pos))


def test_shuffle_orders_each_sequence_by_the_keys_of_its_log_positions():
    """METHODS 3.3 on a hand-made case: two sequences, keys chosen by hand."""
    seqs = Sequences(
        indptr=np.array([0, 3, 5]),
        items=np.array([10, 11, 12, 20, 21]),
        ts=np.array([1, 2, 3, 7, 8]),
        pos=np.array([0, 1, 2, 5, 6]),
    )
    keys = np.array([0.9, 0.1, 0.5, 0.0, 0.0, 0.7, 0.2, 0.0])  # one per full-log position
    out = splits_mod._shuffle_rows(seqs, keys)
    assert out.indptr.tolist() == [0, 3, 5]
    assert out.items.tolist() == [11, 12, 10, 21, 20]
    assert out.pos.tolist() == [1, 2, 0, 6, 5]
    assert out.ts.tolist() == [2, 3, 1, 8, 7]


def test_shuffled_order_follows_one_key_per_log_position(toy_frame):
    """METHODS 3.3: keys come from a generator seeded by the run seed; training sequences and
    both evaluation inputs are ordered by them, so an input extends the training order by
    where its extra item falls. Targets do not move. The test-only shuffle draws other keys."""
    splits, _ = build_splits(build_log(toy_frame), "loo")
    mixed = shuffle_order(splits, seed=3)
    keys = np.random.default_rng([3, 0]).random(len(splits.full.items))

    def by_key(seqs, k):  # per sequence, in plain Python
        rows = [seqs.pos[a:b].tolist() for a, b in itertools.pairwise(seqs.indptr)]
        return [p for row in rows for p in sorted(row, key=lambda q: k[q])]

    test, mixed_test = splits.test.unseal("check"), mixed.test.unseal("check")
    for before, after in (
        (splits.train.seqs, mixed.train.seqs),
        (splits.validation.inputs, mixed.validation.inputs),
        (test.inputs, mixed_test.inputs),
    ):
        assert after.pos.tolist() == by_key(before, keys)
        assert np.array_equal(after.items, splits.full.items[after.pos])
    assert np.array_equal(mixed.validation.targets, splits.validation.targets)
    assert np.array_equal(mixed_test.targets, test.targets)
    first = slice(*mixed_test.inputs.indptr[:2])  # the first user's test input ...
    in_train = np.isin(mixed_test.inputs.pos[first], mixed.train.seqs.pos)
    assert (  # ... without its validation item, is that user's training sequence
        mixed_test.inputs.pos[first][in_train].tolist()
        == mixed.train.seqs.pos[slice(*mixed.train.seqs.indptr[:2])].tolist()
    )
    only_test = shuffle_eval_inputs(test, 3, len(splits.full.items))
    other_keys = np.random.default_rng([3, 1]).random(len(splits.full.items))
    assert only_test.inputs.pos.tolist() == by_key(test.inputs, other_keys)
    assert only_test.inputs.pos.tolist() != by_key(test.inputs, keys)


def test_popularity_only_from_training_split(toy_frame):
    splits, _ = build_splits(build_log(toy_frame), "loo")
    stat = item_popularity(splits.train)
    require_from_train(stat, splits.train)
    with pytest.raises(TypeError):
        item_popularity(splits.full)
    other, _ = build_splits(build_log(random_frame(seed=1)), "loo")
    with pytest.raises(InvariantError):
        require_from_train(stat, other.train)


def test_log_roundtrip(tmp_path, toy_frame):
    log = build_log(toy_frame)
    log.save(tmp_path / "log.npz")
    again = Log.load(tmp_path / "log.npz")
    assert again.fingerprint() == log.fingerprint()
    assert (
        leave_one_out_interactions(again).fingerprint()
        == leave_one_out_interactions(log).fingerprint()
    )


def _write_raw_files(root):
    rows = [(u, (u + j) % 10, 1_000_000 + 3600 * (u + j)) for u in range(1, 13) for j in range(8)]
    ml1m = root / "ml-1m" / "ml-1m.zip"
    ml1m.parent.mkdir(parents=True)
    with zipfile.ZipFile(ml1m, "w") as z:
        z.writestr("ml-1m/ratings.dat", "".join(f"{u}::{i}::4::{t}\n" for u, i, t in rows))
    ml20m = root / "ml-20m" / "ml-20m.zip"
    ml20m.parent.mkdir(parents=True)
    with zipfile.ZipFile(ml20m, "w") as z:
        body = "userId,movieId,rating,timestamp\n" + "".join(
            f"{u},{i},4.0,{t}\n" for u, i, t in rows
        )
        z.writestr("ml-20m/ratings.csv", body)
    steam = root / "steam" / "steam_reviews.json.gz"
    steam.parent.mkdir(parents=True)
    with gzip.open(steam, "wt", encoding="utf-8") as f:
        for u, i, t in rows:
            day = f"2017-01-{1 + (t // 3600) % 28:02d}"
            f.write(f"{{u'username': u'user {u}', u'product_id': u'{i}', u'date': u'{day}'}}\n")
        f.write("{u'username': u'no date', u'product_id': u'1'}\n")
    for name, file in (("video-games", "Video_Games"), ("toys-and-games", "Toys_and_Games")):
        amazon = root / name / f"{file}.csv.gz"
        amazon.parent.mkdir(parents=True)
        with gzip.open(amazon, "wt", encoding="utf-8") as f:
            f.write("user_id,parent_asin,rating,timestamp\n")
            f.writelines(f"U{u},B{i},5.0,{t * 1000}\n" for u, i, t in rows)


def test_readers_and_prepare_end_to_end(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    _write_raw_files(raw)
    df, info = readers.read_steam(raw / "steam" / "steam_reviews.json.gz", log=lambda _: None)
    assert info["rows_skipped"] == 1 and len(df) == 96

    def offline(spec, raw_dir, log):
        path = raw_dir / spec.name / spec.filename
        return {"dataset": spec.name, "url": spec.url, "file": spec.filename,
                "bytes": path.stat().st_size, "sha256": "test"}  # fmt: skip

    monkeypatch.setattr(prepare_mod, "download", offline)
    results = tmp_path / "results"
    prepare_mod.prepare(list(readers.READERS), tmp_path / "data", results, log=lambda _: None)
    with (results / "stats.csv").open() as f:
        stats = list(csv.DictReader(f))
    assert {r["dataset"] for r in stats} == set(readers.READERS)
    assert {r["split"] for r in stats} == {"log", "loo", "gts"}
    with (results / "published_comparison.csv").open() as f:
        assert list(csv.DictReader(f))


def test_prepare_says_what_it_dropped(tmp_path, monkeypatch):
    """D102: rows read, bad rows by reason, repeats, and users and items lost to the 5-core,
    against numbers known from how the file is made: 12 users with the same 8 items (12 x 8
    rows) survive; 3 users with one row each and their 3 items do not."""
    path = tmp_path / "data" / "raw" / "steam" / "steam_reviews.json.gz"
    path.parent.mkdir(parents=True)

    def line(user, item, date="2017-01-05"):
        return f"{{u'username': {user!r}, u'product_id': {item!r}, u'date': {date!r}}}\n"

    kept = [line(f"user {u}", f"game {i}") for u in range(12) for i in range(8)]
    lost = [line(f"once {u}", f"rare {u}") for u in range(3)]
    repeats = [line("user 0", "game 0", "2017-02-01")] * 4
    bad = [line("", "game 1")] * 2 + [line("user 1", None)] * 5 + [line("user 1", "game 1", "")]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines([*kept, *lost, *repeats, *bad, "{not a record\n"])

    def offline(spec, raw_dir, log):
        return {"dataset": spec.name, "url": spec.url, "file": spec.filename, "bytes": 1,
                "sha256": "test"}  # fmt: skip

    monkeypatch.setattr(prepare_mod, "download", offline)
    said = []
    prepare_mod.prepare(["steam"], tmp_path / "data", tmp_path / "results", log=said.append)
    said = [m.removeprefix("[data] steam: ") for m in said]
    for expected in (
        "112 rows read; skipped: malformed line 1, no user 2, no item 5, no time 1",
        "4 repeats of a user and an item removed, 3.6% of the rows; the earliest of each stays",
        "the 5-core of leave-one-out drops 3 of 15 users (20.0%), 3 of 11 items (27.3%) and "
        "3 of 99 interactions (3.0%)",
        "left: 12 users, 8 items, 96 interactions",
    ):
        assert expected in said
    with (tmp_path / "results" / "stats.csv").open() as f:
        assert next(csv.DictReader(f))["rows_skipped"] == "9"  # the recorded file is unchanged


def test_prepare_twice_with_different_datasets(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    _write_raw_files(raw)

    def offline(spec, raw_dir, log):
        return {"dataset": spec.name, "url": spec.url, "file": spec.filename, "bytes": 1,
                "sha256": "test"}  # fmt: skip

    monkeypatch.setattr(prepare_mod, "download", offline)
    results = tmp_path / "results"
    quiet = {"log": lambda _: None}
    prepare_mod.prepare(["ml-1m", "steam"], tmp_path / "data", results, **quiet)
    prepare_mod.prepare(["video-games"], tmp_path / "data", results, **quiet)
    with (results / "stats.csv").open() as f:
        assert {r["dataset"] for r in csv.DictReader(f)} == {"ml-1m", "steam", "video-games"}
    with (results / "published_comparison.csv").open() as f:
        assert {r["dataset"] for r in csv.DictReader(f)} >= {"ml-1m", "video-games"}


def test_download_adopts_placed_files_and_checks_pins(tmp_path):
    from dataclasses import replace

    from seqrec.data.download import download, sha256_file
    from seqrec.data.registry import DATASETS

    source = tmp_path / "remote.bin"
    source.write_bytes(b"payload" * 1000)
    spec = replace(DATASETS["ml-1m"], url=source.as_uri(), sha256=None)
    meta = download(spec, tmp_path / "raw", log=lambda _: None)
    assert meta["sha256"] == sha256_file(source)

    placed = tmp_path / "raw2" / spec.name / spec.filename
    placed.parent.mkdir(parents=True)
    placed.write_bytes(b"by hand")
    assert download(spec, tmp_path / "raw2", log=lambda _: None)["bytes"] == 7

    pinned = replace(spec, sha256="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        download(pinned, tmp_path / "raw3", log=lambda _: None)


def test_a_raw_file_downloaded_before_is_checked_against_its_pin(tmp_path):
    """README: every raw file is checked against a pinned SHA-256, so a file with its
    `source.json` from an earlier call is hashed again before it is used."""
    import json
    from dataclasses import replace

    from seqrec.data.download import download
    from seqrec.data.registry import DATASETS

    spec = replace(DATASETS["ml-1m"], url=(tmp_path / "absent").as_uri())
    raw = tmp_path / "raw" / spec.name
    raw.mkdir(parents=True)
    (raw / spec.filename).write_bytes(b"x" * 100)
    (raw / "source.json").write_text(json.dumps({"bytes": 100, "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="does not match the pinned value"):
        download(spec, tmp_path / "raw", log=lambda _: None)


def test_certificate_errors_fall_back_to_curl_then_to_instructions(tmp_path, monkeypatch):
    import ssl
    import subprocess
    import urllib.error
    from dataclasses import replace

    from seqrec.data import download as dl
    from seqrec.data.registry import DATASETS

    spec = replace(DATASETS["ml-1m"], sha256=None)

    def broken_chain(url, part, log):
        raise urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer"))

    monkeypatch.setattr(dl, "_fetch", broken_chain)
    monkeypatch.setattr(dl, "_fetch_with_curl", lambda url, part: part.write_bytes(b"zip"))
    assert dl.download(spec, tmp_path / "a", log=lambda _: None)["bytes"] == 3

    def curl_fails(url, part):
        raise subprocess.CalledProcessError(60, "curl")

    monkeypatch.setattr(dl, "_fetch_with_curl", curl_fails)
    with pytest.raises(RuntimeError, match="in a browser"):
        dl.download(spec, tmp_path / "b", log=lambda _: None)


RESULT_FILES = ("sources.csv", "stats.csv", "published_comparison.csv")


def _datasets_in_file_order(path):
    with path.open(encoding="utf-8") as f:
        return [name for name, _ in itertools.groupby(r["dataset"] for r in csv.DictReader(f))]


def test_result_files_do_not_depend_on_the_order_of_preparation(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    _write_raw_files(raw)

    def offline(spec, raw_dir, log):
        return {"dataset": spec.name, "url": spec.url, "file": spec.filename, "bytes": 1,
                "sha256": "test"}  # fmt: skip

    monkeypatch.setattr(prepare_mod, "download", offline)
    quiet = {"log": lambda _: None}
    names = list(DATASETS)
    forward, backward = tmp_path / "forward", tmp_path / "backward"
    prepare_mod.prepare(names, tmp_path / "data", forward, **quiet)
    for name in reversed(names):
        prepare_mod.prepare([name], tmp_path / "data", backward, **quiet)
    for file in RESULT_FILES:
        assert (backward / file).read_bytes() == (forward / file).read_bytes(), file
    for file in ("sources.csv", "stats.csv"):
        assert _datasets_in_file_order(backward / file) == names


def test_data_prepare_by_default_prepares_the_studied_datasets_only(monkeypatch):
    """MovieLens-20M left the study (D070), so the default skips its 199 MB download (D097)."""
    called = []
    monkeypatch.setattr(prepare_mod, "prepare", lambda names, *a: called.append(names))
    assert cli_main(["data", "prepare"]) == 0
    assert called == [[d for d in DATASETS if d in families.STUDIED]]


def test_committed_data_files_are_in_registry_order():
    """Every dataset `seqrec data prepare` prepares by default, and MovieLens-20M and RQ4's
    large catalogue once they have been prepared (D085), in registry order."""
    committed = Path(__file__).resolve().parents[1] / "results" / "data"
    for file in ("sources.csv", "stats.csv"):
        found = _datasets_in_file_order(committed / file)
        assert found == [d for d in DATASETS if d in CORE_DATASETS or d in found], file


def test_written_csv_matches_the_committed_bytes_on_any_platform(tmp_path):
    """Committed CSVs use LF; a rewrite of the same rows must not differ (data-unchanged)."""
    committed = Path(__file__).resolve().parents[1] / "results" / "data"
    for file in RESULT_FILES:
        with (committed / file).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        write_csv(tmp_path / file, rows)
        assert (tmp_path / file).read_bytes() == (committed / file).read_bytes(), file


def test_csv_files_are_checked_out_with_lf_on_every_platform():
    """Otherwise a checkout that converts line endings differs from what `write_csv` writes."""
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("not a git checkout")
    attr = subprocess.run(
        ["git", "check-attr", "eol", "--", "results/data/stats.csv"],
        cwd=root, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert attr.stdout.strip().endswith("eol: lf")
