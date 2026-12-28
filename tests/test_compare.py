"""`seqrec compare` on small files (D103)."""

import csv
import gzip
import json
import math
import re
import shutil
import time
import tracemalloc
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import frame as log_frame
from conftest import random_frame
from test_batches import train_split
from torch.profiler import ProfilerActivity, profile

from seqrec import models  # noqa: F401  registers the arms
from seqrec.cli import main as cli_main
from seqrec.data import own, splits, store
from seqrec.data.invariants import InvariantError, ItemCounts, check_split
from seqrec.data.own import BadFile, by_event, event_id, parse_time, read_own
from seqrec.data.preprocess import build_log, kcore_mask
from seqrec.data.registry import OWN
from seqrec.data.store import load_splits, log_path
from seqrec.eval.test_access import count_reads
from seqrec.models import baselines
from seqrec.runner import batch, compare
from seqrec.runner import run as run_mod
from seqrec.runner.config import Plan, RunConfig, load_plan
from seqrec.runner.export import export
from seqrec.runner.run import execute

REPO = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
DAY = 1_700_000_000  # 2023-11-14, in seconds


# Reading a file


def _read(tmp_path, text, **flags):
    path = tmp_path / "shop.csv"
    path.write_text(text, encoding="utf-8")
    return read_own(path, flags, tmp_path / "bad.csv")


def test_the_columns_are_found_by_their_usual_names_or_by_flags(tmp_path):
    body = "3,A,x,1700000000\n"
    for header in ("qty,Customer ID,SKU,order_date", "n,userId,movieId,timestamp"):
        df, info = _read(tmp_path, f"{header}\n{body}")
        assert (df["user"][0], df["item"][0]) == ("A", "x")
        assert list(info["columns"].values()) == header.split(",")[1:]
    df, _ = _read(tmp_path, f"n,who,what,when\n{body}", user="who", item="what", time="when")
    assert (df["user"][0], df["item"][0], df["ts"][0]) == ("A", "x", 1_700_000_000_000)


@pytest.mark.parametrize(
    "header, flags, found",
    [
        ("who,sku,time", {}, r"no single user column \(none\).*--user COLUMN.*who, sku, time"),
        ("user,asin,parent_asin,time", {}, r"no single item column \(asin, parent_asin\)"),
        ("user,sku,time", {"item": "product"}, "no single column 'product'.*--item"),
        ("user,sku,time", {"item": "user"}, "three columns"),
    ],
)
def test_a_column_that_is_missing_or_doubtful_is_asked_for(tmp_path, header, flags, found):
    with pytest.raises(BadFile, match=found):
        _read(tmp_path, f"{header}\n{'1,' * header.count(',')}1\n", **flags)


@pytest.mark.parametrize(
    "text, ms",
    [
        ("1700000000", DAY * 1000),
        ("1700000000.25", DAY * 1000 + 250),
        ("1700000000123", DAY * 1000 + 123),
        ("956703932", 956_703_932_000),  # nine digits: before 2001-09-09
        ("2023-11-14T22:13:20Z", DAY * 1000),
        ("2023-11-14 23:13:20+01:00", DAY * 1000),
        ("2023-11-14 22:13:20", DAY * 1000),
        ("2023-11-14", (DAY - 80_000) * 1000),
        # As BigQuery and others write it, with and without the blank (D118).
        ("2023-11-14 22:13:20 UTC", DAY * 1000),
        ("2023-11-14 22:13:20UTC", DAY * 1000),
        ("2023-11-14T22:13:20 GMT", DAY * 1000),
        ("2023-11-14 22:13:20.5 Z", DAY * 1000 + 500),
        ("2023-11-14 22:13:20.123999 UTC", DAY * 1000 + 123),  # cut, as recserve does
    ],
)
def test_times_in_seconds_milliseconds_and_iso_are_one_scale(text, ms):
    assert parse_time(text)[0] == ms


@pytest.mark.parametrize(
    "text",
    ["14/11/2023", "0", "-5", "nan", "soon", "", "1e20",
     "2023-11-14 22:13:20 CET", "2023-11-14 22:13:20+01:00 UTC", "2023-11-14 22:13:20 NOTUTC",
     # Calendar times written as numbers, of 8, 10, 12 and 14 digits.
     "20231114", "2021123118", "0112202118", "202112311805", "311220211805", "20211231180500"],
)  # fmt: skip
def test_a_time_in_no_known_notation_is_not_guessed(text):
    assert parse_time(text) is None


def test_a_time_later_than_tomorrow_is_none():
    now = time.time()
    for factor in (1, 1000):  # seconds and milliseconds
        assert parse_time(str(int((now + 80_000) * factor)))
        assert parse_time(str(int((now + 90_000) * factor))) is None
    assert parse_time("2999-01-01") is None


BAD = (
    'user,item,time,note\n1,a,1700000000,"two\nlines"\n'  # lines 2 and 3
    ",a,1700000000,\n"  # 4: no user
    "null,a,1700000000,\n"  # 5: no user
    "007,,1700000000,\n"  # 6: no item
    "007,b,,\n"  # 7: no time
    "007,b,31/12/2023,\n"  # 8: unusable
    "\n"  # 9: a blank line
    "007,b,1700000000,x,y\n"  # 10: five fields
    "7,b,1700000001,\n"  # 11
)


@pytest.mark.parametrize("packed", [False, True])
def test_every_bad_row_is_counted_and_named_by_its_line(tmp_path, packed):
    path = tmp_path / ("shop.csv.gz" if packed else "shop.csv")
    with (gzip.open if packed else open)(path, "wt", encoding="utf-8", newline="") as f:
        f.write(BAD)
    df, info = read_own(path, {}, tmp_path / "bad.csv")
    assert info["rows_read"] == 9 == len(df) + info["rows_skipped"]
    assert info["lines"] == {
        "no user": ["4", "5"], "no item": ["6"], "no time": ["7"], "unusable time": ["8"],
        "wrong number of columns": ["9", "10"],
    }  # fmt: skip
    with (tmp_path / "bad.csv").open(encoding="utf-8") as f:
        listed = list(csv.DictReader(f))
    assert [r["line"] for r in listed] == ["4", "5", "6", "7", "8", "9", "10"]
    assert listed[4] == {"line": "8", "reason": "unusable time", "value": "31/12/2023"}


def _titles(*titles):
    rows = "".join(f"1,{i},{DAY + i},{title}\n" for i, title in enumerate(titles))
    return f"user,item,time,title\n{rows}"


@pytest.mark.parametrize(
    "titles", [("t", '"open', "t", '"end', "t"), ("t", '"open', "t"), ("t", '"5" disc"', "t")]
)
def test_a_quote_that_is_not_doubled_stops_the_reading(tmp_path, titles):
    with pytest.raises(BadFile, match="begins on line 3 .*user, item and time columns only"):
        _read(tmp_path, _titles(*titles))


def test_rows_joined_by_a_stray_pair_of_quotes_are_counted(tmp_path):
    """The pair closes at a field's end, so the file is valid CSV; only the lines tell."""
    df, info = _read(tmp_path, _titles("t", '"open', "t", 'end"', "t"))
    assert list(df["item"]) == ["0", "1", "4"] and info["long"] == (1, 3)
    assert _read(tmp_path, _titles("t", '"a ""quoted"" title"'))[1]["long"] == (0, 0)


def test_a_field_too_long_for_a_csv_is_told_from_a_stray_quote(tmp_path):
    with pytest.raises(BadFile, match="^line 3 has a field of more than 131,072 characters"):
        _read(tmp_path, _titles("t", "x" * 140_000))
    with pytest.raises(BadFile, match="begins on line 3 .* quote in its text is not doubled"):
        _read(tmp_path, _titles("t", '"open', *["x" * 1000] * 140))


@pytest.mark.parametrize("mark", [",", ";", "\t", "|"])
def test_the_separator_is_found(tmp_path, mark):
    df, _ = _read(tmp_path, _titles("t").replace(",", mark))
    assert (df["user"][0], df["item"][0]) == ("1", "0")


def test_a_cut_gz_file_ends_with_a_message(tmp_path):
    path = tmp_path / "shop.csv.gz"
    whole = gzip.compress(_titles(*"abcdefghij" * 50).encode())
    half, damaged = len(whole) // 2, whole[:99] + bytes(50) + whole[149:]
    for part in (whole[:half], whole[:-4], damaged, b"user,item,time\n"):
        path.write_bytes(part)
        with pytest.raises(BadFile, match="cannot be read to its end .* export it again"):
            read_own(path, {}, tmp_path / "bad.csv")


def test_ids_stay_the_text_they_are_without_blanks_around_them(tmp_path):
    """The blanks go because recserve's split drops them too (D118)."""
    rows = [("007", "1e5"), ("7", "1.0"), (" 7 ", "A,1 "), ("Ünal", '"q"')]
    path = tmp_path / "shop.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("user", "item", "time"), *((u, i, DAY) for u, i in rows)])
    df, _ = read_own(path, {}, tmp_path / "bad.csv")
    assert list(zip(df["user"], df["item"], strict=True)) == [
        *rows[:2], ("7", "A,1"), rows[3]]  # fmt: skip


@pytest.mark.parametrize("row, role", [("1.23457E+11,a", "user"), ("7,4,01235E+12", "item")])
def test_an_id_that_a_spreadsheet_rounded_is_refused(tmp_path, row, role):
    """As by recserve's split: different ids have become one (D118)."""
    user, item = row.split(",", 1)
    with pytest.raises(BadFile, match=rf"line 3: the {role} .* a spreadsheet has rounded"):
        _read(tmp_path, f'user,item,time\n1,a,{DAY}\n{user},"{item}",{DAY}\n')


def test_a_time_zone_by_name_is_refused_with_what_to_write(tmp_path):
    zones = ["CET", "America/New_York", "[Europe/Paris]", "utc"]
    rows = "".join(f"1,a,2023-11-14 22:13:20 {z}\n" for z in zones)
    says = r"a time zone's name \(write its offset, as 18:05:00\+01:00, or UTC\) 4; .*line 2: .*CET"
    with pytest.raises(BadFile, match=says):
        _read(tmp_path, f"user,item,time\n{rows}")
    df, info = _read(tmp_path, f"user,item,time\n{rows}1,b,{DAY}\n1,c,2023-11-14 10:13:20 PM\n")
    assert len(df) == 1 and info["skipped"].pop(own.UNUSABLE) == 1
    assert info["skipped"] == {own.ZONE: 4}


def test_the_reading_agrees_with_recserves_split(tmp_path):
    """What its split takes for no id, and a column that it finds (D118)."""
    df, info = _read(tmp_path, f"Shopper ID,sku,ts\n\\N,a,{DAY}\n7,a,{DAY}\n")
    assert list(df["user"]) == ["7"] and info["skipped"] == {"no user": 1}


def test_rows_before_since_are_counted_apart_from_bad_ones(tmp_path):
    path = tmp_path / "shop.csv"
    path.write_text(f"user,item,time\n1,a,{DAY}\n1,b,{DAY + 5}\n", encoding="utf-8")
    df, info = read_own(path, {}, tmp_path / "bad.csv", since=(DAY + 1) * 1000)
    assert list(df["item"]) == ["b"] and info["skipped"] == {"before --since": 1}
    assert (tmp_path / "bad.csv").read_text().count("\n") == 1  # the header alone
    midnight = parse_time("2023-11-15")[0]  # the day itself is read, from its first moment
    path.write_text("user,item,time\n1,a,2023-11-14T23:59:59Z\n1,b,2023-11-15T00:00:00Z\n")
    assert list(read_own(path, {}, tmp_path / "bad.csv", since=midnight)[0]["item"]) == ["b"]


def test_a_file_with_no_usable_row_says_what_a_time_may_look_like(tmp_path):
    with pytest.raises(BadFile, match=r"unusable time 1; times are read as .* line 2: '1/2/2024'"):
        _read(tmp_path, "user,item,time\n1,a,1/2/2024\n")
    path = tmp_path / "latin.csv"
    path.write_bytes("user,item,time\nJosé,a,1700000000\n".encode("latin-1"))
    with pytest.raises(BadFile, match="not UTF-8"):
        read_own(path, {}, tmp_path / "bad.csv")


def test_parquet_without_pyarrow_names_the_command_that_brings_it(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pyarrow.parquet", None)
    path = tmp_path / "shop.parquet"
    path.write_bytes(b"")
    with pytest.raises(BadFile, match=r"uv run --with pyarrow seqrec compare .*shop\.parquet"):
        read_own(path, {}, tmp_path / "bad.csv")


def test_a_parquet_file_gives_the_rows_of_the_same_csv(tmp_path):
    """Integer ids, a missing one and timestamps as Parquet stores them. CI runs this test with
    pyarrow in a step of its own, since the study's environment does not hold it."""
    pa = pytest.importorskip("pyarrow")
    import datetime as dt

    import pyarrow.parquet as pq

    times = [dt.datetime(2023, 11, 14, 22, 13, 20, tzinfo=dt.UTC)] * 3
    table = pa.table({"user_id": pa.array([7, None, 8]), "item": ["a", "b", "c"], "time": times})
    pq.write_table(table, tmp_path / "shop.parquet")
    df, info = read_own(tmp_path / "shop.parquet", {}, tmp_path / "bad.csv")
    same, _ = _read(tmp_path, f"user_id,item,time\n7,a,{DAY}\n,b,{DAY}\n8,c,{DAY}\n")
    assert df.equals(same) and info["lines"] == {"no user": ["2"]}
    whole = (tmp_path / "shop.parquet").read_bytes()
    (tmp_path / "shop.parquet").write_bytes(whole[: len(whole) // 2])
    with pytest.raises(BadFile, match="cannot be read to its end"):
        read_own(tmp_path / "shop.parquet", {}, tmp_path / "bad.csv")


def test_the_line_that_takes_returns_out_of_a_parquet_file_runs(tmp_path, monkeypatch):
    """As it is printed. The other rows stay with their ids, though one has no user, which makes
    pandas read whole numbers as 7.0, and one has no quantity."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    monkeypatch.chdir(tmp_path)
    rows = {"user_id": [7, None, 8, 9, 7], "item": list("abcde"), "time": [DAY] * 5}
    rows |= {"Quantity": [2, 1, -3, None, -1]}
    pq.write_table(pa.table(rows), "shop.parquet")
    _, info = read_own(Path("shop.parquet"), {}, tmp_path / "bad.csv")
    (said,) = own.returns(Path("shop.parquet"), info)
    assert said.startswith("WARNING: 2 rows have a Quantity below 0.")
    exec(said.split("for example with pandas: ")[1], {"pd": pd})
    df, info = read_own(Path("kept.parquet"), {}, tmp_path / "bad.csv")
    assert list(zip(df["user"], df["item"], strict=True)) == [("7", "a"), ("9", "d")]
    assert info["rows_read"] == 3 and not own.returns(Path("kept.parquet"), info)


# The command


def _shop(path, frame=None, **extra):
    """The rows of `random_frame` as a shop's file, in seconds after DAY."""
    frame = random_frame(**extra) if frame is None else frame
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(
            [("customer_id", "sku", "ordered", "timestamp")]
            + [(u, i, 1, DAY + t) for u, i, t in
               zip(frame["user"], frame["item"], frame["ts"], strict=True)]
        )  # fmt: skip
    return frame


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    load_splits.cache_clear()
    yield _shop(tmp_path / "secret-shop.csv")
    load_splits.cache_clear()


def _compare(*args):
    return cli_main(["compare", "secret-shop.csv", "--max-epochs", "2", *args])


RUNS = Path("own/secret-shop/runs/compare")
AHEAD = "it was ahead on validation, the order before each customer's last. "


def _histories(frame, k=5):
    """Every user's items with their times, oldest first, counted without the package: the
    earliest of repeated pairs, equal times by event id, and a k-core."""

    def place(row):
        user, item, ts = row
        return user, ts, event_id(user, item, (DAY + ts) * 1000)

    seqs = {}
    for user, item, ts in sorted(zip(frame["user"], frame["item"], frame["ts"].tolist(),
                                     strict=True), key=place):  # fmt: skip
        seqs.setdefault(user, {}).setdefault(item, ts)
    while True:
        count = Counter(i for s in seqs.values() for i in s)
        kept = {u: {i: ts for i, ts in s.items() if count[i] >= k} for u, s in seqs.items()}
        kept = {u: s for u, s in kept.items() if len(s) >= k}
        if kept == seqs:
            return seqs
        seqs = kept


def _questions(frame, k=5):
    """The rows of each user that are trained on, and for validation and test the history and
    the item asked for, of the users with three orders or more in the 5-core."""
    five, seqs = _histories(frame), _histories(frame, k)
    trained, asked = {u: list(s) for u, s in seqs.items()}, ({}, {})
    for user, s in five.items():
        times = sorted(set(s.values()))
        for ts, questions in zip(times[-2:], asked, strict=len(times) > 1):
            if len(times) >= 3:
                target = next(i for i, t in s.items() if t == ts)
                questions[user] = [i for i, t in seqs[user].items() if t < ts], target
        if len(times) >= 3:
            trained[user] = asked[0][user][0]
    return trained, *asked


def _by_hand(frame, k=5, count_all=False):
    """MostPop's NDCG@10 on the validation and test items, counted without the package:
    popularity over the training rows, the items of the 5-core as candidates, and ties against
    the target."""
    trained, *asked = _questions(frame, k)
    counted = _histories(frame, k) if count_all else trained
    popularity = Counter(i for s in counted.values() for i in s)
    catalogue = {i for s in _histories(frame).values() for i in s}

    def ndcg(questions):
        total = 0.0
        for history, target in questions.values():
            rank = 1 + sum(popularity[i] >= popularity[target]
                           for i in catalogue - set(history) - {target})  # fmt: skip
            total += 1 / math.log2(rank + 1) if rank <= 10 else 0
        return total / len(questions)

    return ndcg(asked[0]), ndcg(asked[1])


def _run(arm, end="s1*"):
    (path,) = RUNS.glob(f"{arm}-own-orders5-{end}")
    return path


def _scores(arm):
    """Of the run that read test data."""
    run = _run(arm, "s1*/test.json").parent
    summary, test = (json.loads((run / n).read_text()) for n in ("summary.json", "test.json"))
    return summary["validation"]["ndcg@10"], test["test"]["ndcg@10"]


def test_mostpop_agrees_with_an_independent_count(shop):
    assert _compare("--arms", "mostpop") == 0
    assert _scores("mostpop") == pytest.approx(_by_hand(shop), abs=1e-12)


def test_popularity_counted_over_all_rows_would_be_noticed(shop, monkeypatch):
    """The leak that raises MostPop: validation and test items among the counted rows."""
    counted = baselines.item_popularity

    def over_all_rows(train):
        full = load_splits(Path("own/secret-shop/data"), OWN, "orders5")[0].full
        return ItemCounts(np.bincount(full.items), counted(train).source)

    monkeypatch.setattr(baselines, "item_popularity", over_all_rows)
    assert _compare("--arms", "mostpop") == 0
    assert _scores("mostpop") == pytest.approx(_by_hand(shop, count_all=True), abs=1e-12)
    assert _scores("mostpop") != pytest.approx(_by_hand(shop), abs=1e-4)


def test_a_test_item_among_the_training_rows_stops_the_command(shop, monkeypatch):
    split = store.last_orders_out

    def leaking(*args):
        found = split(*args)
        full = found.full
        owner = np.repeat(np.arange(full.n_users), full.lengths())
        rows = splits.select(full, owner, np.ones(len(owner), dtype=bool), full.n_users)
        return replace(found, train=splits.TrainSplit(full.n_items, rows))

    monkeypatch.setattr(store, "last_orders_out", leaking)
    with pytest.raises(InvariantError, match="train: no evaluation targets"):
        _compare()
    assert not RUNS.exists()


@pytest.fixture
def one_thread():
    """With more, two runs of one configuration differ by about 1e-7 in the weights of SASRec-BCE
    and -SS, whose gradients are summed over repeated items in no fixed order (D106)."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_with_a_time_for_each_row_the_command_is_the_studys_leave_one_out(
    shop, tmp_path, one_thread
):
    """The study's split and trainer on the same rows, with the settings of the plan that the
    command wrote: the same arrays, bit by bit the same weights, and the same scores."""
    apart = shop.assign(ts=shop["row"])
    _shop(Path("secret-shop.csv"), apart)
    assert _compare("--arms", "sasrec-bce") == 0
    log = build_log(apart.assign(ts=(DAY + apart["ts"]) * 1000))
    log.save(log_path(tmp_path / "data", "ml-1m"))
    study, own = (store.build_splits(log, kind)[0] for kind in ("loo", "orders5"))
    for a, b in ((own.train.seqs, study.train.seqs), (own.full, study.full)):
        assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("indptr", "items", "ts"))
    for a, b in ((own.validation, study.validation),
                 (own.test.unseal("check"), study.test.unseal("check"))):  # fmt: skip
        assert a.n_items == b.n_items
        assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("targets", "target_pos"))
        assert all(np.array_equal(getattr(a.inputs, k), getattr(b.inputs, k))
                   for k in ("indptr", "items", "ts", "pos"))  # fmt: skip
    (ours,) = load_plan(Path("own/secret-shop/plan.toml")).runs
    theirs = replace(ours, dataset="ml-1m", split="loo")
    execute(theirs, tmp_path / "runs", tmp_path / "data", CPU, log=lambda _: None)
    run_mod.test_run(theirs, tmp_path / "runs", tmp_path / "data", CPU, log=lambda _: None)
    dirs = RUNS / ours.run_id, run_mod.run_dir_of(theirs, tmp_path / "runs")
    weights = [torch.load(d / "best.pt", weights_only=True)["net"] for d in dirs]
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(w, weights[1][name]) for name, w in weights[0].items())
    for name, key in (("summary.json", "validation"), ("test.json", "test"),
                      ("manifest.json", "train_fingerprint")):  # fmt: skip
        assert len({json.dumps(json.loads((d / name).read_text())[key]) for d in dirs}) == 1


def _orders(seed=0):
    """Rows whose users buy several items at one time. Ten users have two orders only, thirty
    have a short history, and two dozen items are bought by three users each, with an order."""
    many, rng = random_frame(seed=seed), np.random.default_rng(seed)
    many = many.assign(ts=many["ts"] // np.where(many["user"] < "u010", 501, 200))
    rare = [many.sample(3, random_state=seed + n).assign(item=f"rare{n:02d}") for n in range(24)]
    rare = [x.drop_duplicates("user") for x in rare]
    few = random_frame(seed=seed + 1, users=30, items=60, per_user=(1, 5))
    few = few.assign(user="few" + few["user"], ts=few["ts"] // 400)
    rows = pd.concat([many, *rare, few], ignore_index=True)
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    return rows.assign(row=np.arange(len(rows)))


def test_the_order_of_the_file_changes_nothing(shop):
    found = {}
    for name, frame in (("one", _orders()), ("other", _orders()[::-1])):
        _shop(Path(f"{name}.csv"), frame)
        flags = ["--arms", "sasrec-ce", "mostpop", "--max-epochs", "2"]
        assert cli_main(["compare", f"{name}.csv", *flags]) == 0
        tests = [json.loads(p.read_text())["test"] for p in
                 sorted(Path("own", name).glob("runs/compare/*/test.json"))]  # fmt: skip
        text = Path("own", name, "result.md").read_text().split("|")[0]
        found[name] = tests, text.replace(f"{name}.csv", "")
    assert len(found["one"][0]) == 2 and found["one"] == found["other"]


@pytest.mark.parametrize("core", [5, 2])
def test_the_questions_are_those_of_the_last_two_orders(shop, core):
    frame = _orders()
    _shop(Path("secret-shop.csv"), frame)
    assert _compare("--arms", "mostpop", "--core", str(core)) == 0
    found, _ = load_splits(Path("own/secret-shop/data"), OWN, f"orders{core}")
    trained, *asked = _questions(frame, core)
    five, all_items = ({i for s in _histories(frame, k).values() for i in s} for k in (5, core))
    names = ["", *sorted(five), *sorted(all_items - five)]
    rows = [[names[i] for i in found.train.seqs.row(n)] for n in range(len(found.train.seqs))]
    assert rows == [trained[u] for u in sorted(trained)]
    for split, questions in zip((found.validation, found.test.unseal("check")), asked, strict=True):
        got = [([names[i] for i in split.inputs.row(n)], names[t])
               for n, t in enumerate(split.targets)]  # fmt: skip
        assert got == [questions[u] for u in sorted(questions)]
        assert split.n_items == len(five)
    (path,) = RUNS.glob(f"mostpop-own-orders{core}-s1")
    summary, test = (json.loads((path / n).read_text()) for n in ("summary.json", "test.json"))
    got = summary["validation"]["ndcg@10"], test["test"]["ndcg@10"]
    assert got == pytest.approx(_by_hand(frame, core), abs=1e-12)
    lines = Path("own/secret-shop/result.md").read_text().splitlines()
    (said,) = [x for x in lines if x.startswith("The question is")]
    assert f" {len(asked[0])} of {len(trained)} users have the three orders" in said
    assert 0 < len(asked[0]) < len(trained) and ("those of the 5-core" in said) is (core == 2)


def test_both_cores_ask_the_same_questions(shop):
    log = build_log(by_event(_orders()))
    five, two = (store.build_splits(log, kind)[0] for kind in ("orders5", "orders2"))
    assert two.n_items > five.n_items and len(two.train.seqs) > len(five.train.seqs)
    keep = [np.unique(log.user[kcore_mask(log.user, log.item, k)]) for k in (5, 2)]
    for phase in ("validation", "test"):
        a, b = (getattr(s, phase) for s in (five, two))
        a, b = (x.unseal("check") if phase == "test" else x for x in (a, b))
        users = [k[np.searchsorted(s.full.indptr, x.target_pos, side="right") - 1]
                 for k, s, x in zip(keep, (five, two), (a, b), strict=True)]  # fmt: skip
        assert np.array_equal(*users) and np.array_equal(a.target_ts, b.target_ts)
        assert np.array_equal(a.targets, b.targets) and a.n_items == b.n_items == five.n_items
        # The histories differ by items that the 5-core lacks, and by nothing else.
        assert [x[x <= five.n_items].tolist() for x in map(b.inputs.row, range(len(b)))] == [
            a.inputs.row(n).tolist() for n in range(len(a))
        ]
        assert (b.inputs.items > five.n_items).any()


@pytest.mark.parametrize(
    "fault, check",
    [
        ("later target", "validation: the first asked row"),
        ("items of the order in the input", "validation: inputs are all rows from before"),
        ("short histories left out", "train: every row from before"),
        ("other candidates", "validation: the first asked row"),
    ],
)
def test_a_split_by_orders_with_a_fault_is_refused(fault, check):
    log = build_log(by_event(_orders()))
    good = store.build_splits(log, "orders2")[0]
    v, full = good.validation, good.full
    owner = np.repeat(np.arange(full.n_users), full.lengths())
    user = owner[v.target_pos]
    if fault == "later target":
        bad = replace(good, validation=replace(v, target_pos=v.target_pos + 1))
    elif fault == "other candidates":
        bad = replace(good, validation=replace(v, n_items=full.n_items))
    elif fault == "short histories left out":
        kept = np.isin(owner, user) & np.isin(np.arange(len(owner)), good.train.seqs.pos)
        rows = splits.select(full, owner, kept, full.n_users)
        bad = replace(good, train=splits.TrainSplit(full.n_items, rows))
    else:
        dense = np.zeros(full.n_users, dtype=np.int64)
        dense[user] = np.arange(len(user))
        end = np.zeros(full.n_users, dtype=np.int64)
        end[user] = v.target_pos  # rows of the order that come before the target in the log
        inputs = splits.select(full, dense[owner], np.arange(len(owner)) < end[owner], len(user))
        assert len(inputs.items) > len(v.inputs.items)
        bad = replace(good, validation=replace(v, inputs=inputs))
    with pytest.raises(InvariantError, match=check):
        check_split(bad, log, 5)


def test_a_file_without_three_orders_of_a_user_is_refused(shop, capsys):
    _shop(Path("secret-shop.csv"), shop.assign(ts=shop["ts"] % 2))
    assert _compare("--arms", "mostpop") == 1
    assert "no user has three orders" in capsys.readouterr().err


def test_the_command_reads_test_data_once_and_goes_on_where_it_stopped(shop, capsys):
    arms = ("--arms", "sasrec-bce", "mostpop")
    assert _compare(*arms, "--validation-only") == 0
    assert "no interval is given" in capsys.readouterr().out
    assert not list(RUNS.glob("*/test_access.jsonl"))
    assert _compare(*arms) == 0
    assert "0 of 2 runs pending" in capsys.readouterr().out
    first = Path("own/secret-shop/result.md").read_text()
    assert _compare(*arms) == 0  # nothing left to do
    assert Path("own/secret-shop/result.md").read_text() == first
    assert _compare(*arms, "--seeds", "1", "2") == 0
    assert "1 of 3 runs pending" in capsys.readouterr().out
    logs = list(RUNS.glob("*/test_access.jsonl"))
    assert len(logs) == 3 and all(count_reads(p)["final"] == 1 for p in logs)


def test_a_stop_while_test_data_are_read_costs_the_same_command_nothing(shop, monkeypatch):
    """The study's runs keep their one read: tests/test_runner.py."""

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(run_mod, "_save_ranks", stop)
        with pytest.raises(KeyboardInterrupt):
            _compare("--arms", "mostpop")
    assert _compare("--arms", "mostpop") == 0
    assert _scores("mostpop") == pytest.approx(_by_hand(shop), abs=1e-12)
    reads = count_reads(RUNS / "mostpop-own-orders5-s1" / "test_access.jsonl")
    assert (reads["final"], reads["completed"]) == (2, 1)


def test_a_stop_while_the_log_is_written_leaves_no_broken_log(shop, monkeypatch):
    def half(path, **arrays):
        Path(path).write_bytes(b"PK half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(np, "savez_compressed", half)
        with pytest.raises(KeyboardInterrupt):
            _compare("--arms", "mostpop")
    assert _compare("--arms", "mostpop") == 0


def test_rows_joined_by_a_stray_pair_of_quotes_are_said(shop, capsys):
    lines = Path("secret-shop.csv").read_text().splitlines()
    notes = {0: "note", 5: '"open', 7: 'end"'}
    text = "".join(f"{x},{notes.get(n, 't')}\n" for n, x in enumerate(lines))
    Path("secret-shop.csv").write_text(text)
    assert _compare("--arms", "mostpop", "--validation-only") == 0
    said = "ows that span several lines: 1, with 3 lines in all"
    assert said in capsys.readouterr().out
    assert said in Path("own/secret-shop/result.md").read_text()


def test_inputs_hold_the_longest_history_before_the_test_order(shop):
    assert _compare("--arms", "sasrec-bce", "bm25", "--validation-only") == 0
    longest = max(len(history) for history, _ in _questions(shop)[2].values())
    assert [r.max_len for r in load_plan(Path("own/secret-shop/plan.toml")).runs] == [longest] * 2


def test_bm25_reads_whole_histories(shop):
    """Of up to 70 items, where the losses read 50."""
    _shop(Path("secret-shop.csv"), random_frame(users=80, items=90, per_user=(40, 71)))
    assert _compare("--arms", "bm25", "--validation-only") == 0
    (run,) = load_plan(Path("own/secret-shop/plan.toml")).runs
    split = load_splits(Path("own/secret-shop/data"), OWN, "orders5")[0]
    assert run.max_len == split.meta["longest_input"] > 60


def test_each_loss_keeps_its_own_best_settings_and_only_those_reach_test_data(shop, capsys):
    arms = ("--arms", "sasrec-bce", "sasrec-ss", "mostpop")
    assert _compare(*arms, "--validation-only") == 0
    assert _compare(*arms, "--settings", "all", "--validation-only") == 0
    assert "4 of 6 runs pending" in capsys.readouterr().out  # those of the plain command stay
    wanted = {"sasrec-bce": (0.1, 0.3, 0.2), "sasrec-ss": (0.25, 0.15, None)}  # None: diverged
    for arm, scores in wanted.items():
        for dataset, score in zip(("ml-1m", "steam", "video-games"), scores, strict=True):
            path = _run(arm, f"s1-{dataset}") / "summary.json"
            summary = json.loads(path.read_text())
            summary["validation"]["ndcg@10"] = score
            summary["status"] = "trained" if score else "diverged"
            summary["truncated"] = False
            path.write_text(json.dumps(summary))
    assert _compare(*arms, "--settings", "all", "--seeds", "1", "2") == 0
    kept = {f"{run}-own-orders5-{seed}-{dataset}" for seed in ("s1", "s2")
            for run, dataset in (("sasrec-bce", "steam"), ("sasrec-ss", "ml-1m"))}  # fmt: skip
    assert {p.parent.name for p in RUNS.glob("*/test.json")} == kept | {"mostpop-own-orders5-s1"}
    assert {p.name for p in RUNS.glob("*-s2-*")} == {x for x in kept if "-s2-" in x}
    text = Path("own/secret-shop/result.md").read_text()
    assert "| SASRec-BCE | Steam | 2 |" in text and "| SASRec-SS | MovieLens-1M | 2 |" in text
    assert "| SASRec-BCE | 0.1000 | 0.3000 | 0.2000 |" in text
    assert "| SASRec-SS | 0.2500 | 0.1500 | diverged |" in text
    assert "`--settings all`" not in text


def test_a_score_that_did_not_decide_says_that_its_run_stopped_at_a_limit(shop):
    flags = ("--arms", "sasrec-bce", "--settings", "all", "--validation-only")
    assert _compare(*flags) == 0
    for stopped in (True, False):
        for dataset, score in (("ml-1m", 0.1), ("steam", 0.3), ("video-games", 0.2)):
            path = _run("sasrec-bce", f"s1-{dataset}") / "summary.json"
            summary = json.loads(path.read_text()) | {"best_epoch": 78, "epochs": 80}
            summary["validation"]["ndcg@10"] = score
            summary["truncated"] = stopped and dataset == "ml-1m"  # settings that are not kept
            path.write_text(json.dumps(summary))
        assert _compare(*flags) == 0
        text = Path("own/secret-shop/result.md").read_text()
        beside = " (79 of 80)" if stopped else ""
        assert f"| SASRec-BCE | 0.1000{beside} | 0.3000 | 0.2000 |" in text
        assert ("stopped at a limit and not by patience: its best epoch" in text) is stopped


def test_the_plain_command_ends_with_the_flag_that_tries_the_other_settings(shop, capsys):
    for flags in ((), ("--validation-only",), ("--settings", "ml-1m")):
        assert _compare("--arms", "sasrec-bce", *flags) == 0
        text = Path("own/secret-shop/result.md").read_text()
        assert "`--settings all` gives each loss its own best" in text.split("\n\nWhat was read")[0]
        assert text in capsys.readouterr().out


def test_a_run_that_stays_near_mostpop_stops_early_and_others_go_on(shop, monkeypatch):
    monkeypatch.setattr(compare, "START_LIMIT", 3)
    for name, factor in (("under", 1e9), ("over", 0.0)):  # times MostPop's score, 1.5 in the study
        monkeypatch.setattr(run_mod, "START_FACTOR", factor)
        flags = ["--arms", "sasrec-bce", "--settings", "video-games", "--dir", name]
        assert cli_main(["compare", "secret-shop.csv", *flags]) == 0
        (path,) = Path(name).glob("runs/compare/*/summary.json")
        end = json.loads(path.read_text())
        limited = "SASRec-BCE stopped at a limit" in Path(name, "result.md").read_text()
        if name == "under":
            assert (end["stop_reason"], end["epochs"], limited) == ("no_start", 3, True)
        else:
            assert (end["stop_reason"], limited) == ("patience", False)
            assert end["epochs"] == end["best_epoch"] + 1 + 30


def test_max_epochs_sets_both_limits_and_the_study_gives_the_rest(shop):
    assert _compare("--arms", "mostpop") == 0
    found, _ = load_splits(Path("own/secret-shop/data"), OWN, "orders5")
    arms = (*compare.ARMS, "gsasrec", "bert4rec")
    for n in (None, 200):
        for cfg in compare.configs(found, ("ml-1m", "steam", "video-games"), arms, (1,), n, None):
            simple = cfg.arm in compare.SIMPLE
            study = compare.study_runs("ml-1m" if simple else cfg.tag)[
                "mostpop" if simple else cfg.arm
            ]
            start = 80 if cfg.arm in ("sasrec-ce", "sasrec-ss", "sasrec-bce") else study.start_limit
            limits = (n or study.max_epochs, n or start)
            if cfg.arm in compare.SIMPLE:
                limits = (study.max_epochs, 0)
            assert (cfg.max_epochs, cfg.start_limit, cfg.patience) == (*limits, study.patience)


def test_bm25_and_ease_read_a_whole_history_and_the_others_its_last_50(shop):
    assert _compare("--arms", "mostpop") == 0
    found, _ = load_splits(Path("own/secret-shop/data"), OWN, "orders5")
    found = replace(found, meta=found.meta | {"longest_input": 90})
    cfgs = compare.configs(found, ("video-games",), compare.SIMPLE, (1,), None, None)
    read = {"mostpop": 50, "transition": 50, "bm25": 90, "als": 50, "ease": 90}
    assert {c.arm: c.max_len for c in cfgs} == read


def test_a_directory_begun_with_another_default_goes_on_with_it(shop, monkeypatch, capsys):
    arms = ["compare", "secret-shop.csv", "--arms", "sasrec-bce", "--validation-only"]
    monkeypatch.setattr(run_mod, "START_FACTOR", 1e9)
    monkeypatch.setattr(compare, "START_LIMIT", 2)
    assert cli_main(arms) == 0
    before = (_run("sasrec-bce") / "summary.json").read_bytes()
    monkeypatch.setattr(compare, "START_LIMIT", 3)
    capsys.readouterr()
    assert cli_main(arms) == 0
    assert "0 of 1 runs pending" in capsys.readouterr().out
    assert (_run("sasrec-bce") / "summary.json").read_bytes() == before
    assert cli_main([*arms, "--max-epochs", "3"]) == 1  # a flag that changes is still refused


def test_the_simple_models_alone_are_given_without_settings_or_seeds(shop):
    assert _compare("--arms", *compare.SIMPLE) == 0
    text = Path("own/secret-shop/result.md").read_text()
    head, *_, below = text.split("\n\nWhat was read")[0].split("|")
    assert head.startswith("Use ") and AHEAD in head and "test users anew" in head
    assert text.count("also learned from what other customers bought after that order") == 1  # D128
    assert not any(w in head + below for w in ("seed", "loss", "settings", "epoch", "trained"))


def test_the_whole_comparison_goes_on_from_the_simple_models(shop, monkeypatch, capsys):
    """Which take seconds and come first; `--settings all` goes on from them too. BM25 has two
    settings here, ALS three and EASE two."""
    bm25, als = (compare.TRIED[a][0] for a in ("bm25", "als"))
    monkeypatch.setitem(compare.TRIED, "bm25", [bm25 | {"b": b} for b in (0.75, 0.1)])
    monkeypatch.setitem(compare.TRIED, "als", [als | {"alpha": a} for a in (1, 2, 3)])
    monkeypatch.setitem(compare.TRIED, "ease", [{"regularization": r} for r in (5, 50)])
    assert _compare("--arms", *compare.SIMPLE) == 0
    made = {p: p.stat().st_mtime_ns for p in RUNS.glob("*/*.json")}
    assert sum(p.name == "test.json" for p in made) == 5  # of the settings kept alone
    capsys.readouterr()
    for flags, chosen, left in ((["--settings", "all"], "9 of 16", "0 of 8"),
                                ([], "0 of 7", "0 of 8")):  # fmt: skip
        assert _compare(*flags) == 0
        said = capsys.readouterr().out
        assert f"[batch] compare: {chosen} runs pending" in said
        assert f"[batch] compare: {left} runs pending" in said
    assert made == {p: p.stat().st_mtime_ns for p in made}


def test_a_copy_without_git_is_told_to_clone(shop, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_mod, "REPO_ROOT", tmp_path)
    assert _compare("--arms", "mostpop") == 1
    assert "a ZIP download has no commit: clone it with git" in capsys.readouterr().err


def test_a_run_that_diverges_is_named_and_left_out(shop, monkeypatch):
    evaluate = run_mod._evaluate

    def broken(model, *args):
        if getattr(model, "objective", None) == "sasrec-bce":
            raise run_mod.NonFiniteScores("scores must be finite")
        return evaluate(model, *args)

    monkeypatch.setattr(run_mod, "_evaluate", broken)
    assert _compare("--arms", "sasrec-bce", "sasrec-ss", "mostpop") == 0
    text = Path("own/secret-shop/result.md").read_text()
    assert "sasrec-bce-own-orders5-s1-video-games diverged and is left out." in text
    assert "| SASRec-BCE" not in text and "| SASRec-SS | Video_Games | 1 |" in text
    said = "The networks' settings are those the study tuned on Video_Games, which every file gets"
    assert f"\n\n{said} without --settings." in text  # a paragraph of its own


@pytest.mark.parametrize("flag", ["--seeds", "--max-epochs", "--ce-chunk"])
def test_a_number_below_1_is_refused(shop, flag, capsys):
    with pytest.raises(SystemExit):
        cli_main(["compare", "secret-shop.csv", flag, "0"])
    assert "0 is not 1 or more" in capsys.readouterr().err


def test_an_interrupted_run_resumes(shop, monkeypatch, capsys):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(run_mod, "_pruning_step", stop)  # after the first epoch's line
        with pytest.raises(KeyboardInterrupt):
            _compare("--arms", "sasrec-bce")
    assert _compare("--arms", "sasrec-bce") == 0
    lines = (_run("sasrec-bce") / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["epoch"] for x in lines] == [0, 1]


def test_nothing_of_the_file_is_written_outside_its_directory(shop, tmp_path):
    assert _compare("--arms", "sasrec-bce", "mostpop") == 0
    assert {p.name for p in tmp_path.iterdir()} == {"secret-shop.csv", "own"}
    for path in Path("own/secret-shop").rglob("*"):
        if path.is_file() and path.suffix not in (".npz", ".pt"):
            text = path.read_text(encoding="utf-8").replace("lists secret-shop.csv", "")
            assert "secret" not in text and "u001" not in text and "i001" not in text, path


def test_the_answer_comes_first_and_the_table_holds_the_runs_scores(shop, capsys):
    assert _compare() == 0
    lines = Path("own/secret-shop/result.md").read_text().splitlines()
    scores = {a: _scores(a)[1] for a in compare.ARMS}
    names = {a: compare.ARM_NAMES[a] for a in compare.ARMS}
    simple = max(compare.SIMPLE, key=lambda a: _scores(a)[0])  # on validation (D119)
    assert lines[0].startswith("With one seed, ") and f"{names[simple]}, which is fi" in lines[0]
    assert "95% interval" in lines[0]
    assert lines[0].endswith("on the test items of 60 users. The comparison speaks of 60 of "
                             "the 60 customers in the file.")  # fmt: skip
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines if x.startswith("| ")]
    assert f"Against {names[simple]} (95% interval)" in rows[0]
    assert {r[0]: r[4] for r in rows[1:]} == {names[a]: f"{v:.4f}" for a, v in scores.items()}
    assert any("hold for these trained models" in x for x in lines)
    assert any("SASRec-BCE stopped at a limit, not by" in x for x in lines)


@pytest.mark.parametrize("core", ["5", "2"])
def test_the_first_lines_say_of_how_few_customers_the_verdict_speaks(shop, core):
    """Counted from the file: 700 who came once, beside the regulars (D117)."""
    with Path("secret-shop.csv").open("a", encoding="utf-8") as f:
        f.writelines(f"once{n},i00{n % 7},1,{DAY + n}\n" for n in range(700))
        f.writelines(f"twice{n},i00{n % 7 + k},1,{DAY + n + k}\n" for n in range(9) for k in (0, 1))
    with open("secret-shop.csv", encoding="utf-8") as f:
        everyone = len({r["customer_id"] for r in csv.DictReader(f)})
    assert _compare("--arms", "mostpop", "--core", core) == 0
    first = Path("own/secret-shop/result.md").read_text().split("\n\n")[0]
    asked = len(_questions(shop)[1])
    said = f"speaks of {asked} of the {everyone} customers in the file, {asked / everyone:.1%}: "
    assert said + "the regulars, each with three orders and five different items or more." in first
    if core == "5":
        assert first.endswith("`--core 2` lets the models learn from more customers and asks about "
                              "the same regulars.")  # fmt: skip
    else:
        learned = len(_histories(shop, 2)) + 9
        assert first.endswith(f"The models learned from {learned} customers.")


def test_the_result_says_what_was_read_and_what_was_not(shop):
    """A file with two forms of dates, a missing user and ids written in two ways."""
    with Path("secret-shop.csv").open("a", encoding="utf-8") as f:
        f.writelines(f"u000,i00{n},1,13/12/2009 08:0{n}\n" for n in range(7))
        f.write(f",i001,1,{DAY}\nu001.0,i002,1,{DAY}\nu002.0,i002,1,{DAY}\n")
    assert _compare("--arms", "mostpop") == 0
    _, read = Path("own/secret-shop/result.md").read_text().split("\n\nWhat was read:\n\n")
    rows = len(shop) + 10
    assert f"- {rows:,} rows read; skipped: unusable time 7, no user 1." in read.splitlines()
    assert "in seconds, 2023-11-14 to 2023-11-14." in read
    lines = ", ".join(str(len(shop) + 2 + n) for n in range(5))
    assert f"- Unusable time: line {lines}, ...." in read
    assert "- WARNING: 2 user ids are there twice, with and without .0 at the end, as u001 " in read
    assert "item ids are there twice" not in read


def test_the_time_is_said_before_the_first_run_and_only_for_runs_to_come(shop, monkeypatch, capsys):
    monkeypatch.setattr(compare, "epoch_seconds", lambda cfg, *a: 100.0 if "ce" in cfg.arm else 40)
    assert _compare("--arms", "sasrec-ce", "sasrec-ss", "mostpop", "--seeds", "1", "2") == 0
    out = capsys.readouterr().out
    said = "an epoch takes about 2 min for SASRec-CE and 40 s for SASRec-SS on this machine"
    assert said in out and out.index(said) < out.index("[batch]")
    assert "after 2 in any case, so all runs take about 9 min." in out  # two seeds, two epochs
    assert _compare("--arms", "sasrec-ce", "sasrec-ss", "mostpop", "--seeds", "1", "2") == 0
    assert "an epoch takes" not in capsys.readouterr().out


def test_the_time_of_all_runs_follows_from_their_limits(shop, monkeypatch):
    """Full cross-entropy may end after 31 to 300 epochs and sampled softmax after 61 to 600, and
    a second seed takes as long as the first."""
    monkeypatch.setattr(compare, "epoch_seconds", lambda cfg, *a: 60.0 if "ce" in cfg.arm else 30)
    assert _compare("--arms", "mostpop") == 0
    s = load_splits(Path("own/secret-shop/data"), OWN, "orders5")[0]
    said = []
    for seeds in ((1,), (1, 2)):
        cfgs = compare.configs(s, ["video-games"], ("sasrec-ce", "sasrec-ss"), seeds, None, None)
        compare.say_time(cfgs, s, Path("none"), CPU, said.append)
    assert "A run ends 30 or 60 epochs after its best" in said[0]
    assert "after 300 or 600 in any case, so all runs take about 62 min to 10.0 h." in said[0]
    assert "all runs take about 2.0 h to 20.0 h." in said[1]


def test_the_time_of_an_epoch_counts_all_its_steps_and_the_scoring(shop, monkeypatch):
    """A clock that moves by a second for each step and by three for each scoring."""
    clock = [0.0]
    monkeypatch.setattr(compare.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(compare, "BATCH_SIZE", 2)

    class Timed:
        def __init__(self, cfg, train, device):
            self.data = type("Data", (), {"rows": torch.arange(len(train.seqs))})()

        def train_epoch(self, train, epoch):
            clock[0] += math.ceil(len(self.data.rows) / 2)

    monkeypatch.setitem(run_mod.ARMS, "sasrec-ce", Timed)
    monkeypatch.setattr(Timed, "score", None, raising=False)
    monkeypatch.setattr(compare, "evaluate", lambda *a: clock.__setitem__(0, clock[0] + 3))
    assert _compare("--arms", "mostpop") == 0
    s = load_splits(Path("own/secret-shop/data"), OWN, "orders5")[0]
    cfg = RunConfig("x", OWN, "loo", "sasrec-ce", 1, "final", max_len=5)
    assert compare.epoch_seconds(cfg, s.train, CPU) == math.ceil(len(s.train.seqs) / 2)
    assert compare.epoch_seconds(cfg, s.train, CPU, s.validation) == len(s.train.seqs) / 2 + 3


# What it refuses


def test_the_studys_directory_and_changed_flags_or_rows_are_refused(shop, capsys):
    arms = ("--arms", "sasrec-bce", "--validation-only")
    assert _compare(*arms, "--dir", str(REPO / "results" / "shop")) == 1
    assert "outside results/" in capsys.readouterr().err
    assert not (REPO / "results" / "shop").exists()
    assert _compare(*arms) == 0
    assert _compare(*arms, "--max-epochs", "3") == 1
    assert "from other flags" in capsys.readouterr().err
    _shop(Path("secret-shop.csv"), seed=1)
    assert _compare(*arms) == 1
    assert "started with other rows" in capsys.readouterr().err


def test_a_file_with_nothing_left_after_the_5_core_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("secret-shop.csv").write_text(f"user,item,time\n1,a,{DAY}\n2,b,{DAY}\n")
    assert _compare() == 1
    assert "nothing is left of 2 interactions after the 5-core" in capsys.readouterr().err


def test_memory_is_checked_before_training_and_names_the_flag_that_helps(shop, monkeypatch, capsys):
    free = {"bytes": 60 * 2**20}
    monkeypatch.setattr(compare, "free_bytes", lambda device: free["bytes"])
    real = compare.needed_bytes

    def wide(cfg, train):  # as if the catalogue held a million items
        return real(cfg, replace(train, n_items=1_000_000))

    monkeypatch.setattr(compare, "needed_bytes", wide)
    free["bytes"] = 2**34
    assert _compare("--arms", "sasrec-ce") == 1
    assert "--ce-chunk" in capsys.readouterr().err and not RUNS.exists()
    free["bytes"] = 2**30
    assert _compare("--arms", "sasrec-bce") == 1
    assert "leave the arm out with --arms" in capsys.readouterr().err
    first = {"ml-1m": 2**31}  # the first of the three settings is the one that needs the most
    monkeypatch.setattr(compare, "needed_bytes", lambda cfg, _: (first.get(cfg.tag, 0), 0))
    assert _compare("--arms", "sasrec-bce", "--settings", "all") == 1 and not RUNS.exists()
    capsys.readouterr()
    free["bytes"] = 1000
    assert _compare() == 1
    assert "--since YYYY-MM-DD" in capsys.readouterr().err


@pytest.mark.parametrize("arm", ["bm25", "als", "ease"])
def test_the_memory_named_for_a_simple_model_covers_its_fit(arm, monkeypatch):
    """On a shop where almost all of 2,000 items share customers, so that BM25 with all
    neighbours keeps nearly four million pairs. tracemalloc sees what NumPy and SciPy take, and
    the profiler what PyTorch does."""
    for module in (baselines, compare):
        monkeypatch.setattr(module, "ROWS", 100)  # so that the table outweighs what is sorted
    rng = np.random.default_rng(0)
    rows = [rng.choice(np.arange(1, 2001), 100, replace=False).tolist() for _ in range(2000)]
    train = train_split(rows, 2000)
    cfg = RunConfig("compare", OWN, "orders5", arm, 1, "final", params=compare.TRIED[arm][-1])
    need = compare.needed_bytes(cfg, train)[0]
    tracemalloc.start()
    model = compare.run.ARMS[arm](cfg, train, torch.device("cpu"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < need
    if arm == "bm25":
        pairs, scores = model.near.nnz, 1024 * 2001
        assert pairs > 3_900_000 and 24 * pairs < peak < 1.2 * 24 * pairs
        assert baselines.shared_pairs(train) == pytest.approx(pairs, rel=0.01)
        # The scores come on top: what the fit took may not be free yet.
        assert need == pytest.approx(0.3 * 2**30 + 24 * pairs + 44 * scores, rel=0.01)
    if arm == "ease":  # one copy of the matrix and what it is filled with, no second one
        assert 4 * 2001**2 < peak < 1.5 * 4 * 2001**2
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as by_torch:
            compare.run.ARMS[arm](cfg, train, torch.device("cpu"))
        assert max(e.cpu_memory_usage for e in by_torch.events()) < 0.1 * 4 * 2001**2


def _as_if_of(items: int, monkeypatch) -> None:
    """The check of memory sees a catalogue of so many items, and 64 GiB free."""
    real = compare.needed_bytes
    wide = lambda cfg, train: real(cfg, replace(train, n_items=items))  # noqa: E731
    monkeypatch.setattr(compare, "needed_bytes", wide)
    monkeypatch.setattr(compare, "free_bytes", lambda device: 2**36)


def test_ease_is_left_out_at_300_000_items_and_the_others_go_on(shop, monkeypatch, capsys):
    """Its matrix would take 335 GiB (D127)."""
    train = train_split([[1, 2, 3], [2, 300_000]], 300_000)
    arms = [RunConfig("compare", OWN, "orders5", a, 1, "final") for a in ("mostpop", "ease")]
    kept, (line,) = compare.without_ease(arms, arms, train)  # with the memory that this machine has
    assert [c.arm for c in kept] == ["mostpop"]
    assert line.startswith("EASE is left out: its matrix of 300,000 by 300,000 items may take 34")
    _as_if_of(300_000, monkeypatch)
    assert _compare("--arms", *compare.SIMPLE) == 0
    said = capsys.readouterr().out
    assert said.count("[compare] EASE is left out") == 1
    result = Path("own/secret-shop/result.md").read_text()
    assert result.count("EASE is left out: its matrix") == 1 and "| EASE |" not in result
    assert all(f"| {compare.ARM_NAMES[a]} |" in result for a in compare.SIMPLE if a != "ease")
    assert not list(RUNS.glob("ease*"))
    shutil.rmtree("own")
    assert _compare("--arms", "ease") == 1 and not RUNS.exists()
    assert "ease may take" in capsys.readouterr().err


def test_scores_of_ease_that_are_there_are_listed_where_its_matrix_does_not_fit(shop, monkeypatch):
    """The same directory on a machine with less memory. Only a fit takes the memory."""
    more = ("--arms", *compare.SIMPLE)
    assert _compare(*more, "--validation-only") == 0
    with monkeypatch.context() as small:
        _as_if_of(300_000, small)
        assert _compare(*more, "--validation-only") == 0
        assert "| EASE |" in Path("own/secret-shop/result.md").read_text()
        assert _compare(*more) == 0  # its test data are not read yet, which takes a fit
        assert "| EASE |" not in Path("own/secret-shop/result.md").read_text()
    assert _compare(*more) == 0
    there = Path("own/secret-shop/result.md").read_text()
    _as_if_of(300_000, monkeypatch)
    assert _compare(*more) == 0
    assert "| EASE |" in there and Path("own/secret-shop/result.md").read_text() == there


def test_ease_with_one_of_its_settings_scored_still_takes_the_memory(shop, monkeypatch):
    more = ("--arms", *compare.SIMPLE, "--validation-only")
    assert _compare(*more) == 0
    next(RUNS.glob("ease*/summary.json")).unlink()
    _as_if_of(300_000, monkeypatch)
    assert _compare(*more) == 0
    assert "| EASE |" not in Path("own/secret-shop/result.md").read_text()


def test_an_arm_is_not_done_before_the_setting_ahead_has_its_test_scores(tmp_path):
    """As after a comparison with one setting, and one with all that stopped before the test."""
    runs = [RunConfig("compare", OWN, "orders5", "sasrec-ce", 1, "final", tag=t)
            for t in ("ml-1m", "video-games")]  # fmt: skip
    ahead, other = (compare.run_dir_of(c, tmp_path) for c in runs)
    for at, score in ((ahead, 0.2), (other, 0.1)):
        at.mkdir(parents=True)
        summary = {"status": "trained", "truncated": False, "validation": {"ndcg@10": score}}
        (at / "summary.json").write_text(json.dumps(summary))
    (other / "test.json").touch()
    assert compare.unscored(runs, tmp_path, False) == []
    assert compare.unscored(runs, tmp_path, True) == runs
    (ahead / "test.json").touch()
    assert compare.unscored(runs, tmp_path, True) == []


UNLIMITED = 9223372036854771712  # as cgroup v1 writes it


@pytest.mark.parametrize(
    "of, groups, left",
    [
        ("0::/box", {"box": (3000, 1000, 400)}, 2400),
        ("0::/a/b", {"a": (2000, 1500, 100), "a/b": (5000, 500, 0)}, 600),
        ("0::/a/b", {"a": (2000, 1500, 100), "a/b": ("max", 500, 0)}, 600),
        (
            "4:memory:/a/b\n1:cpu:/\n0::/",
            {
                "memory": (UNLIMITED, 1600, 500),
                "memory/a": (3000, 1000, 400),
                "memory/a/b": (UNLIMITED, 900, 0),
            },
            2400,
        ),  # fmt: skip
        ("4:cpu,memory:/docker/1f", {"memory": (3000, 1000, 400)}, 2400),  # the host's path
        ("0::/box", {"box": ("max", 1000, 400)}, None),
        ("1:cpu:/box\n0::/", {"box": (3000, 1000, 400)}, None),
    ],
    ids=["v2", "v2 above", "v2 only above", "v1", "v1 in a container", "no limit", "no group"],
)
def test_the_memory_left_is_what_the_tightest_control_group_leaves(tmp_path, of, groups, left):
    """D131. Each group has its limit, what it uses, and the file cache in that."""
    (tmp_path / "of").write_text(of + "\n")
    for path, (limit, used, cache) in groups.items():
        at, v1 = tmp_path / path, path.startswith("memory")
        at.mkdir(parents=True, exist_ok=True)
        names = ("limit_in_bytes", "usage_in_bytes") if v1 else ("max", "current")
        for name, value in zip(names, (limit, used), strict=True):
            (at / f"memory.{name}").write_text(f"{value}\n")
        own = f"inactive_file 1\ntotal_inactive_file {cache}" if v1 else f"inactive_file {cache}"
        (at / "memory.stat").write_text(f"anon 5\nactive_file 7\ntotal_active_file 7\n{own}\n")
    assert min(compare.left_by_groups(tmp_path / "of", tmp_path), default=None) == left


@pytest.mark.skipif(not Path("/proc/meminfo").exists(), reason="needs Linux")
def test_the_free_memory_is_no_more_than_the_control_groups_leave(monkeypatch):
    monkeypatch.setattr(compare, "left_by_groups", lambda *where: [7, 5])
    assert compare.free_bytes(CPU) == 5
    monkeypatch.setattr(compare, "left_by_groups", lambda *where: [])
    assert compare.free_bytes(CPU) > 2**20


def test_the_settings_of_ease_are_those_that_its_grid_gives():
    """D127: the list that the rule takes, and first the one whose worst shop is better."""
    at = REPO / "results" / "simple-settings"
    score = {}
    with (at / "grid.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "ease":
                score.setdefault(r["setting"], []).append(float(r["validation_ndcg@10"]))
    best = np.max([*score.values()], axis=0)
    rule = re.findall(r"^  2: (ease-.*)", (at / "choose.txt").read_text(), re.M)[0].split(", ")
    rule.sort(key=lambda s: -np.min(score[s] / best))
    assert [f"ease-{s['regularization']}" for s in compare.TRIED["ease"]] == rule


def test_the_choice_of_a_setting_holds_one_matrix_of_ease_at_a_time(monkeypatch):
    """`lists` makes it in one process, and two of them may not fit where one does."""
    monkeypatch.setattr(baselines, "ROWS", 100)
    rng = np.random.default_rng(0)
    rows = [(f"u{u}", f"i{i}", 86_400 * day) for u in range(400)
            for day, i in enumerate(rng.choice(1500, 60, replace=False))]  # fmt: skip
    events = build_log(log_frame(rows))
    tracemalloc.start()
    compare.kept_setting("ease", events, "orders5")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 4 * 1501**2 < peak < 1.9 * 4 * 1501**2


def test_a_table_of_bm25_that_does_not_fit_stops_the_comparison(shop, monkeypatch, capsys):
    """On the memory of the host, which fits it, whatever the device of the networks."""
    left = {"cpu": 2**30, "cuda": 0}
    monkeypatch.setattr(compare, "free_bytes", lambda device: left[device.type])
    assert _compare("--arms", "mostpop", "bm25") == 0
    assert "memory (cpu): at most about 0.3 GiB of 1.0 GiB free" in capsys.readouterr().out
    shutil.rmtree("own")
    monkeypatch.setattr(compare, "shared_pairs", lambda train: 100_000_000)
    assert _compare("--arms", "mostpop", "bm25") == 1 and not RUNS.exists()
    said = capsys.readouterr().err
    assert "bm25 may take" in said and "leave the arm out with --arms" in said
    bm25 = RunConfig("compare", OWN, "orders5", "bm25", 1, "final", params=compare.TRIED["bm25"][0])
    left["cpu"] = 2**40
    compare.check_training([bm25], train_split([[1, 2]], 2), torch.device("cuda"), print)


def test_the_minutes_of_a_simple_model_hold_its_fit(shop, monkeypatch):
    real = baselines.item_vectors
    monkeypatch.setattr(baselines, "item_vectors", lambda *a, **k: time.sleep(0.4) or real(*a, **k))
    assert _compare("--arms", "als", "mostpop") == 0
    path = _run("als", "s1*/test.json").parent / "summary.json"
    summary = json.loads(path.read_text())
    assert summary["build_s"] >= 0.4
    path.write_text(json.dumps(summary | {"wall_s": 30, "build_s": 90}))
    assert _compare("--arms", "als", "mostpop") == 0
    rows = Path("own/secret-shop/result.md").read_text().splitlines()
    (row,) = [x for x in rows if x.startswith("| ALS |")]
    assert row.endswith("| 2.0 |")


def test_the_studys_datasets_still_need_their_seed_record(tmp_path):
    """`require_seed_record` passes over the batch of `compare` and none of the study's."""
    ours = RunConfig(batch="b", dataset=OWN, split="loo", arm="sasrec-ce", seed=1, phase="final")
    batch.require_seed_record(Plan(compare.BATCH, 0, [ours]), tmp_path, None)
    for dataset in ("ml-1m", "video-games", "steam"):
        plan = Plan("m3-b", 0, [replace(ours, dataset=dataset)])
        with pytest.raises(batch.SeedCountRefused, match=f"{dataset}: no seeds-{dataset}.json"):
            batch.require_seed_record(plan, tmp_path, None)


def test_runs_on_ones_own_data_are_never_exported(shop, tmp_path):
    assert _compare("--arms", "mostpop") == 0
    with pytest.raises(ValueError, match="not exported"):
        export(Path("own/secret-shop/runs"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


# The settings and the words of the result


def test_the_settings_are_those_of_the_studys_final_runs():
    """Of every arm on every studied dataset: the best parameters of tuning_best.csv, and the
    limits the final runs' batch file records."""
    volume = REPO / "results" / "volume-g2f1edjgjj"
    with (volume / "tuning_best.csv").open(encoding="utf-8") as f:
        best = {(r["dataset"], r["arm"]): json.loads(r["best_params"]) for r in csv.DictReader(f)
                if r["batch"].startswith("m3-tune-")}  # fmt: skip
    for (dataset, arm), params in best.items():
        cfg = compare.study_runs(dataset)[arm]
        assert cfg.params == params
        with (volume / f"m3-final-{dataset}.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["arm"], r["split"], r["shuffle"]) == (arm, "loo", "none")]  # fmt: skip
        for limit in ("max_epochs", "patience", "start_limit"):
            assert {int(r[limit]) for r in rows} == {getattr(cfg, limit)}
    assert len(best) == 15


def test_the_readme_starts_from_the_settings_the_command_uses():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    table = text.split("<!-- BEGIN generated:start-here -->")[1].split("<!-- END")[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in table.splitlines()[1:]]
    names = {"ml-1m": "MovieLens-1M", "video-games": "Video_Games", "steam": "Steam"}
    for label, arm in (("Full cross-entropy", "sasrec-ce"), ("Sampled softmax", "sasrec-ss")):
        cells = dict(zip(rows[0], next(r for r in rows if r[0] == label), strict=True))
        for dataset, name in names.items():
            p = compare.study_runs(dataset)[arm].params
            shown = dict(reversed(x.split(" ", 1)) if x[0].isdigit() else x.rsplit(" ", 1)
                         for x in cells[name].replace("heads", "head").split(", "))  # fmt: skip
            assert float(shown["lr"]) == float(f"{p['lr']:.2g}")
            assert (int(shown["dim"]), int(shown["blocks"])) == (p["dim"], p["blocks"])
            assert int(shown["head"]) == p["heads"]
            assert float(shown["dropout"]) == round(p["dropout"], 2)
            assert float(shown.get("weight decay", 0)) == p["weight_decay"]
            assert int(shown.get("negatives", "0").replace(",", "")) == p.get("negatives", 0)


@pytest.mark.parametrize("items, far", [(3097, False), (25_000, False), (300, True),
                                        (60_000, True)])  # fmt: skip
def test_every_file_gets_one_setting_and_a_far_catalogue_is_said(items, far):
    class Split:
        n_items = items

    used, said = compare.settings(Split, None)
    assert used == ("video-games",) and "That they suit your file is a guess" in said[0]
    assert ("far outside the study's 3,416 to 25,612" in said[-1]) is far
    assert compare.settings(Split, "steam")[0] == ("steam",)


def _result(tmp_path, ranks, seeds=1, validation=None, lost=(), customers=None):
    """The lines of `result` for runs with these test ranks, one list of users per arm. An
    arm's validation score is that of the same ranks, unless `validation` gives it, and the
    runs of `lost`, pairs of arm and seed, diverged."""
    cfgs = [
        RunConfig(batch="compare", dataset=OWN, split="loo", arm=a, seed=s, phase="final",
                  params=compare.TRIED.get(a, [{}])[0])
        for a in ranks for s in range(1, seeds + 1)
    ]  # fmt: skip
    for cfg in cfgs:
        run_dir = run_mod.run_dir_of(cfg, tmp_path)
        run_dir.mkdir(parents=True)
        r = np.array(ranks[cfg.arm])
        metrics = {"ndcg@10": compare.ndcg(r).mean()}
        metrics |= {f"hr@{k}": (r <= k).mean() for k in (5, 10, 20)}
        summary = {
            "status": "diverged" if (cfg.arm, cfg.seed) in lost else "trained",
            "validation": metrics | ({"ndcg@10": validation[cfg.arm]} if validation else {}),
            "best_epoch": 4, "epochs": 9, "wall_s": 60, "stop_reason": "patience",
            "truncated": False,
        }  # fmt: skip
        (run_dir / "summary.json").write_text(json.dumps(summary))
        (run_dir / "test.json").write_text(json.dumps({"test": metrics}))
        np.savez(run_dir / "test_ranks.npz", test=r)

    class Split:
        validation = range(len(next(iter(ranks.values()))))
        kind, meta = "orders5", {"users": 0}

    customers = customers or len(Split.validation)
    return compare.result(cfgs, tmp_path, True, Split, "seqrec lists a.csv --model", customers)


FIRST_BM25 = "K1 100, B 0.25, all neighbours"
FITTED = {"mostpop": [9] * 200, "bm25": [5] * 200}


@pytest.mark.parametrize("seeds, begin", [(1, "With one seed, "), (3, "With 3 seeds, ")])
def test_the_first_line_says_whether_a_network_beats_the_simple_models(tmp_path, seeds, begin):
    def told(name, simple=FITTED, **ranks):
        lines = _result(tmp_path / name, ranks | simple, seeds)
        text = "\n".join(lines[: next(n for n, x in enumerate(lines) if x.startswith("|"))])
        assert lines[0].startswith(begin) and "on the test items of 200 users. The" in lines[0]
        return lines[0].removeprefix(begin), text

    next_step = (
        "each customer. `--for-sale FILE` keeps the lists to what you still sell. recserve "
        "serves lists live, and they differ from these: its default bundle needs no training and "
        "joins ALS, in a setting of its own, with counts of items bought close together and with "
        "best sellers. "
    )
    luck = np.random.default_rng(0).integers(1, 21, (2, 200))  # two arms of equal skill
    first, text = told("up", **{"sasrec-ce": [2] * 200, "sasrec-ss": [1] * 200})
    assert first.startswith(
        "the best trained network beats the best simple model on this file: SASRec-SS scores "
        "158.5% higher in NDCG@10 than BM25 item-item, which is fitted in minutes (95% interval "
        "+158.5% to +158.5%), "
    )
    assert "recserve" not in text
    first, text = told("down", **{"sasrec-ce": [8] * 200, "sasrec-ss": [7] * 200})
    assert first.startswith(
        "the best trained network does not beat the best simple model on this file: SASRec-SS "
        "scores 13.8% lower in NDCG@10 than BM25 item-item, which is fitted in minutes (95% "
        "interval -13.8% to -13.8%), "
    )
    assert "So use BM25 item-item: of the simple models it was ahead on validation" in text
    assert ("BM25 item-item goes by which items the same customers bought. Validation chose "
            f"{FIRST_BM25}. `seqrec lists a.csv --model bm25` fits it to all rows, with the "
            "setting that it chooses in the same way, and writes ten items") in text  # fmt: skip
    assert next_step in text
    first, text = told("level", {"als": luck[0]}, **{"sasrec-ce": luck[1]})
    assert first.startswith(
        "the best trained network is not shown to beat the best simple model on this file: "
    )
    low, high = (float(x) for x in first.split("interval ")[1].split("%)")[0].split("% to "))
    assert low < 0 < high and "Until it is, use ALS: of the simple models it was ahead" in text
    assert "`seqrec lists a.csv --model als` fits it" in text and next_step in text
    assert "https://github.com/sHyanorn/recserve, `make split CSV=" in text
    assert "From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best" in text


def test_a_tenth_of_the_customers_is_where_the_warning_ends(tmp_path):
    for customers, said in ((500, False), (501, True)):
        first = _result(tmp_path / str(customers), {"mostpop": [9] * 50}, customers=customers)[0]
        assert f"The comparison speaks of 50 of the {customers} customers in the file" in first
        assert ("the regulars" in first) is said


def _head(lines):
    """The paragraphs above the table."""
    return [x for x in lines[: next(n for n, x in enumerate(lines) if x.startswith("|"))] if x]


def _two_of_equal_skill():
    """The ranks of two arms that differ by luck, the one with the lower score first."""
    luck = np.random.default_rng(0).integers(1, 21, (2, 200))
    return sorted(luck, key=lambda r: compare.ndcg(r).mean())


def test_the_simple_model_to_use_is_the_one_ahead_on_validation(tmp_path):
    """Where another scored higher on the test items, which only judge the choice (D119)."""
    lower, higher = _two_of_equal_skill()
    validation = {"mostpop": 0.1, "transition": 0.2, "bm25": 0.3}
    ranks = {"mostpop": [10, 20] * 100, "transition": higher, "bm25": lower}
    lines = _result(tmp_path / "level", ranks, validation=validation)
    first, then = _head(lines)[:2]
    assert first.startswith(
        f"Use BM25 item-item: {AHEAD}This file does not separate BM25 item-item from Transition: "
        "on the test items of 200 users BM25 item-item scores "
    )
    low, high = (float(x) for x in first.split("interval ")[1].split("%)")[0].split("% to "))
    assert "% lower in NDCG@10 (95% interval" in first and low < 0 < high
    assert f"Validation chose {FIRST_BM25}. `seqrec lists a.csv --model bm25` fits" in then
    table = [x for x in "\n".join(lines).splitlines() if x.startswith("|")]
    rows = [[c.strip() for c in x.split("|")][1:-1] for x in table]
    assert [r[0] for r in rows[2:]] == ["BM25 item-item", "Transition", "MostPop"]
    assert rows[0][-4] == "Against BM25 item-item (95% interval)"

    for name, bm25, says in (("for", 1, "bear the choice out."), ("against", 4, "speak against")):
        ranks = {"mostpop": [9] * 200, "transition": [2] * 200, "bm25": [bm25] * 200}
        first = _head(_result(tmp_path / name, ranks, validation=validation))[0]
        assert first.startswith(f"Use BM25 item-item: {AHEAD}On the test items of 200 users ")
        assert "than Transition (95% interval" in first and says in first
        assert "does not separate" not in first

    ranks = {"mostpop": [9], "transition": [2], "bm25": [4]}  # one customer proves nothing
    lines = _result(tmp_path / "one", ranks, validation=validation)
    assert "too few hits on the test items of 1 users to separate BM25 item-item from" in lines[0]
    assert "speak against" not in lines[0] and "| no interval: too few hits |" in "".join(lines)


def test_on_the_studys_leave_one_out_validation_chooses_what_test_data_would():
    """The figures of D119: one seed for each arm of the final runs, as a first look has."""
    differ, lower = Counter(), []
    for dataset in ("ml-1m", "steam", "video-games"):
        path = compare.REPO_ROOT / f"results/volume-g2f1edjgjj/m3-final-{dataset}.csv"
        seen = {}
        for r in compare.read(path):
            if r["shuffle"] == "none":
                pair = float(r["validation_ndcg@10"]), float(r["test_ndcg@10"])
                seen.setdefault((r["split"], r["arm"]), {})[r["seed"]] = pair
        for split, seed in {(split, seed) for (split, _), x in seen.items() for seed in x}:
            by_arm = {a: x for (s, a), x in seen.items() if s == split}
            if seed not in by_arm["sasrec-ce"]:
                continue  # the one run of a simple model, which goes with every seed
            arms = {a: x.get(seed) or next(iter(x.values())) for a, x in by_arm.items()}
            assert len(arms) == 7
            chosen, best = (max(arms.values(), key=lambda x, k=k: x[k]) for k in (0, 1))
            differ[split, chosen != best] += 1
            lower += [1 - chosen[1] / best[1]] if chosen != best else []
    assert differ == {("loo", False): 21, ("gts", False): 8, ("gts", True): 7}
    assert (round(min(lower), 3), round(max(lower), 3)) == (0.009, 0.076)


def test_what_is_set_against_each_other_was_ahead_on_validation(tmp_path):
    """The network and the simple model of the verdict, where others of their kind scored higher
    on the test items (D119)."""
    validation = {"sasrec-ce": 0.4, "sasrec-ss": 0.3, "bm25": 0.2, "als": 0.1}
    ranks = {"sasrec-ce": [6] * 200, "sasrec-ss": [1] * 200, "bm25": [5] * 200, "als": [4] * 200}
    lines = _result(tmp_path / "simple", ranks, validation=validation)
    head = _head(lines)
    assert "SASRec-CE scores 7.9% lower in NDCG@10 than BM25 item-item, which is fitted" in head[0]
    assert head[1].startswith(f"So use BM25 item-item: of the simple models {AHEAD}")
    assert "BM25 item-item scores 10.2% lower in NDCG@10 than ALS (95% interval" in head[1]
    assert any("Of the trained networks SASRec-CE was ahead on validation. On the test items of "
               "200 users SASRec-CE scores 64.4% lower in NDCG@10 than SASRec-SS (95% " in x
               for x in head)  # fmt: skip
    assert any("Against BM25 item-item (95% interval)" in x for x in lines)

    lower, higher = _two_of_equal_skill()
    ranks = {"sasrec-ce": lower, "sasrec-ss": higher, "bm25": [10, 20] * 100, "als": higher}
    head = _head(_result(tmp_path / "network", ranks, validation=validation))
    assert "the best trained network beats the best simple model on this file: SASRec-CE" in head[0]
    assert head[1].startswith(f"So use SASRec-CE: of the trained networks {AHEAD}")
    for rival in ("SASRec-SS", "ALS"):  # the best of either kind on the test items
        assert f"This file does not separate SASRec-CE from {rival}: on the test " in head[1]
    assert "recserve" not in "".join(head)


def test_the_losses_are_compared_with_each_other(tmp_path):
    clear = {"sasrec-ce": [1] * 200, "sasrec-ss": [2] * 200, "mostpop": [9] * 200}
    head = _head(_result(tmp_path / "a", clear))
    assert head[1].endswith(
        "On the test items of 200 users SASRec-CE scores 58.5% higher in NDCG@10 than SASRec-SS "
        "(95% interval +58.5% to +58.5%), so they bear the choice out."
    )
    lower, higher = _two_of_equal_skill()
    head = _head(_result(tmp_path / "b", {"sasrec-ce": lower, "sasrec-bce": higher}))
    assert head[0].startswith(
        f"With one seed, use SASRec-BCE: {AHEAD}This file does not separate SASRec-BCE from "
        "SASRec-CE: on the test items of 200 users SASRec-BCE scores "
    )
    assert not any("Of the trained networks" in x for x in head)  # said already
    said = _head(_result(tmp_path / "c", {"sasrec-ce": [1] * 50, "sasrec-bce": [11] * 50}))[0]
    assert "too few hits on the test items of 50 users to separate SASRec-CE from SASRec-" in said
    alone = _head(_result(tmp_path / "d", {"mostpop": [9] * 50}))[0]
    assert alone.startswith("MostPop alone has a score on this file, so nothing was compared. ")


def test_the_table_gives_the_cutoff_its_header_names(tmp_path):
    ranks = {"sasrec-ce": [1, 7, 15, 50], "mostpop": [7, 7, 7, 15]}
    lines = "\n".join(_result(tmp_path, ranks)).splitlines()
    rows = [[c.strip() for c in x.split("|")] for x in lines if x.startswith("|")]
    at = rows[0].index("Test HR@10")
    assert {r[1]: r[at] for r in rows[2:]} == {"SASRec-CE": "0.5000", "MostPop": "0.7500"}


def test_the_first_line_says_what_the_table_says_when_there_are_too_few_hits(tmp_path):
    lines = _result(tmp_path, {"sasrec-ce": [1] * 50, "mostpop": [11] * 50})
    assert any("| no interval: too few hits |" in x for x in lines)
    assert lines[0].startswith("With one seed, there are too few hits on the test items of 50 ")
    assert "Until more is known, use MostPop: of the simple models it was" in "\n".join(lines)
    assert "MostPop goes by the best sellers." in "\n".join(lines)


@pytest.mark.parametrize(
    "seeds, says, silent",
    [(1, "hold for these trained models", "drew"), (3, "Fewer than 5 seeds", "--seeds"),
     (5, "the 5 seeds of each arm anew.", "Fewer")],
)  # fmt: skip
def test_the_table_says_what_its_seeds_can_carry(tmp_path, seeds, says, silent):
    ranks = {"sasrec-ce": [1, 3] * 50, "sasrec-bce": [2, 9] * 50}
    text = "\n".join(_result(tmp_path, ranks, seeds))
    assert says in text and silent not in text
    assert "the 100 test users" in text


def test_arms_that_lost_a_seed_are_counted_as_they_are(tmp_path):
    ranks = {"sasrec-ce": [1, 3] * 50, "sasrec-bce": [2, 9] * 50}
    text = "\n".join(_result(tmp_path, ranks, 5, lost={("sasrec-bce", 2)}))
    assert "the 4 to 5 seeds of each arm anew. Fewer than 5 seeds" in text


def test_names_in_usual_are_spelled_as_they_are_compared():
    names = [n for usual in own.USUAL.values() for n in usual.split()]
    assert len(names) == len(set(names)) and all(own._plain(n) == n for n in names)
