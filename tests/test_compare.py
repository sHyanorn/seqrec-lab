"""`seqrec compare` on small files (D103)."""

import csv
import gzip
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import random_frame

from seqrec import models  # noqa: F401  registers the arms
from seqrec.cli import main as cli_main
from seqrec.data import own, splits
from seqrec.data.invariants import InvariantError, ItemCounts
from seqrec.data.own import BadFile, parse_time, read_own
from seqrec.data.preprocess import build_log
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
    ],
)
def test_times_in_seconds_milliseconds_and_iso_are_one_scale(text, ms):
    assert parse_time(text)[0] == ms


@pytest.mark.parametrize(
    "text",
    ["14/11/2023", "0", "-5", "nan", "soon", "", "1e20",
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


def test_ids_stay_the_text_they_are(tmp_path):
    rows = [("007", "1e5"), ("7", "1.0"), ("7 ", "A,1"), ("Ünal", '"q"')]
    path = tmp_path / "shop.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("user", "item", "time"), *((u, i, DAY) for u, i in rows)])
    df, _ = read_own(path, {}, tmp_path / "bad.csv")
    assert list(zip(df["user"], df["item"], strict=True)) == rows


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


def _histories(frame):
    """Every user's items with their times, oldest first, counted without the package: the
    earliest of repeated pairs, equal times in the order of the file, and a 5-core."""
    rows = sorted(zip(frame["user"], frame["ts"], frame["row"], frame["item"], strict=True))
    seqs = {}
    for user, ts, _, item in rows:
        seqs.setdefault(user, {}).setdefault(item, ts)
    while True:
        count = Counter(i for s in seqs.values() for i in s)
        kept = {u: {i: ts for i, ts in s.items() if count[i] >= 5} for u, s in seqs.items()}
        kept = {u: s for u, s in kept.items() if len(s) >= 5}
        if kept == seqs:
            return seqs
        seqs = kept


def _by_hand(frame, popularity_from=slice(None, -2)):
    """MostPop's NDCG@10 on the validation and test items, counted without the package: the
    last item for test and the one before it for validation, popularity over the rest, and
    ties against the target."""
    seqs = {u: list(s) for u, s in _histories(frame).items()}
    popularity = Counter(i for s in seqs.values() for i in s[popularity_from])
    catalogue = {i for s in seqs.values() for i in s}

    def ndcg(at):
        total = 0.0
        for s in seqs.values():
            target, history = s[at], set(s[:at])
            rank = 1 + sum(popularity[i] >= popularity[target]
                           for i in catalogue - history - {target})  # fmt: skip
            total += 1 / math.log2(rank + 1) if rank <= 10 else 0
        return total / len(seqs)

    return ndcg(-2), ndcg(-1)


def _run(arm, end="s1*"):
    (path,) = RUNS.glob(f"{arm}-own-loo-{end}")
    return path


def _scores(arm):
    summary, test = (json.loads((_run(arm) / n).read_text()) for n in ("summary.json", "test.json"))
    return summary["validation"]["ndcg@10"], test["test"]["ndcg@10"]


def test_mostpop_agrees_with_an_independent_count(shop):
    assert _compare("--arms", "mostpop") == 0
    assert _scores("mostpop") == pytest.approx(_by_hand(shop), abs=1e-12)


def test_popularity_counted_over_all_rows_would_be_noticed(shop, monkeypatch):
    """The leak that raises MostPop: validation and test items among the counted rows."""
    counted = baselines.item_popularity

    def over_all_rows(train):
        full = load_splits(Path("own/secret-shop/data"), OWN, "loo")[0].full
        return ItemCounts(np.bincount(full.items), counted(train).source)

    monkeypatch.setattr(baselines, "item_popularity", over_all_rows)
    assert _compare("--arms", "mostpop") == 0
    assert _scores("mostpop") == pytest.approx(_by_hand(shop, slice(None)), abs=1e-12)
    assert _scores("mostpop") != pytest.approx(_by_hand(shop), abs=1e-4)


def test_a_test_item_among_the_training_rows_stops_the_command(shop, monkeypatch):
    monkeypatch.setattr(splits, "_loo_train_len", lambda lengths: lengths)
    with pytest.raises(InvariantError, match="train: no evaluation targets"):
        _compare()
    assert not RUNS.exists()


def test_the_command_trains_as_run_does_on_the_same_rows(shop, tmp_path):
    """The study's reader, split and trainer: the rows as a study dataset, trained with the
    settings of the plan the command wrote, give the same split and validation score."""
    assert _compare("--arms", "sasrec-bce", "--validation-only") == 0
    build_log(shop).save(log_path(tmp_path / "data", "ml-1m"))
    (ours,) = load_plan(Path("own/secret-shop/plan.toml")).runs
    study = replace(ours, dataset="ml-1m")
    summary = execute(study, tmp_path / "runs", tmp_path / "data", CPU, log=lambda _: None)
    own_summary = json.loads((RUNS / ours.run_id / "summary.json").read_text())
    assert own_summary["validation"] == summary["validation"]
    manifests = [json.loads((d / "manifest.json").read_text()) for d in
                 (RUNS / ours.run_id, run_mod.run_dir_of(study, tmp_path / "runs"))]  # fmt: skip
    assert len({m["train_fingerprint"] for m in manifests}) == 1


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
    reads = count_reads(RUNS / "mostpop-own-loo-s1" / "test_access.jsonl")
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


def test_users_whose_last_items_have_equal_times_are_counted(shop, capsys):
    few = random_frame(seed=1, users=9, per_user=(2, 4)).assign(ts=5)  # the 5-core drops them
    few = few.assign(user="few" + few["user"], row=few["row"] + len(shop))
    days = pd.concat([shop.assign(ts=shop["ts"] // 200), few], ignore_index=True)
    for name, frame in (("apart", shop.assign(ts=shop["row"])), ("days", days)):
        _shop(Path(f"{name}.csv"), frame)
        assert cli_main(["compare", f"{name}.csv", "--arms", "mostpop", "--validation-only"]) == 0
    assert "same time" not in Path("own/apart/result.md").read_text()
    seqs = _histories(days)
    n = sum(len(set(list(s.values())[-2:])) == 1 for s in seqs.values())
    assert 0 < n < len(seqs)
    said = f"or {n} of {len(seqs)} users ({n / len(seqs):.1%}) the last two items have the same"
    assert said in Path("own/days/result.md").read_text() and said in capsys.readouterr().out


def test_inputs_hold_the_longest_history_before_the_test_item(shop):
    assert _compare("--arms", "sasrec-bce", "--validation-only") == 0
    (run,) = load_plan(Path("own/secret-shop/plan.toml")).runs
    assert run.max_len == max(map(len, _histories(shop).values())) - 1


def test_each_loss_keeps_its_own_best_settings_and_only_those_reach_test_data(shop, capsys):
    arms = ("--arms", "sasrec-bce", "sasrec-ss", "mostpop")
    assert _compare(*arms, "--validation-only") == 0
    assert _compare(*arms, "--settings", "all", "--validation-only") == 0
    assert "4 of 7 runs pending" in capsys.readouterr().out  # those of the plain command stay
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
    kept = {f"{run}-own-loo-{seed}-{dataset}" for seed in ("s1", "s2")
            for run, dataset in (("sasrec-bce", "steam"), ("sasrec-ss", "ml-1m"))}  # fmt: skip
    assert {p.parent.name for p in RUNS.glob("*/test.json")} == kept | {"mostpop-own-loo-s1"}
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
        assert "`--settings all` gives each loss its own best" in text.splitlines()[-2]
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
    found, _ = load_splits(Path("own/secret-shop/data"), OWN, "loo")
    arms = (*compare.ARMS, "gsasrec", "bert4rec")
    for n in (None, 200):
        for cfg in compare.configs(found, ("ml-1m", "steam", "video-games"), arms, (1,), n, None):
            study = compare.study_runs(cfg.tag or "ml-1m")[cfg.arm]
            start = 80 if cfg.arm in ("sasrec-ce", "sasrec-ss", "sasrec-bce") else study.start_limit
            limits = (n or study.max_epochs, n or start)
            if cfg.arm == "mostpop":
                limits = (study.max_epochs, 0)
            assert (cfg.max_epochs, cfg.start_limit, cfg.patience) == (*limits, study.patience)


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


def test_floor_arms_alone_are_given_without_settings_or_seeds(shop):
    assert _compare("--arms", "mostpop", "transition") == 0
    below = Path("own/secret-shop/result.md").read_text().rsplit("|", 1)[1]
    assert "test users anew" in below
    assert not any(word in below for word in ("seed", "loss", "settings", "epoch"))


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
    assert "sasrec-bce-own-loo-s1-steam diverged and is left out." in text
    assert "| SASRec-BCE" not in text and "| SASRec-SS | Steam | 1 |" in text
    assert "The settings are those the study tuned on Steam, the nearest in inter" in text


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
            text = path.read_text(encoding="utf-8")
            assert "secret" not in text and "u001" not in text and "i001" not in text, path


def test_the_answer_comes_first_and_the_table_holds_the_runs_scores(shop, capsys):
    assert _compare("--arms", "sasrec-ce", "sasrec-bce", "mostpop") == 0
    lines = Path("own/secret-shop/result.md").read_text().splitlines()
    scores = {a: _scores(a)[1] for a in ("sasrec-ce", "sasrec-bce", "mostpop")}
    best = max(scores, key=scores.get)
    name = {"sasrec-ce": "SASRec-CE", "sasrec-bce": "SASRec-BCE", "mostpop": "MostPop"}
    assert lines[0].startswith(f"{name[best]} scored highest on this file, on the test items of ")
    assert "The 95% interval of its difference to " in lines[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines if x.startswith("| ")][1:]
    assert {r[0]: r[4] for r in rows} == {name[a]: f"{v:.4f}" for a, v in scores.items()}
    assert any("hold for these trained models" in x for x in lines)
    assert any(x.startswith("SASRec-CE and SASRec-BCE stopped at a limit, not by") for x in lines)


def test_the_time_is_said_before_the_first_run_and_only_for_runs_to_come(shop, monkeypatch, capsys):
    monkeypatch.setattr(compare, "epoch_seconds", lambda cfg, *a: 100.0 if "ce" in cfg.arm else 40)
    assert _compare("--arms", "sasrec-ce", "sasrec-ss", "mostpop", "--seeds", "1", "2") == 0
    out = capsys.readouterr().out
    said = "an epoch takes about 2 min for SASRec-CE and 40 s for SASRec-SS on this machine"
    assert said in out and out.index(said) < out.index("[batch]")
    assert "all runs may take about 9 min. After a stop" in out  # two seeds, at most two epochs
    assert _compare("--arms", "sasrec-ce", "sasrec-ss", "mostpop", "--seeds", "1", "2") == 0
    assert "an epoch takes" not in capsys.readouterr().out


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
    s = load_splits(Path("own/secret-shop/data"), OWN, "loo")[0]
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

    def wide(cfg, found):  # as if the catalogue held a million items
        return real(cfg, replace(found, full=replace(found.full, n_items=1_000_000)))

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


def test_the_studys_datasets_still_need_their_seed_record(tmp_path):
    """`require_seed_record` passes over a reader's own file and nothing else (METHODS 7.5)."""
    ours = RunConfig(batch="b", dataset=OWN, split="loo", arm="sasrec-ce", seed=1, phase="final")
    batch.require_seed_record(Plan("b", 0, [ours]), tmp_path, None)
    for dataset in ("ml-1m", "video-games", "steam"):
        plan = Plan("b", 0, [ours, replace(ours, dataset=dataset)])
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


@pytest.mark.parametrize(
    "items, per_user, dataset, theirs, far",
    [(3097, 8.1, "video-games", 8.6, False), (3097, 10.9, "steam", 12.4, False),
     (25_000, 40, "steam", 12.4, False), (25_000, 60, "ml-1m", 165.5, False),
     (300, 8.1, "video-games", 8.6, True), (60_000, 12, "steam", 12.4, True)],
)  # fmt: skip
def test_the_nearest_in_interactions_per_user_is_chosen_and_a_far_catalogue_is_said(
    items, per_user, dataset, theirs, far
):
    class Split:
        n_items = items
        meta = {"users": 1000, "interactions": 1000 * per_user}

    used, said = compare.settings(Split, None)
    assert used == (dataset,) and "is a guess" in said[0]
    assert f"the nearest in interactions per user, {theirs} to your {per_user:.1f}." in said[0]
    assert ("far outside the study's 3,416 to 25,612" in said[-1]) is far
    assert compare.settings(Split, "steam")[0] == ("steam",)


def _result(tmp_path, ranks, seeds=1, validation=None, lost=()):
    """The lines of `result` for runs with these test ranks, one list of users per arm. An
    arm's validation score is that of the same ranks, unless `validation` gives it, and the
    runs of `lost`, pairs of arm and seed, diverged."""
    cfgs = [
        RunConfig(batch="compare", dataset=OWN, split="loo", arm=a, seed=s, phase="final")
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

    return compare.result(cfgs, tmp_path, True, Split)


def test_the_first_line_says_who_is_ahead_and_whether_the_interval_excludes_0(tmp_path):
    clear = {"sasrec-ce": [1] * 200, "sasrec-ss": [2] * 200, "mostpop": [9] * 200}
    first = _result(tmp_path / "a", clear)[0]
    assert first == (
        "SASRec-CE scored highest on this file, on the test items of 200 users. The 95% interval "
        "of its difference to SASRec-SS, the next arm, excludes 0."
    )
    luck = np.random.default_rng(0).integers(1, 21, (2, 200))  # two arms of equal skill
    even = {"sasrec-ce": luck[0], "sasrec-bce": luck[1]}
    lines = _result(tmp_path / "b", even)
    assert lines[0].endswith("includes 0, so this file does not separate the two.")
    ahead = {"sasrec-ce": [3] * 50, "sasrec-bce": [1] * 50, "sasrec-ss": [2] * 50}
    first = _result(tmp_path / "c", ahead)[0]
    assert "SASRec-BCE scored highest" in first and "difference to SASRec-CE excludes 0" in first
    order = {"sasrec-ce": 0.3, "sasrec-bce": 0.1, "sasrec-ss": 0.2}  # validation's, not test's
    assert _result(tmp_path / "d", ahead, validation=order)[0] == first


def test_the_table_gives_the_cutoff_its_header_names(tmp_path):
    ranks = {"sasrec-ce": [1, 7, 15, 50], "mostpop": [7, 7, 7, 15]}
    lines = "\n".join(_result(tmp_path, ranks)).splitlines()
    rows = [[c.strip() for c in x.split("|")] for x in lines if x.startswith("|")]
    at = rows[0].index("Test HR@10")
    assert {r[1]: r[at] for r in rows[2:]} == {"SASRec-CE": "0.5000", "MostPop": "0.7500"}


def test_the_first_line_says_what_the_table_says_when_there_are_too_few_hits(tmp_path):
    lines = _result(tmp_path, {"sasrec-ce": [1] * 50, "mostpop": [11] * 50})
    assert any("| no interval: too few hits |" in x for x in lines)
    assert lines[0].endswith("There are too few hits to separate it from MostPop, the next arm.")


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
