"""Readers that turn each raw file into a table of (user, item, ts, row).

`row` is the line order in the source file and breaks timestamp ties (METHODS 2.3).
Users and items are kept as strings so that every dataset is handled the same way.
"""

from __future__ import annotations

import ast
import datetime as dt
import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_EPOCH = dt.date(1970, 1, 1)


REASONS = ("no user", "no item", "no time")  # why a row is skipped, in the order they are read


def _complete(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows with an empty user, item or timestamp; return the rest and the number dropped
    for each reason, a row counting once, for the first that applies."""
    skipped = {}
    for column, reason in zip(columns, REASONS, strict=True):
        blank = df[column].isna() | (df[column] == "")
        skipped[reason] = int(blank.sum())
        df = df[~blank]
    return df, skipped


def _info(rows_read: int, skipped: dict[str, int]) -> dict:
    """What a reader reports: rows read, rows skipped, and the skipped ones by reason."""
    return {"rows_read": rows_read, "rows_skipped": sum(skipped.values()), "skipped": skipped}


def _finish(user, item, ts) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user": pd.Series(user, dtype=str),
            "item": pd.Series(item, dtype=str),
            "ts": np.asarray(ts, dtype=np.int64),
            "row": np.arange(len(ts), dtype=np.int64),
        }
    )


def read_movielens_1m(path: Path) -> tuple[pd.DataFrame, dict]:
    with zipfile.ZipFile(path) as z, z.open("ml-1m/ratings.dat") as f:
        text = f.read().decode("latin-1")
    df = pd.read_csv(
        io.StringIO(text.replace("::", "\t")),
        sep="\t",
        header=None,
        names=["user", "item", "rating", "ts"],
        dtype={"user": str, "item": str},
    )
    return _finish(df["user"], df["item"], df["ts"]), _info(len(df), {})


def read_movielens_20m(path: Path) -> tuple[pd.DataFrame, dict]:
    columns = ["userId", "movieId", "timestamp"]
    with zipfile.ZipFile(path) as z, z.open("ml-20m/ratings.csv") as f:
        raw = pd.read_csv(f, usecols=columns, dtype=str)
    df, skipped = _complete(raw, columns)
    out = _finish(df["userId"], df["movieId"], df["timestamp"].astype(np.int64))
    return out, _info(len(raw), skipped)


def read_steam(path: Path, log=print) -> tuple[pd.DataFrame, dict]:
    """Steam reviews are Python dict literals, one per line; the date has day resolution.

    Malformed lines and records without username, product or date are skipped and counted.
    """
    users, items, days = [], [], []
    skipped = {"malformed line": 0} | dict.fromkeys(REASONS, 0)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                record = ast.literal_eval(line)
                user, item = record.get("username"), record.get("product_id")
                date = record.get("date")
                day = (dt.date.fromisoformat(date) - _EPOCH).days if date else None
            except (ValueError, SyntaxError, AttributeError, TypeError):
                skipped["malformed line"] += 1
                if skipped["malformed line"] <= 5:
                    log(f"[data] steam: skipping malformed line {n}")
                continue
            missing = [r for r, x in zip(REASONS, (user, item, date), strict=True) if not x]
            if missing:
                skipped[missing[0]] += 1
                continue
            users.append(user)
            items.append(item)
            days.append(day)
            if n % 1_000_000 == 0:
                log(f"[data] steam: {n:,} lines")
    return _finish(users, items, days), _info(len(days) + sum(skipped.values()), skipped)


def read_amazon_2023(path: Path) -> tuple[pd.DataFrame, dict]:
    columns = ["user_id", "parent_asin", "timestamp"]
    raw = pd.read_csv(path, usecols=columns, dtype=str)
    df, skipped = _complete(raw, columns)
    out = _finish(df["user_id"], df["parent_asin"], df["timestamp"].astype(np.int64))
    return out, _info(len(raw), skipped)


READERS = {
    "ml-1m": read_movielens_1m,
    "ml-20m": read_movielens_20m,
    "steam": read_steam,
    "video-games": read_amazon_2023,
    "toys-and-games": read_amazon_2023,
}
