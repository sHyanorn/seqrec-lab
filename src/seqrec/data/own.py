"""One CSV or Parquet file of a reader's own interactions, for `seqrec compare` (D103).

New here are finding the three columns, reading times in three notations and naming by its line
every row that cannot be used. The rows go on to the study's `build_log` as those of any reader
in `seqrec.data.readers` do.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from seqrec.data.readers import REASONS, _finish, _info

# Column names found without a flag, compared in lower case and by letters and digits only.
USUAL = {
    "user": "user userid username customer customerid client clientid visitor visitorid buyer "
    "buyerid member memberid account accountid",
    "item": "item itemid product productid productcode sku asin parentasin article articleid "
    "stockcode movie movieid",
    "time": "time timestamp ts date datetime eventtime createdat orderdate invoicedate "
    "purchasedate purchasetime",
}
NULLS = {"", "null", "none", "nan", "n/a", "na", "<na>"}  # an id that stands for no id
# Times count from 1973-03-03 to 2286: there a number in seconds cannot be one in milliseconds.
FIRST_MS, END_MS = 10**11, 10**13
NOTATIONS = "seconds or milliseconds since 1970, or ISO 8601 such as 2024-12-31T18:05:00Z"
WIDTH, UNUSABLE, BEFORE = "wrong number of columns", "unusable time", "before --since"
CHECK_EVERY = 1_000_000  # rows between two calls of `check`


class BadFile(ValueError):
    """The file cannot be used as it is; the message says what to change."""


def parse_time(text: str) -> tuple[int, str] | None:
    """Milliseconds since 1970 and the notation they were written in; None for any other text.
    An ISO time without an offset is taken as UTC."""
    try:
        number = float(text)
    except ValueError:
        try:
            when = dt.datetime.fromisoformat(text.strip())
        except ValueError:
            return None
        when = when if when.tzinfo else when.replace(tzinfo=dt.UTC)
        ms, notation = round(when.timestamp() * 1000), "ISO 8601"
    else:
        seconds = FIRST_MS / 1000 <= number < END_MS / 1000
        ms = round(number * 1000) if seconds else number
        notation = "seconds" if seconds else "milliseconds"
    return (int(ms), notation) if FIRST_MS <= ms < END_MS else None


def _plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def find_columns(header: list[str], flags: dict[str, str | None]) -> dict[str, int]:
    """The place of the user, item and time column: the one a flag names, or the only one with
    a usual name."""
    found, there = {}, f"the file's columns are: {', '.join(header)}"
    for role, usual in USUAL.items():
        flag = flags.get(role)
        if flag is not None:
            at = [i for i, h in enumerate(header) if h == flag]
        else:
            at = [i for i, h in enumerate(header) if _plain(h) in usual.split()]
        if len(at) != 1:
            named = ", ".join(header[i] for i in at) or "none"
            what = f"no single column {flag!r}" if flag else f"no single {role} column ({named})"
            raise BadFile(f"{what}; name it with --{role} COLUMN; {there}")
        found[role] = at[0]
    if len(set(found.values())) < 3:
        raise BadFile(f"user, item and time need three columns; {there}")
    return found


Records = Iterator[tuple[str, list[str]]]  # the line or lines of a record, and its fields


def _csv_records(path: Path) -> tuple[list[str], Records]:
    opened = gzip.open if path.suffix == ".gz" else open
    f = opened(path, "rt", encoding="utf-8-sig", newline="")
    first = f.readline()
    f.seek(0)
    reader = csv.reader(f, delimiter=max(",;\t|", key=first.count))

    def records() -> Records:
        with f:
            begin = reader.line_num + 1
            for row in reader:
                end = reader.line_num
                yield (str(end) if begin == end else f"{begin}-{end}"), row
                begin = end + 1

    return next(reader, []), records()


def _parquet_records(path: Path) -> tuple[list[str], Records]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        raise BadFile(
            "reading Parquet needs pyarrow, which the study does not use; run "
            f"`uv run --with pyarrow seqrec compare {path}`"
        ) from None
    file = pq.ParquetFile(path)
    header = file.schema_arrow.names

    def records() -> Records:
        row = 0
        for batch in file.iter_batches():
            for fields in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                row += 1
                yield str(row), ["" if v is None else str(v) for v in fields]

    return header, records()


def read_own(
    path: Path,
    flags: dict[str, str | None],
    bad_rows: Path,
    since: int = FIRST_MS,
    check: Callable[[int], None] = lambda rows: None,
) -> tuple[pd.DataFrame, dict]:
    """The file as a table of (user, item, ts, row), ids as the text they are and times in
    milliseconds, and what was read. A row that cannot be used is counted under its reason and
    listed with its line in `bad_rows`; one from before `since` is counted. `check` is called
    with the number of rows kept, now and then while reading."""
    try:
        header, records = (_parquet_records if path.suffix == ".parquet" else _csv_records)(path)
        at = find_columns(header, flags)
        return _read(records, header, at, bad_rows, since, check)
    except UnicodeDecodeError as err:
        raise BadFile(f"the file is not UTF-8 text ({err.reason}); save it as UTF-8") from err
    except csv.Error as err:
        raise BadFile(f"the file is no readable CSV: {err}") from err


def _read(records, header, at, bad_rows, since, check) -> tuple[pd.DataFrame, dict]:
    u, i, t = at["user"], at["item"], at["time"]
    users: dict[str, int] = {}
    items: dict[str, int] = {}
    codes, ts = {"user": array("q"), "item": array("q")}, array("q")
    skipped, notations, first_lines = Counter(), Counter(), defaultdict(list)
    rows, unusable = 0, None
    bad_rows.parent.mkdir(parents=True, exist_ok=True)
    with bad_rows.open("w", encoding="utf-8", newline="") as f:
        listed = csv.writer(f, lineterminator="\n")
        listed.writerow(["line", "reason", "value"])

        def bad(line: str, reason: str, value: str = "") -> None:
            skipped[reason] += 1
            listed.writerow([line, reason, value])
            if len(first_lines[reason]) < 5:
                first_lines[reason].append(line)

        def code(known: dict[str, int], text: str) -> int | None:
            if (found := known.get(text)) is None and text.strip().lower() not in NULLS:
                found = known[text] = len(known)
            return found

        for line, row in records:
            rows += 1
            if len(row) != len(header):
                bad(line, WIDTH, f"{len(row)}, not {len(header)}")
                continue
            user, item = code(users, row[u]), code(items, row[i])
            if user is None or item is None:
                bad(line, REASONS[0] if user is None else REASONS[1])
                continue
            time = parse_time(row[t])
            if time is None:
                blank = row[t].strip().lower() in NULLS
                bad(line, REASONS[2] if blank else UNUSABLE, row[t])
                unusable = unusable or (None if blank else f"line {line}: {row[t]!r}")
                continue
            if time[0] < since:
                skipped[BEFORE] += 1
                continue
            notations[time[1]] += 1
            codes["user"].append(user)
            codes["item"].append(item)
            ts.append(time[0])
            if len(ts) % CHECK_EVERY == 0:
                check(len(ts))
    if not ts:
        reasons = ", ".join(f"{k} {n:,}" for k, n in skipped.items()) or "the file has no rows"
        hint = f"; times are read as {NOTATIONS}, not as {unusable}" if unusable else ""
        raise BadFile(f"no row can be used: {reasons}{hint}")
    check(len(ts))

    def text(known: dict[str, int], role: str) -> np.ndarray:
        return np.array(list(known), dtype=object)[np.frombuffer(codes[role], dtype=np.int64)]

    df = _finish(text(users, "user"), text(items, "item"), np.frombuffer(ts, dtype=np.int64))
    names = {role: header[place] for role, place in at.items()}
    return df, _info(rows, dict(skipped)) | {
        "columns": names, "notations": dict(notations), "lines": dict(first_lines),
    }  # fmt: skip
