"""One CSV or Parquet file of a reader's own interactions, for `seqrec compare` (D103) and
`seqrec export-model` (D105).

New here are finding the three columns, reading times in three notations and naming by its line
every row that cannot be used. The rows go on to the study's `build_log` as those of any reader
in `seqrec.data.readers` do.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import re
import time
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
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
# A number has the digits of a time since 1970, nine or ten in seconds and thirteen in
# milliseconds, and no time is later than tomorrow: 202112311805 is a calendar time (D103).
FIRST_MS, DAY_MS = 10**11, 86_400_000
NOTATIONS = (
    "seconds since 1970, milliseconds since 1970 in thirteen digits, or ISO 8601 such as "
    "2024-12-31T18:05:00Z, up to tomorrow"
)
WIDTH, UNUSABLE, BEFORE = "wrong number of columns", "unusable time", "before --since"
CHECK_EVERY = 1_000_000  # rows between two calls of `check`
QUANTITY = ("quantity", "qty")  # in a column's name; a number below 0 there is a return (D115)


class BadFile(ValueError):
    """The file cannot be used as it is; the message says what to change."""


def parse_time(text: str) -> tuple[int, str] | None:
    """Milliseconds since 1970 and the notation they were written in; None for any other text.
    An ISO time without an offset is taken as UTC, and a number that begins with 0 is a
    calendar time."""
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
        if text.lstrip().startswith("0"):
            return None
        if 10**8 <= number < 10**10:
            ms, notation = round(number * 1000), "seconds"
        elif 10**12 <= number < 10**13:
            ms, notation = int(number), "milliseconds"
        else:
            return None
    return (ms, notation) if FIRST_MS <= ms < time.time() * 1000 + DAY_MS else None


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


Records = Iterator[tuple[int, int, list[str]]]  # a record's first and last line, its fields


@contextmanager
def _damage(*errors: type[Exception]):
    """Turns the errors of a cut or damaged file into a message."""
    try:
        yield
    except errors as err:
        raise BadFile(
            f"the file cannot be read to its end ({err}); copy or export it again"
        ) from err


def _csv_records(path: Path) -> tuple[list[str], Records]:
    """Strict, so that text after a closing quote, or a quote still open at the end of the
    file, stops the reading: a stray quote would swallow the rows up to the next one."""
    opened = gzip.open if path.suffix == ".gz" else open
    damage = EOFError, zlib.error, gzip.BadGzipFile
    f = opened(path, "rt", encoding="utf-8-sig", newline="")
    with _damage(*damage):
        first = f.readline()
        f.seek(0)
    reader = csv.reader(f, delimiter=max(",;\t|", key=first.count), strict=True)

    def records() -> Records:
        begin = 1
        try:
            with f, _damage(*damage):
                for row in reader:
                    yield begin, reader.line_num, row
                    begin = reader.line_num + 1
        except csv.Error as err:
            if "field limit" in str(err) and reader.line_num == begin:
                raise BadFile(
                    f"line {begin} has a field of more than {csv.field_size_limit():,} characters. "
                    "Export the user, item and time columns only"
                ) from err
            raise BadFile(
                f"the record that begins on line {begin} is no CSV ({err}): a quote in its text "
                "is not doubled. Export the user, item and time columns only, or write each "
                'quote in the text as ""'
            ) from err

    rows = records()
    return next(rows, (1, 1, []))[2], rows


def _parquet_records(path: Path) -> tuple[list[str], Records]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        raise BadFile(
            "reading Parquet needs pyarrow, which the study does not use; run "
            f"`uv run --with pyarrow seqrec compare {path}`"
        ) from None
    damage = pa.ArrowInvalid, OSError
    with _damage(*damage):
        file = pq.ParquetFile(path)
    header = file.schema_arrow.names

    def records() -> Records:
        row = 0
        with _damage(*damage):
            for batch in file.iter_batches():
                for fields in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                    row += 1
                    yield row, row, ["" if v is None else str(v) for v in fields]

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


def _read(records, header, at, bad_rows, since, check) -> tuple[pd.DataFrame, dict]:
    u, i, t = at["user"], at["item"], at["time"]
    users: dict[str, int] = {}
    items: dict[str, int] = {}
    codes, ts = {"user": array("q"), "item": array("q")}, array("q")
    skipped, notations, first_lines = Counter(), Counter(), defaultdict(list)
    rows, unusable = 0, None
    long, long_lines = 0, 0  # records of several lines, and the lines they take
    sizes = [n for n, h in enumerate(header) if any(q in _plain(h) for q in QUANTITY)]
    returned = Counter()
    bad_rows.parent.mkdir(parents=True, exist_ok=True)
    with bad_rows.open("w", encoding="utf-8", newline="") as f:
        listed = csv.writer(f, lineterminator="\n")
        listed.writerow(["line", "reason", "value"])

        def bad(reason: str, value: str = "") -> None:
            line = str(end) if begin == end else f"{begin}-{end}"
            skipped[reason] += 1
            listed.writerow([line, reason, value])
            if len(first_lines[reason]) < 5:
                first_lines[reason].append(line)

        def code(known: dict[str, int], text: str) -> int | None:
            if (found := known.get(text)) is None and text.strip().lower() not in NULLS:
                found = known[text] = len(known)
            return found

        for begin, end, row in records:
            rows += 1
            if end > begin:
                long, long_lines = long + 1, long_lines + end - begin + 1
            if len(row) != len(header):
                bad(WIDTH, f"{len(row)}, not {len(header)}")
                continue
            user, item = code(users, row[u]), code(items, row[i])
            if user is None or item is None:
                bad(REASONS[0] if user is None else REASONS[1])
                continue
            when = parse_time(row[t])
            if when is None:
                blank = row[t].strip().lower() in NULLS
                bad(REASONS[2] if blank else UNUSABLE, row[t])
                unusable = unusable or (None if blank else f"line {end}: {row[t]!r}")
                continue
            if when[0] < since:
                skipped[BEFORE] += 1
                continue
            notations[when[1]] += 1
            returned.update(header[n] for n in sizes if re.match(r"\s*-[\d.]*[1-9]", row[n]))
            codes["user"].append(user)
            codes["item"].append(item)
            ts.append(when[0])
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
        "long": (long, long_lines), "returned": returned,
    }  # fmt: skip


def returns(path: Path, info: dict) -> list[str]:
    """A warning for each column of quantities that holds numbers below 0, with a line of pandas
    that keeps the ids as they are written."""
    lines = (
        "d = pd.read_csv({!r}, dtype=str); d[~d[{!r}].str.startswith('-', na=False)]"
        ".to_csv('kept.csv', index=False)"
    )
    if path.suffix == ".parquet":
        lines = (
            "d = pd.read_parquet({!r}, dtype_backend='pyarrow'); d[~(d[{!r}] < 0).fillna(False)]"
            ".to_parquet('kept.parquet', index=False)"
        )
    return [
        f"WARNING: {n:,} rows have a {name} below 0. A return counts as a purchase here, and so do "
        "postage, discounts and other rows that are no product: take them out first. The returns, "
        f"for example with pandas: {lines.format(str(path), name)}"
        for name, n in info["returned"].items()
    ]


def event_id(user: str, item: str, ts: int) -> int:
    """The number by which recserve, the server of docs/EXPORT.md, orders a user's events of one
    time: the first eight bytes, little-endian, of the SHA-256 of the user, the item, the time
    in milliseconds and the word "rating", each after its length in four bytes."""
    digest = hashlib.sha256()
    for text in (user, item, str(ts), "rating"):
        raw = text.encode()
        digest.update(len(raw).to_bytes(4, "little") + raw)
    return int.from_bytes(digest.digest()[:8], "little")


def by_event(df: pd.DataFrame) -> pd.DataFrame:
    """The table with `row`, which orders a user's rows of one time, taken from their event ids
    and no longer from their places in the file (D105)."""
    tied = df.duplicated(["user", "ts"], keep=False).to_numpy()
    row = np.zeros(len(df), dtype=np.uint64)
    rows = df.loc[tied, ["user", "item", "ts"]].itertuples(index=False)
    row[tied] = np.array([event_id(*r) for r in rows], dtype=np.uint64)
    return df.assign(row=row)


def read_files(
    files: Sequence[Path], flags: dict, out: Path, since: str | None, log
) -> pd.DataFrame:
    """The rows of all files, equal times in the order of their event ids. Bad rows are listed
    in a file each."""
    after = parse_time(since) if since else (FIRST_MS, "")
    if after is None:
        raise BadFile(f"--since {since!r} is no time; write 2024-01-31")
    parts = []
    for n, path in enumerate(files, 1):
        if not path.is_file():
            raise BadFile(f"there is no file {path}")
        bad = out / f"bad-rows-export-{n}.csv"
        try:
            df, info = read_own(path, flags, bad, after[0])
        except BadFile as err:
            raise BadFile(f"{path}: {err}") from err
        skipped = ", ".join(f"{k} {v:,}" for k, v in info["skipped"].items()) or "none"
        log(f"{path}: {info['rows_read']:,} rows read; skipped: {skipped}"
            + (f", listed in {bad}" if info["lines"] else ""))  # fmt: skip
        for line in returns(path, info):
            log(line)
        parts.append(df)
    return by_event(pd.concat(parts, ignore_index=True))
