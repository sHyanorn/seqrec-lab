"""`seqrec lists`: ten items for each customer as a CSV, for a shop without a server.

`seqrec lists EXPORT FILE...` takes them from the directory that `seqrec export-model` wrote
(D112). It reads the directory as docs/EXPORT.md asks of a server, with NumPy and ONNX Runtime,
and needs no PyTorch. `seqrec lists FILE... --model bm25` fits one of the simple models of
`seqrec compare` to the files and takes them from it (D113).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from seqrec.data.own import BadFile, parse_time, read_files, read_for_sale
from seqrec.data.preprocess import build_log
from seqrec.data.registry import OWN, SPECS
from seqrec.runner.config import WHOLE, RunConfig

HISTORY = 500  # the most events of a customer that recserve reads for a request
TOP = 10
HALF = 0.5  # with a smaller share of rows on known items no list is written unasked (D114)


def top(score: np.ndarray, history: Sequence[int]) -> list[int]:
    """The ids of the highest scores without those of `history`, equal scores by id."""
    score = score.astype(np.float64)
    score[[0, *history]] = -np.inf
    return np.lexsort((np.arange(len(score)), -score))[:TOP].tolist()


class Exported:
    """The files of a directory, read with NumPy and ONNX Runtime."""

    def __init__(self, path: Path, window: int):
        import onnxruntime as ort

        self.window = window
        self.vectors = np.load(path / "items.npy")
        self.ids = ["", *(path / "items.ids").read_bytes().decode().removesuffix("\n").split("\n")]
        self.place = {raw: i for i, raw in enumerate(self.ids) if i}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        model = (path / "user_encoder.onnx").read_bytes()
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def history(self, raw: Sequence[str]) -> list[int]:
        """Ids of raw items. One without a vector gets the id after the last, as from a server
        whose list goes on with items that this one lacks."""
        return [self.place.get(r, len(self.ids)) for r in raw]

    def encode(self, history: Sequence[int]) -> np.ndarray:
        seq = np.zeros((1, self.window), dtype=np.int64)
        if history := history[-self.window :]:
            seq[0, -len(history) :] = history
        return self.session.run(["user_emb"], {"item_seq": seq})[0][0]

    def score(self, events: Sequence[str]) -> np.ndarray | None:
        """The score of each item for a customer of these events, None where the encoder read no
        item with a vector."""
        user = self.encode(self.history(events))
        return self.vectors @ user if user.any() else None


def checked(export: Path) -> dict:
    """The manifest of a directory whose files all have the checksums it gives (D114)."""
    try:
        manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
        sums = manifest["sha256"]
    except (OSError, ValueError, KeyError):
        raise BadFile(f"{export} is no directory that `seqrec export-model` wrote") from None
    for name in dict.fromkeys(("items.ids", "items.npy", "user_encoder.onnx", *sums)):
        path = export / name
        if not path.is_file():
            raise BadFile(f"{path} is missing, so no list is written: export the model again")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sums.get(name):
            raise BadFile(f"{path} is not the file that manifest.json has the checksum of, so no "
                          "list is written: export the model again")  # fmt: skip
    return manifest


class Fitted:
    """One of the simple models of `compare`, fitted to every row of the files after the same
    k-core and without repeats, and read as `compare` reads it (D113), with the setting that
    `compare` keeps on these rows (D123)."""

    def __init__(self, model: str, df: pd.DataFrame, core: int, log):
        import torch

        from seqrec import models  # noqa: F401  registers the arms
        from seqrec.runner import compare
        from seqrec.runner.export_model import all_rows, sequences
        from seqrec.runner.run import ARMS

        events = build_log(df)
        try:
            full, self.ids = sequences(events, core)
        except compare.Stop as err:
            raise BadFile(str(err)) from err
        train, host = all_rows(full), torch.device("cpu")
        kind = compare.KIND[core]
        tried = [RunConfig(compare.BATCH, OWN, kind, model, 1, "final", params=p)
                 for p in compare.TRIED.get(model, [{}])]  # fmt: skip
        need = max(compare.needed_bytes(c, train)[0] for c in tried)
        free = compare.free_bytes(host)
        if free is not None and need > free:  # as `compare` checks (D127)
            raise BadFile(f"{model} may take {compare._gib(need)} for {train.n_items:,} items, "
                          f"with {compare._gib(free)} free: take another --model, or fit it to "
                          "fewer rows with --since")  # fmt: skip
        params, said = compare.kept_setting(model, events, kind)
        if said:
            log(said)
        self.place = {raw: i for i, raw in enumerate(self.ids) if i}
        self.name, self.tensor = model, torch.tensor
        self.last = 0 if model in WHOLE else SPECS[OWN].max_len  # 0: the whole history
        self.model = ARMS[model](replace(tried[0], params=params), train, host)

    def score(self, events: Sequence[str]) -> np.ndarray | None:
        """The score of each item for a customer of these events, None where the model knows none
        of them. Best sellers need no event. An item without a similarity to any of the events
        has no place in a list of BM25 or EASE: it scores as item 0 does, which nobody bought."""
        history = [*dict.fromkeys(self.place[r] for r in events if r in self.place)]
        if not history and self.name != "mostpop":
            return None
        inputs = self.tensor([history[-self.last :] or [0]])
        score = self.model.score(inputs)[0].numpy().astype(np.float64)
        return np.where(score != score[0], score, -np.inf) if self.name in WHOLE else score


def histories(
    df: pd.DataFrame, users: Sequence[str], last: int | None = HISTORY
) -> dict[str, list[str]]:
    """The latest events of each of these users as a server holds them, or all of them: raw item
    ids, oldest first, one for each event, repeats and unknown items among them."""
    rows = df[df["user"].isin(users)].drop_duplicates(["user", "item", "ts"])
    rows = rows.sort_values(["user", "ts", "row"], kind="stable")
    kept = slice(-last if last else None, None)
    return {u: g.tolist()[kept] for u, g in rows.groupby("user", sort=False)["item"]}


def write_lists(
    paths: Sequence[Path], out: Path, flags: dict[str, str | None], model: str | None = None,
    core: int = 5, since: str | None = None, anyway: bool = False, for_sale: Path | None = None,
    log=lambda line: print(f"[lists] {line}"),
) -> None:  # fmt: skip
    """The command. Each customer of the files gets the items with the highest scores, without
    any that the files have them buying. Without `model` the first path is the directory of an
    exported one, whose files must be on its items for at least HALF of their rows, or `anyway`.
    With `model`, `since` leaves older rows out of the fit; they still count as bought. With
    `for_sale` only the items of that file are listed (D117)."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # read when ONNX Runtime loads
    if not model:
        export, *paths = paths
        source = Exported(export, checked(export)["max_seq_len"])
    after = parse_time(since) if since else (0, "")
    if after is None:
        raise BadFile(f"--since {since!r} is no time; write 2024-01-31")
    sale = read_for_sale(for_sale, flags) if for_sale else None
    out.parent.mkdir(parents=True, exist_ok=True)
    df = read_files(paths, flags, out.parent, None, log)
    if model:
        source = Fitted(model, df[df["ts"] >= after[0]], core, log)
    known = df["item"].isin(source.place)
    everyone, share = df["user"].nunique(), known.mean()
    log(f"{known.sum():,} of {len(df):,} rows ({share:.1%}) are on items that the model knows, and "
        f"{df.loc[known, 'user'].nunique():,} of {everyone:,} customers bought one")  # fmt: skip
    if not (model or anyway or share >= HALF):
        raise BadFile(f"only {share:.1%} of the rows are on items that the model knows, so no list "
                      "is written: this may not be the shop it was trained on. If it is, --anyway "
                      "writes them")  # fmt: skip
    listed = np.ones(len(source.ids), dtype=bool)
    if sale is not None:
        listed = np.isin(source.ids, [*sale])
        if not listed.any():
            raise BadFile(f"{for_sale}: the model knows none of the {len(sale):,} items for sale, "
                          "so no list is written. Do both files write the ids alike?")  # fmt: skip
        unsold = len(sale.difference(df["item"]))
        log(f"{for_sale}: {len(sale):,} items for sale, {unsold:,} of them in no order and "
            f"{len(sale) - unsold - listed.sum():,} more that the model does not know. The lists "
            f"hold the other {listed.sum():,} only")  # fmt: skip
    users = short = 0
    part = out.with_name(f"{out.name}.part")  # renamed when it is whole (D114)
    try:
        with part.open("w", encoding="utf-8", newline="") as f:
            rows = csv.writer(f, lineterminator="\n")
            rows.writerow(["user", "rank", "item", "score"])
            for user, events in histories(df, df["user"].unique(), None).items():
                if (score := source.score(events)) is None:
                    continue
                score = np.where(listed, score, -np.inf)
                seen = {0, *(source.place[r] for r in events if r in source.place)}
                best = [i for i in top(score, [*seen]) if i not in seen and score[i] > -np.inf]
                if not best:
                    continue
                users, short = users + 1, short + (len(best) < TOP)
                rows.writerows(
                    (user, n, source.ids[i], f"{score[i]:.4f}") for n, i in enumerate(best, 1)
                )
        if not users:
            raise BadFile("the model knows no item that a customer bought, so no list is written. "
                          "Was it trained on this shop?")  # fmt: skip
        part.replace(out)
    except OSError as err:
        raise BadFile(f"{out} is not written, and an earlier one is as it was: {err}") from err
    finally:
        part.unlink(missing_ok=True)
    fewer = f"; {short:,} of them get fewer, the model has no more" if short else ""
    log(f"{TOP} items for each of {users:,} customers in {out}{fewer}")
    if users < everyone:
        log(f"{everyone - users:,} customers have no list: the model knows none of their latest "
            "items or has none left. `--model mostpop` writes them best sellers")  # fmt: skip
