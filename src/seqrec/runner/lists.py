"""`seqrec lists EXPORT FILE...`: ten items for each customer as a CSV, from the directory that
`seqrec export-model` wrote (D112).

It is for a shop without a server. It reads the directory as docs/EXPORT.md asks of a server,
with NumPy and ONNX Runtime, and needs no PyTorch.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from seqrec.data.own import BadFile, read_files

HISTORY = 500  # the most events of a customer that recserve reads for a request
TOP = 10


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


def histories(df: pd.DataFrame, users: Sequence[str]) -> dict[str, list[str]]:
    """The latest events of each of these users as a server holds them: raw item ids, oldest
    first, one for each event, repeats and items without a vector among them."""
    rows = df[df["user"].isin(users)].drop_duplicates(["user", "item", "ts"])
    rows = rows.sort_values(["user", "ts", "row"], kind="stable")
    return {u: g.tolist()[-HISTORY:] for u, g in rows.groupby("user", sort=False)["item"]}


def write_lists(
    export: Path, paths: Sequence[Path], out: Path, flags: dict[str, str | None],
    log=lambda line: print(f"[lists] {line}"),
) -> None:  # fmt: skip
    """The command. Each customer of the files gets the items with the highest scores, without
    those of their latest HISTORY events, as a server would answer after the files' last row."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # read when ONNX Runtime loads
    if not (export / "manifest.json").is_file():
        raise BadFile(f"{export} is no directory that `seqrec export-model` wrote")
    manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    files = Exported(export, manifest["max_seq_len"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df = read_files(paths, flags, out.parent, None, log)
    known, users = histories(df, df["user"].unique()), 0
    with out.open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["user", "rank", "item", "score"])
        for user, events in known.items():
            seen = [i for i in files.history(events) if i < len(files.ids)]
            if not seen:
                continue
            users += 1
            score = files.vectors @ files.encode(files.history(events))
            best = [i for i in top(score, seen) if i and i not in seen]
            rows.writerows(
                (user, n, files.ids[i], f"{score[i]:.4f}") for n, i in enumerate(best, 1)
            )
    log(f"{TOP} items for each of {users:,} customers in {out}. {len(known) - users:,} customers "
        "bought nothing that has a vector and are not in it: give them best sellers")  # fmt: skip
