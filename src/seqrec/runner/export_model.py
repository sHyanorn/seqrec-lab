"""`seqrec export-model FILE...`: the loss that `seqrec compare` ranked first, trained on every
order of the files and written for a server (D105).

It reads the comparison's directory for the loss, its settings and its number of epochs, and
writes `export/<version>/` there: item ids, item vectors, a user encoder in ONNX, a manifest
and golden cases. docs/EXPORT.md says what each holds and what a server does with them. Before
the directory gets its name, the lists it gives with ONNX Runtime are compared with those of
the trained network. After a stop the same command goes on from the last whole epoch, which
`export/<run>.pt` keeps until then.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import time
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from seqrec.analysis.report import ARM_NAMES, DATASET_NAMES
from seqrec.data.invariants import check_interactions
from seqrec.data.own import FIRST_MS, BadFile, by_event, parse_time, read_own
from seqrec.data.preprocess import Interactions, Log, build_log, csr_from_sorted, kcore_mask, remap
from seqrec.data.registry import OWN, OWN_SPLITS, SPECS
from seqrec.data.splits import TrainSplit, select
from seqrec.data.store import log_path
from seqrec.models.sasrec import OBJECTIVES
from seqrec.runner.compare import Stop, epoch_seconds, read_summary, scores
from seqrec.runner.config import RunConfig, load_plan
from seqrec.runner.run import (
    ARMS,
    PROGRESS_EVERY_S,
    _rng_state,
    _save_atomic,
    _set_rng_state,
    duration,
    git_commit,
    run_dir_of,
    seed_everything,
)

# Why the other arms of `compare` cannot be exported: a server multiplies two vectors.
NO_PRODUCT = {
    "bert4rec": "its score adds a bias for each item to the product of the two vectors",
    "mostpop": "it has no vectors, and a server's list of best sellers does the same",
    "transition": "it has no vectors, and a server's counts of items bought together do the same",
}
HISTORY = 500  # the most events of a customer that recserve reads for a request
WINDOW = 4  # events the encoder takes for each item it reads: room for repeats and unknown items
TOP = 10
TOLERANCE = 1e-4  # recserve's on a user vector, and here also on the scores of items that swap
CHECKED = 1000  # customers whose lists are compared before the directory gets its name
GOLDEN = 20
OPSET = 17


def choice(out: Path, arm: str | None, log) -> tuple[RunConfig, int]:
    """A run of the arm that scored highest in the comparison in `out`, or of `arm`, and the
    number of epochs to train it for: the median of the best epochs of its seeds."""
    plan, runs_dir = out / "plan.toml", out / "runs"
    if not plan.exists():
        raise Stop(f"{out} holds no comparison: run `seqrec compare` first, or name its --dir")
    cfgs = load_plan(plan).runs
    if any(c.split not in OWN_SPLITS for c in cfgs):
        raise Stop(f"the comparison in {out} asked for a user's last row, as an earlier version "
                   "did (D106); run it again with another --dir")  # fmt: skip
    if not all((run_dir_of(c, runs_dir) / "summary.json").exists() for c in cfgs):
        raise Stop(f"the comparison in {out} has not finished; run it again")
    trained = [c for c in cfgs if read_summary(c, runs_dir)["status"] == "trained"]
    tested = all((run_dir_of(c, runs_dir) / "test.json").exists() for c in trained)
    summaries, _, score, _ = scores(cfgs, runs_dir, tested)
    best = next(iter(score))
    if arm is None and best in NO_PRODUCT:
        rest = next((a for a in score if a in OBJECTIVES), None)
        more = "the comparison has no other arm"
        if rest:
            more = f"the highest that can is {ARM_NAMES[rest]}, {score[rest]:.4f}: --arm {rest}"
        raise Stop(f"{ARM_NAMES[best]} scored highest, NDCG@10 {score[best]:.4f}, and cannot be "
                   f"exported: {NO_PRODUCT[best]}; {more}")  # fmt: skip
    arm = arm or best
    if arm not in score:
        raise Stop(f"the comparison in {out} has no scores of {arm}, only of {', '.join(score)}")
    cfg = next(c for c in trained if c.arm == arm)
    ends = [(s["best_epoch"] + 1, s["epochs"]) for s in summaries[arm]]
    epochs = statistics.median_low([e for e, _ in ends])
    log(f"{ARM_NAMES[arm]}, NDCG@10 {score[arm]:.4f} on {'test' if tested else 'validation'} data, "
        f"with the settings of {DATASET_NAMES[cfg.tag]}, for {epochs} epochs: the best of each "
        f"seed was {', '.join(f'{e} of {n}' for e, n in ends)}")  # fmt: skip
    return cfg, epochs


def read(files: Sequence[Path], flags: dict, out: Path, since: str | None, log) -> pd.DataFrame:
    """The rows of all files, equal times in the order of their event ids. Bad rows are listed
    in a file each."""
    after = parse_time(since) if since else (FIRST_MS, "")
    if after is None:
        raise Stop(f"--since {since!r} is no time; write 2024-01-31")
    parts = []
    for n, path in enumerate(files, 1):
        if not path.is_file():
            raise Stop(f"there is no file {path}")
        bad = out / f"bad-rows-export-{n}.csv"
        try:
            df, info = read_own(path, flags, bad, after[0])
        except BadFile as err:
            raise Stop(f"{path}: {err}") from err
        skipped = ", ".join(f"{k} {v:,}" for k, v in info["skipped"].items()) or "none"
        log(f"{path}: {info['rows_read']:,} rows read; skipped: {skipped}"
            + (f", listed in {bad}" if info["lines"] else ""))  # fmt: skip
        parts.append(df)
    return by_event(pd.concat(parts, ignore_index=True))


def sequences(df: pd.DataFrame, core: int) -> tuple[Interactions, list[str]]:
    """Every row as `compare` prepares it, repeats removed and the k-core kept, with nothing
    held out; and the raw id of each item, the first at place 1."""
    log = build_log(df)
    keep = kcore_mask(log.user, log.item, core)
    kept = np.unique(log.item[keep])
    if len(kept) < TOP:
        raise Stop(f"{len(kept)} items are left after the {core}-core, and a list has {TOP}")
    items = remap(log.item[keep], kept, start=1)
    full = csr_from_sorted(log.user[keep], items, log.ts[keep], len(kept))
    check_interactions(full, core)
    ids = ["", *log.item_keys[kept].tolist()]
    if bad := next((i for i in ids if "\n" in i), None):
        raise Stop(
            f"the item id {bad!r} holds a line break, which a list with one id a line cannot"
        )
    return full, ids


def coverage(df: pd.DataFrame, ids: list[str]) -> str:
    """How much of the shop the vectors cover."""
    known = df["item"].isin(ids[1:])
    items, users = df["item"].nunique(), df["user"].nunique()
    without, strangers = items - len(ids) + 1, users - df.loc[known, "user"].nunique()
    return (
        f"{without:,} of {items:,} items have no vector, {without / items:.1%} of the items and "
        f"{1 - known.mean():.1%} of the rows; {strangers:,} of {users:,} customers bought "
        "none that has one"
    )


def fit(cfg: RunConfig, train: TrainSplit, epochs: int, device: torch.device, last: Path, log):
    """The arm trained on `train` for a fixed number of epochs, since nothing is held out. The
    state after each epoch is kept in `last`, from which the same command goes on."""
    pace = epoch_seconds(cfg, train, device)
    seed_everything(cfg.seed)
    model = ARMS[cfg.arm](cfg, train, device)
    run, done = [cfg.to_json(), epochs, train.fingerprint], 0
    if last.exists() and (saved := torch.load(last, weights_only=False))["run"] == run:
        model.load_state_dict(saved["model"])
        _set_rng_state(saved["rng"])
        done = saved["epoch"]
        log(f"going on after epoch {done}")
    log(f"an epoch takes about {duration(pace)} on this machine, the {epochs - done} to train "
        f"about {duration(pace * (epochs - done))}")  # fmt: skip
    start = said = time.perf_counter()
    for epoch in range(done, epochs):
        loss = model.train_epoch(train, epoch)["loss"]
        if not math.isfinite(loss):
            raise Stop(f"training diverged in epoch {epoch + 1}")
        state = {"run": run, "epoch": epoch + 1, "model": model.state_dict(), "rng": _rng_state()}
        _save_atomic(state, last)
        if (now := time.perf_counter()) - said >= PROGRESS_EVERY_S:
            pace, said = (now - start) / (epoch + 1 - done), now
            log(f"epoch {epoch + 1} of {epochs}; {duration(pace)} per epoch, "
                f"{duration(pace * (epochs - epoch - 1))} left")  # fmt: skip
    model.net.cpu().eval()
    return model


class Encoder(torch.nn.Module):
    """The user vector of the latest events of a customer: (B, W) item ids, oldest first and
    left-padded with 0, as a server keeps them. Its first steps do what the training data went
    through: ids without a vector are left out, of a repeated item the earliest stays, and the
    last `length` that remain are read. Where none remains the vector is zero."""

    def __init__(self, net: torch.nn.Module, n_items: int, length: int):
        super().__init__()
        self.net, self.n_items, self.length = net, n_items, length

    def forward(self, item_seq: torch.Tensor) -> torch.Tensor:
        place = torch.arange(1, item_seq.shape[1] + 1)
        earlier = (item_seq[:, :, None] == item_seq[:, None, :]) & (place[:, None] > place)
        keep = (item_seq > 0) & (item_seq <= self.n_items) & ~earlier.any(-1)
        last = (place * keep).topk(self.length, dim=1).values.flip(1)  # 0 where there are fewer
        ids = torch.where(last > 0, item_seq.gather(1, (last - 1).clamp(min=0)), 0)
        return self.net(ids)[:, -1] * (ids[:, -1:] > 0)


def read_by_training(history: list[int], n_items: int, length: int) -> list[int]:
    """What `Encoder` reads of a history, written a second time to check it."""
    return list(dict.fromkeys(i for i in history if 0 < i <= n_items))[-length:]


def top(score: np.ndarray, history: Sequence[int]) -> list[int]:
    """The ids of the highest scores without those of `history`, equal scores by id."""
    score = score.astype(np.float64)
    score[[0, *history]] = -np.inf
    return np.lexsort((np.arange(len(score)), -score))[:TOP].tolist()


def same_list(score: np.ndarray, got: Sequence[int], want: Sequence[int]) -> bool:
    """Whether `got` is the list `want`. At a place where they differ, the two items' scores by
    the network must lie less than TOLERANCE apart."""
    return len(got) == len(want) == len(set(got)) and all(
        a == b or abs(float(score[a]) - float(score[b])) < TOLERANCE
        for a, b in zip(got, want, strict=True)
    )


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


def check(files: Exported, model, ids: list[str], raw: dict[str, list[str]], length: int) -> dict:
    """The largest difference between the user vectors of the files and of the network, and the
    number of lists that differ, over the customers of `raw`. The network gets what training
    would have made of each history, with the ids it was trained with."""
    n, place = len(ids) - 1, {r: i for i, r in enumerate(ids) if i}
    largest, differ, swapped, compared = 0.0, 0, 0, 0
    for events in raw.values():
        history = [place.get(r, 0) for r in events]
        shown = read_by_training(history[-files.window :], n, length)
        inputs = torch.zeros((1, length), dtype=torch.int64)
        if shown:
            inputs[0, -len(shown) :] = torch.tensor(shown)
        with torch.no_grad():
            want = model.net(inputs)[0, -1].numpy() if shown else np.zeros(files.vectors.shape[1])
        served = files.history(events)
        got = files.encode(served)
        largest = max(largest, float(np.abs(got - want).max()))
        seen = {i for i in history if i}
        if not shown or n - len(seen) < TOP:
            continue
        compared += 1
        score = model.score(inputs)[0].numpy()
        by_network = top(score, seen)
        # The items of the files' list by their raw ids, so that a wrong id shows.
        by_files = [place.get(files.ids[i], 0) for i in
                    top(files.vectors @ got, [i for i in served if i <= n])]  # fmt: skip
        differ += not same_list(score, by_files, by_network)
        swapped += by_files != by_network
    return {"customers": len(raw), "lists": compared, "largest_user_emb_difference": largest,
            "lists_that_differ": differ, "lists_with_a_swap": swapped - differ}  # fmt: skip


def golden_cases(files: Exported, raw: dict[str, list[str]]) -> list[dict]:
    """Histories with the user vector and the list that the files give for them."""
    cases = []
    for events in raw.values():
        history = [i for i in files.history(events) if i < len(files.ids)]
        if not history or len(files.ids) - 1 - len(set(history)) < TOP:
            continue
        user = files.encode(history)
        score = files.vectors.astype(np.float64) @ user.astype(np.float64)
        cases.append({"history": history, "history_raw": [files.ids[i] for i in history],
                      "user_emb": user.tolist(), "top10": top(score, history)})  # fmt: skip
    return cases


def write_encoder(encoder: Encoder, window: int, path: Path) -> None:
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the exporter that needs no further package is deprecated
        torch.onnx.export(
            encoder.eval(), (torch.zeros((1, window), dtype=torch.int64),), str(path),
            input_names=["item_seq"], output_names=["user_emb"], opset_version=OPSET, dynamo=False,
        )  # fmt: skip


def _dump(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # the same bytes on every system


def export_model(
    paths: Sequence[Path],
    out: Path,
    device: torch.device,
    flags: dict[str, str | None],
    arm: str | None = None,
    seed: int | None = None,
    since: str | None = None,
    log=lambda line: print(f"[export-model] {line}"),
) -> Path:
    """The command; returns the directory it wrote."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # read when ONNX Runtime loads
    try:
        import onnx
        import onnxruntime
    except ModuleNotFoundError as err:
        raise Stop(f"{err}; `uv sync --locked`, with your --extra, installs it") from err
    commit = git_commit()
    cfg, epochs = choice(out, arm, log)
    df = read(paths, flags, out, since, log)
    core = OWN_SPLITS[cfg.split]
    full, ids = sequences(df, core)
    log(f"training on {full.n_users:,} customers, {full.n_items:,} items and "
        f"{len(full.items):,} rows, after the {core}-core and without repeats")  # fmt: skip
    log(coverage(df, ids))
    newest = int(df["ts"].max())
    seen = int(Log.load(log_path(out / "data", OWN), keys=False).ts.max())
    if seen > newest:
        log(f"the comparison, which chose the loss, read rows up to {_day(seen)}, after the last "
            f"of these files, {_day(newest)}: train_cutoff_ts is the later time")  # fmt: skip

    owner = np.repeat(np.arange(full.n_users), full.lengths())
    train = TrainSplit(
        full.n_items, select(full, owner, np.ones(len(owner), dtype=bool), full.n_users)
    )
    length = min(SPECS[cfg.tag].max_len, int(full.lengths().max()) - 1)
    window = max(length, min(WINDOW * length, HISTORY))
    cfg = replace(cfg, seed=cfg.seed if seed is None else seed, max_len=length)
    last = out / "export" / f"{cfg.run_id}.pt"
    last.parent.mkdir(exist_ok=True)
    model = fit(cfg, train, epochs, device, last, log)
    vectors = model.net.output_table().detach().numpy().astype("<f4", copy=True)
    vectors[0] = 0
    if not (np.isfinite(vectors).all() and vectors[1:].any(1).all()):
        raise Stop("training diverged: an item's vector is zero or not finite")

    part = out / "export" / "part"
    shutil.rmtree(part, ignore_errors=True)  # of a command that was stopped
    part.mkdir(parents=True)
    _dump(part / "items.ids", "".join(f"{i}\n" for i in ids[1:]))
    np.save(part / "items.npy", vectors)
    write_encoder(Encoder(model.net, full.n_items, length), window, part / "user_encoder.onnx")

    files, rng = Exported(part, window), np.random.default_rng(cfg.seed)
    orders = df["user"].value_counts()
    users = np.sort(orders.index.to_numpy(dtype=str))
    drawn = rng.choice(users, min(CHECKED, len(users)), replace=False).tolist()
    found = check(files, model, ids, histories(df, drawn), length)
    if found["largest_user_emb_difference"] > TOLERANCE or found["lists_that_differ"]:
        shutil.rmtree(part)
        raise Stop(f"the files do not give the trained network's lists, so none are kept: {found}")
    longest = orders.sort_index().sort_values(ascending=False, kind="stable").index
    golden = [*dict.fromkeys([*longest[: GOLDEN // 2].tolist(), *drawn])]
    known = histories(df, golden)
    cases = golden_cases(files, {u: known[u] for u in golden})[:GOLDEN]
    if not cases:
        shutil.rmtree(part)
        raise Stop(f"no customer leaves {TOP} of the {full.n_items} items for a list")
    _dump(part / "golden.jsonl", "".join(json.dumps(c, allow_nan=False) + "\n" for c in cases))

    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(part.iterdir())}
    version = hashlib.sha256("".join(k + v for k, v in sums.items()).encode()).hexdigest()[:12]
    manifest = {
        "format_version": 1, "model_version": version, "dataset": out.name,
        "train_cutoff_ts": max(newest, seen), "item_count": full.n_items, "dim": vectors.shape[1],
        "metric": "dot", "normalized": False, "max_seq_len": window, "pad_id": 0,
        "user_encoder": "onnx",
        "build": {
            "seqrec_lab": commit, "arm": cfg.arm, "settings": cfg.tag, "params": cfg.params,
            "seed": cfg.seed, "epochs": epochs, "core": core, "items_read": length,
            "customers": full.n_users, "rows": len(full.items), "newest_ts": newest,
            "comparison_newest_ts": seen, "opset": OPSET, "torch": torch.__version__,
            "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__,
            "check": {"seed": cfg.seed} | found,
        },
        "sha256": sums,
    }  # fmt: skip
    _dump(part / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    path = part.with_name(version)
    if path.exists():  # the same files, from the same command
        shutil.rmtree(path)
    part.rename(path)
    last.unlink()
    log(f"with ONNX Runtime alone the files give the network's lists for {found['lists']:,} of "
        f"{found['lists']:,} customers drawn; user vectors differ by at most "
        f"{found['largest_user_emb_difference']:.1e}")  # fmt: skip
    log(f"the encoder takes a customer's latest {window} events and reads {length} different items")
    log(f"written to {path}")
    return path


def _day(ts: int) -> str:
    return str(np.datetime64(ts, "ms").astype("datetime64[s]")).replace("T", " ")
