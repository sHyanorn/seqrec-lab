"""Typed train, validation and test splits (METHODS section 3).

Every sequence keeps `pos`, the index of each element in the full per-user log, so that
invariants can check targets and inputs against the source order. Test data sit behind
`TestHandle` and are reached only through `seqrec.eval.test_access.read_test`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from seqrec.data.preprocess import (
    Interactions,
    Log,
    csr_from_sorted,
    fingerprint,
    kcore_mask,
    remap,
)


@dataclass(frozen=True)
class Sequences:
    indptr: np.ndarray
    items: np.ndarray
    ts: np.ndarray
    pos: np.ndarray  # flat index into the full sequences of the split set

    def __len__(self) -> int:
        return len(self.indptr) - 1

    def lengths(self) -> np.ndarray:
        return np.diff(self.indptr)

    def row(self, i: int) -> np.ndarray:
        return self.items[self.indptr[i] : self.indptr[i + 1]]


def select(full: Interactions, owner: np.ndarray, keep: np.ndarray, n_rows: int) -> Sequences:
    """Rows of `full` where keep is true, grouped into `n_rows` sequences by `owner`.

    `owner` must be non-decreasing over the kept rows, which holds when rows follow
    the user order of `full`.
    """
    idx = np.flatnonzero(keep)
    counts = np.bincount(owner[idx], minlength=n_rows)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return Sequences(indptr, full.items[idx], full.ts[idx], idx.astype(np.int64))


@dataclass(frozen=True)
class TrainSplit:
    n_items: int
    seqs: Sequences
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fingerprint", fingerprint(self.seqs.items, self.seqs.pos))


@dataclass(frozen=True)
class EvalSplit:
    phase: str  # "validation" or "test"
    n_items: int  # the candidates, ids 1..n_items
    inputs: Sequences  # everything before the target; models truncate to their length
    targets: np.ndarray  # item ids; -1 marks an out-of-vocabulary target (always a miss)
    target_ts: np.ndarray
    target_pos: np.ndarray  # flat index of each target in the full sequences
    shuffled: bool = False

    def __len__(self) -> int:
        return len(self.targets)


UNSEAL_PURPOSES = ("read", "check", "transform")


class TestHandle:
    """Sealed container for the test split.

    `unseal` is called only by the logged reader ("read"), the invariant checks ("check")
    and the shuffle transform ("transform"); tests/test_isolation.py enforces this.
    """

    __slots__ = ("__split",)

    def __init__(self, split: EvalSplit):
        self.__split = split

    def unseal(self, purpose: str) -> EvalSplit:
        if purpose not in UNSEAL_PURPOSES:
            raise PermissionError(f"unknown purpose {purpose!r}")
        return self.__split

    def __repr__(self) -> str:
        return "TestHandle(<sealed>)"


class SealedOff(TestHandle):
    """Replaces the test split in tuning runs: any access raises."""

    __slots__ = ()

    def __init__(self) -> None:
        pass

    def unseal(self, purpose: str) -> EvalSplit:
        raise PermissionError("tuning runs cannot access test data")


@dataclass(frozen=True)
class SplitSet:
    kind: str  # "loo", "gts" or a key of OWN_SPLITS
    full: Interactions  # every user's full sequence; -1 marks out-of-vocabulary items
    train: TrainSplit
    validation: EvalSplit
    test: TestHandle
    meta: dict

    @property
    def n_items(self) -> int:
        return self.full.n_items


def _row_owner(full: Interactions) -> np.ndarray:
    return np.repeat(np.arange(full.n_users), full.lengths())


def _local_pos(full: Interactions) -> np.ndarray:
    """Position of each flat row within its user's sequence."""
    return np.arange(len(full.items)) - np.repeat(full.indptr[:-1], full.lengths())


def _loo_train_len(lengths: np.ndarray) -> np.ndarray:
    return lengths - 2


def _loo_target_offsets(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offsets of the validation and test targets within each user sequence."""
    return lengths - 2, lengths - 1


def leave_one_out(full: Interactions) -> SplitSet:
    lengths = full.lengths()
    if full.n_users == 0:
        raise ValueError("no users left after filtering")
    if (lengths < 3).any():
        raise ValueError("leave-one-out needs at least three interactions per user")
    owner, local = _row_owner(full), _local_pos(full)
    train_len = _loo_train_len(lengths)
    val_off, test_off = _loo_target_offsets(lengths)
    starts = full.indptr[:-1]

    n = full.n_users
    train = select(full, owner, local < train_len[owner], n)
    validation = EvalSplit(
        "validation",
        full.n_items,
        select(full, owner, local < val_off[owner], n),
        full.items[starts + val_off],
        full.ts[starts + val_off],
        (starts + val_off).astype(np.int64),
    )
    test = EvalSplit(
        "test",
        full.n_items,
        select(full, owner, local < test_off[owner], n),
        full.items[starts + test_off],
        full.ts[starts + test_off],
        (starts + test_off).astype(np.int64),
    )
    meta = {"users": full.n_users, "items": full.n_items, "interactions": len(full.items)}
    return SplitSet(
        "loo", full, TrainSplit(full.n_items, train), validation, TestHandle(test), meta
    )


def last_orders_out(log: Log, k: int, asked_k: int) -> SplitSet:
    """The split of a reader's own file (D106). A user's rows of one time are an order. The
    rows of the `asked_k`-core give the questions: of a user with three orders or more there,
    the last order is the test and the one before it validation. The target is the order's
    first row in the log, and the input is every row from before the order. The training rows
    are those of the k-core, k at most `asked_k`: a user who is asked about gives the rows from
    before the validation order, and every other user all rows. The items of the `asked_k`-core
    have the first ids and are the candidates, so the questions are the same for every k. Where
    each row has a time of its own and k is `asked_k`, this is leave-one-out."""
    if k > asked_k:
        raise ValueError(
            f"the {k}-core lacks rows of the {asked_k}-core, which gives the questions"
        )
    asked = kcore_mask(log.user, log.item, asked_k)
    keep = asked if k == asked_k else kcore_mask(log.user, log.item, k)
    candidates = np.unique(log.item[asked])
    others = np.setdiff1d(log.item[keep], candidates)
    number = np.zeros(log.item.max(initial=-1) + 1, dtype=np.int64)
    number[np.concatenate([candidates, others])] = np.arange(1, len(candidates) + len(others) + 1)
    n_items = len(candidates) + len(others)
    full = csr_from_sorted(log.user[keep], number[log.item[keep]], log.ts[keep], n_items)
    owner, rows = _row_owner(full), np.arange(len(full.items))

    def first_of_order(at: np.ndarray) -> np.ndarray:
        """Which of the rows `at`, in log order, begin an order."""
        u, t = owner[at], full.ts[at]
        return np.concatenate([[True], (u[1:] != u[:-1]) | (t[1:] != t[:-1])])[: len(at)]

    order_start = np.maximum.accumulate(np.where(first_of_order(rows), rows, 0))
    questions = rows[asked[keep]]
    questions = questions[first_of_order(questions)]
    orders = np.bincount(owner[questions], minlength=full.n_users)
    users = np.flatnonzero(orders >= 3)
    last = np.cumsum(orders)[users] - 1
    dense = np.zeros(full.n_users, dtype=np.int64)
    dense[users] = np.arange(len(users))
    train_end = full.indptr[1:].copy()
    train_end[users] = order_start[questions[last - 1]]

    def evaluation(phase: str, target: np.ndarray) -> EvalSplit:
        end = np.zeros(full.n_users, dtype=np.int64)
        end[users] = order_start[target]
        inputs = select(full, dense[owner], rows < end[owner], len(users))
        return EvalSplit(
            phase, len(candidates), inputs, full.items[target], full.ts[target], target
        )

    test = evaluation("test", questions[last])
    meta = {
        "users": full.n_users, "items": n_items, "interactions": len(full.items),
        "asked": len(users), "candidates": len(candidates),
        "longest_input": int(test.inputs.lengths().max(initial=0)),
    }  # fmt: skip
    return SplitSet(
        f"orders{k}", full, TrainSplit(n_items, select(full, owner, rows < train_end[owner],
                                                       full.n_users)),
        evaluation("validation", questions[last - 1]), TestHandle(test), meta,
    )  # fmt: skip


def time_quantile(ts: np.ndarray, q: float) -> int:
    """An actual timestamp from the data: the lower q-quantile."""
    return int(np.quantile(ts, q, method="lower"))


def _gts_in_period(ts: np.ndarray, cutoff: int) -> np.ndarray:
    """Interactions at or before the cutoff belong to the earlier period ([12] code)."""
    return ts <= cutoff


def _last_target(
    full: Interactions, owner: np.ndarray, candidate: np.ndarray, phase: str
) -> EvalSplit:
    """Each user's last candidate row is the target; earlier in-vocabulary rows are the input."""
    n_users = full.n_users
    last = np.full(n_users, -1, dtype=np.int64)
    rows = np.flatnonzero(candidate)
    np.maximum.at(last, owner[rows], rows)
    input_rows = (np.arange(len(full.items)) < last[owner]) & (full.items > 0)
    has_input = np.bincount(owner[input_rows], minlength=n_users) > 0
    selected = (last >= 0) & has_input
    users = np.flatnonzero(selected)
    keep_rows = input_rows & selected[owner]
    dense = np.full(n_users, -1, dtype=np.int64)
    dense[users] = np.arange(len(users))
    inputs = select(full, dense[owner].clip(min=0), keep_rows, len(users))
    target_pos = last[users]
    return EvalSplit(
        phase, full.n_items, inputs, full.items[target_pos], full.ts[target_pos], target_pos
    )


def _gts_vocabulary(log: Log, in_train_period: np.ndarray, k: int) -> np.ndarray:
    """Item codes of the k-core of the training period."""
    core = kcore_mask(log.user[in_train_period], log.item[in_train_period], k)
    return np.unique(log.item[in_train_period][core])


def global_temporal(log: Log, k: int = 5, q: float = 0.9) -> SplitSet:
    """GTS with last-item targets (METHODS 3.2)."""
    if len(log) == 0:
        raise ValueError("no interactions to split")
    cutoff = time_quantile(log.ts, q)
    in_train_period = _gts_in_period(log.ts, cutoff)
    vocab = _gts_vocabulary(log, in_train_period, k)
    items = remap(log.item, vocab, start=1)  # -1 outside the vocabulary
    full = Interactions(
        np.concatenate([[0], np.cumsum(np.bincount(log.user))]).astype(np.int64),
        items,
        log.ts.astype(np.int64),
        len(vocab),
    )
    owner = _row_owner(full)
    val_cutoff = time_quantile(log.ts[in_train_period], q)
    in_fit_period = _gts_in_period(full.ts, val_cutoff)

    fit_rows = in_fit_period & (full.items > 0)
    fit_counts = np.bincount(owner[fit_rows], minlength=full.n_users)
    is_train_user = fit_counts >= 2
    train_users = np.flatnonzero(is_train_user)
    dense = np.full(full.n_users, -1, dtype=np.int64)
    dense[train_users] = np.arange(len(train_users))
    train = select(
        full, dense[owner].clip(min=0), fit_rows & is_train_user[owner], len(train_users)
    )

    validation = _last_target(full, owner, in_train_period & ~in_fit_period, "validation")
    test = _last_target(full, owner, ~in_train_period, "test")
    meta = {
        "cutoff": cutoff,
        "validation_cutoff": val_cutoff,
        "vocabulary_items": len(vocab),
        "train_users": len(train_users),
        "train_interactions": len(train.items),
        "validation_users": len(validation),
        "test_users": len(test),
        "validation_oov_target_share": float((validation.targets < 1).mean())
        if len(validation)
        else 0.0,
        "test_oov_target_share": float((test.targets < 1).mean()) if len(test) else 0.0,
    }
    return SplitSet(
        "gts", full, TrainSplit(full.n_items, train), validation, TestHandle(test), meta
    )


def _shuffle_rows(seqs: Sequences, keys: np.ndarray) -> Sequences:
    """Reorder each sequence by a random key attached to its full-log position."""
    owner = np.repeat(np.arange(len(seqs)), seqs.lengths())
    order = np.lexsort((keys[seqs.pos], owner))
    return Sequences(seqs.indptr, seqs.items[order], seqs.ts[order], seqs.pos[order])


def position_times(seqs: Sequences) -> np.ndarray:
    """Each row's timestamps in non-decreasing order: the times of its positions. In source
    order these are the items' own times. A shuffled row keeps them in place while its items
    move, so a model that reads times finds no trace of the original order in them (D088)."""
    owner = np.repeat(np.arange(len(seqs)), seqs.lengths())
    return seqs.ts[np.lexsort((seqs.ts, owner))]


def shuffle_eval_inputs(split: EvalSplit, seed: int, n_full_rows: int) -> EvalSplit:
    """Test-only shuffle (METHODS 3.3), with a key stream separate from `shuffle_order`."""
    keys = np.random.default_rng([seed, 1]).random(n_full_rows)
    return replace(split, inputs=_shuffle_rows(split.inputs, keys), shuffled=True)


def shuffle_order(splits: SplitSet, seed: int) -> SplitSet:
    """Train-and-evaluate shuffle (METHODS 3.3): one random key per full-log position, so a
    user's training sequence and validation input are permuted consistently."""
    keys = np.random.default_rng([seed, 0]).random(len(splits.full.items))
    train = TrainSplit(splits.n_items, _shuffle_rows(splits.train.seqs, keys))
    validation = replace(
        splits.validation, inputs=_shuffle_rows(splits.validation.inputs, keys), shuffled=True
    )
    test_split = splits.test.unseal("transform")
    test = TestHandle(
        replace(test_split, inputs=_shuffle_rows(test_split.inputs, keys), shuffled=True)
    )
    return replace(splits, train=train, validation=validation, test=test)
