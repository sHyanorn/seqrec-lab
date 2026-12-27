"""Floor baselines B1 (MostPop) and B2 (first-order transition), METHODS 4.4, and the BM25
item-item, ALS and EASE models of `seqrec compare` (D111, D126).

All statistics come from the training split only and carry its fingerprint. They are ready once
they are built, so the first epoch reports convergence and the runner stops after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import lapack

from seqrec.data.invariants import item_popularity, require_from_train
from seqrec.data.splits import TrainSplit
from seqrec.models.batches import device_array
from seqrec.runner.config import RunConfig
from seqrec.runner.run import register_arm


@dataclass(frozen=True)
class TransitionCounts:
    """Counts of consecutive training pairs (a, b) in CSR form over a."""

    indptr: np.ndarray
    nxt: np.ndarray
    counts: np.ndarray
    source: str


def transition_counts(train: TrainSplit) -> TransitionCounts:
    if not isinstance(train, TrainSplit):
        raise TypeError("transition counts accept only a TrainSplit")
    seqs, n = train.seqs, train.n_items
    owner = np.repeat(np.arange(len(seqs)), seqs.lengths())
    same = owner[1:] == owner[:-1]
    pairs, counts = np.unique(
        seqs.items[:-1][same] * (n + 1) + seqs.items[1:][same], return_counts=True
    )
    prev, nxt = np.divmod(pairs, n + 1)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(prev, minlength=n + 1))])
    return TransitionCounts(indptr.astype(np.int64), nxt, counts, train.fingerprint)


def dense_rank_rows(key: torch.Tensor) -> torch.Tensor:
    """Per-row dense ranks of int64 keys as fp32: equal keys keep equal scores, and ranks
    stay exact in fp32 where large keys would not."""
    sorted_key, order = key.sort(dim=1)
    new = torch.ones_like(sorted_key, dtype=torch.bool)
    new[:, 1:] = sorted_key[:, 1:] != sorted_key[:, :-1]
    return torch.empty_like(order).scatter_(1, order, new.cumsum(1)).float()


class _Baseline:
    settings: dict = {}  # what a run may set, with the values that it has otherwise

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        if unknown := sorted(cfg.params.keys() - self.settings.keys()):
            raise ValueError(f"{cfg.arm} has no setting {', '.join(unknown)}")
        self.hparams = self.settings | cfg.params
        self.popularity = item_popularity(train)
        self.pop = device_array(self.popularity.counts, device)

    def train_epoch(self, train: TrainSplit, epoch: int) -> dict:
        require_from_train(self.popularity, train)
        return {"converged": True}

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


class MostPop(_Baseline):
    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pop.float().expand(len(inputs), -1)


class Transition(_Baseline):
    """Score of j: count of (last input item, j) in training sequences; ties broken by
    training popularity."""

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.table = transition_counts(train)
        self.indptr = device_array(self.table.indptr, device)
        self.nxt = device_array(self.table.nxt, device)
        self.counts = device_array(self.table.counts, device)

    def train_epoch(self, train: TrainSplit, epoch: int) -> dict:
        require_from_train(self.table, train)
        return super().train_epoch(train, epoch)

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        last = inputs[:, -1]  # inputs are left-padded, so the last column is the latest item
        starts, ends = self.indptr[last], self.indptr[last + 1]
        lengths = ends - starts
        rows = torch.repeat_interleave(torch.arange(len(last), device=last.device), lengths)
        offsets = torch.arange(int(lengths.sum()), device=last.device)
        offsets = offsets - torch.repeat_interleave(lengths.cumsum(0) - lengths, lengths)
        flat = starts[rows] + offsets
        count = torch.zeros((len(last), len(self.pop)), dtype=torch.int64, device=last.device)
        count[rows, self.nxt[flat]] = self.counts[flat]
        key = count * (int(self.pop.max()) + 1) + self.pop
        return dense_rank_rows(key)


ROWS = 1000  # items whose neighbours are looked for at a time


def item_neighbours(train: TrainSplit, k1: float, b: float, neighbours: float) -> sparse.csr_matrix:
    """The similarity of each item, a row, to its `neighbours` nearest, itself among them, as
    implicit 0.7.3 has it: with BM25 weights an item is a document and its users are the terms.
    Of equally similar items those with the lower ids are taken."""
    seqs, n = train.seqs, train.n_items + 1
    lengths = seqs.lengths()
    user = np.repeat(np.arange(len(seqs)), lengths)
    buyers = np.bincount(seqs.items, minlength=n)
    norm = 1 - b + b * buyers / buyers[1:].mean()
    weight = (k1 + 1) / (k1 * norm[seqs.items] + 1) * (np.log(n - 1) - np.log1p(lengths))[user]
    weights = sparse.csr_matrix((weight, (seqs.items, user)), shape=(n, len(seqs)))
    users = weights.T.tocsr()
    parts = []
    for a in range(0, n, ROWS):
        near = (weights[a : a + ROWS] @ users).tocsr()
        row = np.repeat(np.arange(near.shape[0]), np.diff(near.indptr))
        order = np.lexsort((near.indices, -near.data, row))
        kept = order[np.arange(len(row)) - near.indptr[row] < neighbours]
        parts.append(sparse.csr_matrix((near.data[kept], (row[kept], near.indices[kept])),
                                       shape=near.shape))  # fmt: skip
    return sparse.vstack(parts, format="csr")


def shared_pairs(train: TrainSplit) -> float:
    """About how many pairs of items share a customer, those of an item with itself among them,
    which is what `item_neighbours` keeps with all neighbours. It counts them for at most ROWS
    items spread over the catalogue."""
    seqs, n = train.seqs, train.n_items + 1
    shape = len(seqs), n
    bought = sparse.csr_matrix((np.ones(len(seqs.items)), seqs.items, seqs.indptr), shape=shape)
    some = np.arange(n)[:: -(-n // ROWS)]
    return (bought.T.tocsr()[some] @ bought).nnz * n / len(some)


def baskets(inputs: torch.Tensor, n: int) -> sparse.csr_matrix:
    """1 at each input item of each user, a row, of `n` columns."""
    items = inputs.cpu().numpy()
    row, at = np.nonzero(items)
    return sparse.csr_matrix((np.ones(len(row)), (row, items[row, at])), shape=(len(items), n))


class ItemItem(_Baseline):
    """Score of j: the sum over the input items of their similarity to j. The runner gives it
    the user's whole history."""

    settings = {"k1": 1.2, "b": 0.75, "neighbours": 20}  # of implicit's BM25Recommender

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.near = item_neighbours(train, **self.hparams)

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        history = baskets(inputs, self.near.shape[0])
        return dense_rank_rows(torch.from_numpy((history @ self.near).toarray())).to(inputs.device)


SEED = 1  # of the item vectors that ALS starts from
ENTRIES = 50_000  # purchases that are gathered at a time


def solved(vectors: np.ndarray, regularization: float) -> tuple[np.ndarray, ...]:
    """The vectors, and what `fitted` needs of all of them whichever row it fits."""
    gram = vectors.T @ vectors + regularization * np.eye(vectors.shape[1])
    return vectors, gram, np.linalg.solve(gram, vectors.T).T


def fitted(bought: sparse.csr_matrix, given: tuple[np.ndarray, ...], alpha: float) -> np.ndarray:
    """For each row of `bought` the vector that fits its columns, all 1, best, given what `solved`
    makes of the columns' vectors: the least squares step of implicit ALS, solved exactly. With
    alpha 1 it is one product. Otherwise the rows of one length are solved together, by a system
    of as many equations as they have columns or as a vector has factors, whichever is smaller."""
    vectors, gram, folded = given
    factors = vectors.shape[1]
    if alpha == 1:
        return bought @ folded
    found, lengths = np.zeros((bought.shape[0], factors)), np.diff(bought.indptr)
    for n in np.unique(lengths[lengths > 0]):
        rows = np.flatnonzero(lengths == n)
        for some in np.array_split(rows, len(rows) * n // ENTRIES + 1):
            at = bought.indices[bought.indptr[some][:, None] + np.arange(n)]
            seen = vectors[at]
            if n < factors:
                near = np.eye(n) + (alpha - 1) * seen @ folded[at].transpose(0, 2, 1)
                weight = np.linalg.solve(near, np.ones((len(some), n, 1)))
                found[some] = alpha * (weight * folded[at]).sum(1)
            else:
                own = gram + (alpha - 1) * seen.transpose(0, 2, 1) @ seen
                found[some] = alpha * np.linalg.solve(own, seen.sum(1)[:, :, None])[:, :, 0]
    return found


def item_vectors(
    train: TrainSplit, factors: int, regularization: float, alpha: float, rounds: int
) -> np.ndarray:
    """The item vectors of ALS on who bought what, 0 for an item without a training row. Each
    step is solved exactly, where implicit 0.7.3 takes three steps of conjugate gradients."""
    seqs = train.seqs
    shape = len(seqs), train.n_items + 1
    bought = sparse.csr_matrix((np.ones(len(seqs.items)), seqs.items, seqs.indptr), shape=shape)
    items = np.random.default_rng(SEED).random((shape[1], factors))
    buyers = bought.T.tocsr()
    for _ in range(rounds):
        users = fitted(bought, solved(items, regularization), alpha)
        items = fitted(buyers, solved(users, regularization), alpha)
    return items


class ALS(_Baseline):
    """Score of j: its vector times the user's, which is fitted to the input items."""

    # of recserve's build for a shop
    settings = {"factors": 64, "regularization": 0.05, "alpha": 1, "rounds": 15}

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.items = item_vectors(train, **self.hparams)
        self.given = solved(self.items, self.hparams["regularization"])

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        history = baskets(inputs, len(self.items))
        users = fitted(history, self.given, self.hparams["alpha"])
        return torch.from_numpy(users @ self.items.T).float().to(inputs.device)


def item_weights(train: TrainSplit, regularization: float) -> np.ndarray:
    """EASE (Steck, 2019): the weight of each item, a row, for each other one, a column, in the
    ridge regression of who bought the second on what else they bought. All of it comes from one
    inverse of items by items, worked out in place in fp32, so there is one copy of it."""
    seqs, n = train.seqs, train.n_items + 1
    one = np.ones(len(seqs.items), dtype=np.float32)
    bought = sparse.csr_matrix((one, seqs.items, seqs.indptr), shape=(len(seqs), n))
    buyers = bought.T.tocsr()
    square = np.empty((n, n), dtype=np.float32, order="F")
    for a in range(0, n, ROWS):  # its lower half is read
        square[:, a : a + ROWS] = (buyers[a : a + ROWS] @ bought).toarray().T
    square[np.diag_indices(n)] += regularization
    square, failed = lapack.spotrf(square, lower=1, overwrite_a=1)
    if not failed:
        square, failed = lapack.spotri(square, lower=1, overwrite_c=1)
    if failed:
        raise ValueError(f"EASE has no inverse in fp32 with regularization {regularization:g}")
    for a in range(0, n, ROWS):  # LAPACK gives the lower half
        b = a + ROWS
        square[a:b, b:] = square[b:, a:b].T
        square[a:b, a:b] = np.tril(square[a:b, a:b]) + np.tril(square[a:b, a:b], -1).T
    weights = square.T  # symmetric, and its rows now lie together
    weights /= -weights.diagonal().copy()
    weights[np.diag_indices(n)] = 0
    return weights


class EASE(_Baseline):
    """Score of j: the sum over the input items of their weights for j. The runner gives it the
    user's whole history."""

    settings = {"regularization": 500}

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.weights = item_weights(train, **self.hparams)

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        history = baskets(inputs, len(self.weights)).astype(np.float32)
        return torch.from_numpy(history @ self.weights).to(inputs.device)


register_arm("als")(ALS)
register_arm("bm25")(ItemItem)
register_arm("ease")(EASE)
register_arm("mostpop")(MostPop)
register_arm("transition")(Transition)
