"""Floor baselines B1 (MostPop) and B2 (first-order transition), METHODS 4.4, and the BM25
item-item and ALS models of `seqrec compare` (D111).

All statistics come from the training split only and carry its fingerprint. They are ready once
they are built, so the first epoch reports convergence and the runner stops after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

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
    hparams: dict = {}

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        if cfg.params:
            raise ValueError("baselines take no hyperparameters")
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


K1, B, NEIGHBOURS = 1.2, 0.75, 20  # the defaults of implicit's BM25Recommender
ROWS = 1000  # items whose neighbours are looked for at a time


def item_neighbours(train: TrainSplit, among: np.ndarray | None = None) -> sparse.csr_matrix:
    """The similarity of each item, a row, to its NEIGHBOURS nearest, itself among them, as
    implicit 0.7.3 has it: with BM25 weights an item is a document and its users are the terms.
    Of equally similar items those with the lower ids are taken. With `among`, a mask over the
    items, only those can be neighbours (D117)."""
    seqs, n = train.seqs, train.n_items + 1
    lengths = seqs.lengths()
    user = np.repeat(np.arange(len(seqs)), lengths)
    buyers = np.bincount(seqs.items, minlength=n)
    norm = 1 - B + B * buyers / buyers[1:].mean()
    weight = (K1 + 1) / (K1 * norm[seqs.items] + 1) * (np.log(n - 1) - np.log1p(lengths))[user]
    weights = sparse.csr_matrix((weight, (seqs.items, user)), shape=(n, len(seqs)))
    users = weights.T.tocsr()
    if among is not None:
        users = users @ sparse.diags(among.astype(float), format="csr")
        users.eliminate_zeros()
    parts = []
    for a in range(0, n, ROWS):
        near = (weights[a : a + ROWS] @ users).tocsr()
        row = np.repeat(np.arange(near.shape[0]), np.diff(near.indptr))
        order = np.lexsort((near.indices, -near.data, row))
        kept = order[np.arange(len(row)) - near.indptr[row] < NEIGHBOURS]
        parts.append(sparse.csr_matrix((near.data[kept], (row[kept], near.indices[kept])),
                                       shape=near.shape))  # fmt: skip
    return sparse.vstack(parts, format="csr")


class ItemItem(_Baseline):
    """Score of j: the sum over the input items of their similarity to j. The runner gives it
    the user's whole history."""

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.near = item_neighbours(train)

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        items = inputs.cpu().numpy()
        row, at = np.nonzero(items)
        shape = len(items), self.near.shape[0]
        history = sparse.csr_matrix((np.ones(len(row)), (row, items[row, at])), shape=shape)
        return dense_rank_rows(torch.from_numpy((history @ self.near).toarray())).to(inputs.device)


# The ALS of recserve's build for a shop, with alpha 1, and the seed of its first item vectors.
FACTORS, REGULARIZATION, ROUNDS, SEED = 64, 0.05, 15, 1


def fold(vectors: np.ndarray) -> np.ndarray:
    """What to add up of these vectors to get the vector that fits a set of them best: with
    alpha 1 every least squares step of implicit ALS is this one product."""
    gram = vectors.T @ vectors + REGULARIZATION * np.eye(FACTORS)
    return np.linalg.solve(gram, vectors.T).T


def item_vectors(train: TrainSplit) -> np.ndarray:
    """The item vectors of ALS on who bought what, 0 for an item without a training row. Each
    step is solved exactly, where implicit 0.7.3 takes three steps of conjugate gradients."""
    seqs = train.seqs
    shape = len(seqs), train.n_items + 1
    bought = sparse.csr_matrix((np.ones(len(seqs.items)), seqs.items, seqs.indptr), shape=shape)
    items = np.random.default_rng(SEED).random((shape[1], FACTORS))
    for _ in range(ROUNDS):
        items = bought.T @ fold(bought @ fold(items))
    return items


class ALS(_Baseline):
    """Score of j: its vector times the user's, which is fitted to the input items."""

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        super().__init__(cfg, train, device)
        self.items = item_vectors(train)
        self.folded = fold(self.items)

    def score(self, inputs: torch.Tensor) -> torch.Tensor:
        users = self.folded[inputs.cpu().numpy()].sum(1)  # row 0, the padding, is 0
        return torch.from_numpy(users @ self.items.T).float().to(inputs.device)


register_arm("als")(ALS)
register_arm("bm25")(ItemItem)
register_arm("mostpop")(MostPop)
register_arm("transition")(Transition)
