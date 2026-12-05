"""Item and query vectors, the three faiss indexes and the two measures of D084.

faiss ids are 0..N-1 for items 1..N. Lists of item ids use 0, the padding id, for a place faiss
leaves empty (label -1). Exact scores are query times item vector in fp32 as `scores()` computes
them, under the evaluation's settings (`eval_autocast`).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import faiss
import numpy as np
import torch

from seqrec.data.splits import EvalSplit
from seqrec.eval.ranking import EvalResult, eval_autocast, evaluate

CPU = torch.device("cpu")
K = 10
HNSW_M = 32
EF_CONSTRUCTION = 40
EF_SEARCH = (16, 32, 64, 128, 256)
PRIMARY_EF = 16
NPROBE = (1, 2, 4, 8, 16, 32, 64)
KINDS = ("flat", "hnsw", "ivf")


def require_validation(split: EvalSplit) -> None:
    """RQ4 reads validation data only (D084)."""
    if split.phase != "validation":
        raise ValueError(f"RQ4 accepts the validation split only, found phase {split.phase!r}")


@contextmanager
def faiss_threads(n: int) -> Iterator[None]:
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(n)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


def item_vectors(net: torch.nn.Module) -> np.ndarray:
    """Rows 1..N of the output table, the vectors `scores()` multiplies by."""
    return np.ascontiguousarray(net.output_table()[1:].detach().cpu().numpy(), dtype=np.float32)


def validation_queries(
    net: torch.nn.Module, split: EvalSplit, max_len: int
) -> tuple[np.ndarray, EvalResult]:
    """Each validation user's query vector, and `evaluate`'s result, from one forward pass: the
    scorer given to `evaluate` computes what `scores()` computes (the last-position hidden
    state times the item table) and keeps the hidden state."""
    require_validation(split)
    net.eval()
    kept = []

    def scorer(inputs: torch.Tensor) -> torch.Tensor:
        h = net(inputs)[:, -1]
        # A copy: the view would keep the batch's whole (B, L, d) output alive until the end,
        # 14.4 GB on Steam at d = 256. The scores still come from the view, as in `scores()`.
        kept.append(h.clone())
        return h @ net.output_table().T

    result = evaluate(scorer, split, max_len, CPU)
    return np.ascontiguousarray(torch.cat(kept).numpy(), dtype=np.float32), result


def nlist_of(n_items: int) -> int:
    return round(math.sqrt(n_items))


def primary_nprobe(n_items: int) -> int:
    return round(nlist_of(n_items) / 10)


def search_points(n_items: int) -> list[tuple[str, int]]:
    """(index, efSearch or nprobe) of the grid; the flat index has no parameter (0)."""
    nlist = nlist_of(n_items)
    nprobes = sorted({p for p in NPROBE if p <= nlist} | {primary_nprobe(n_items)})
    return [("flat", 0)] + [("hnsw", ef) for ef in EF_SEARCH] + [("ivf", p) for p in nprobes]


def primary_point(kind: str, n_items: int) -> int:
    return {"flat": 0, "hnsw": PRIMARY_EF, "ivf": primary_nprobe(n_items)}[kind]


def build(kind: str, items: np.ndarray) -> faiss.Index:
    """One thread and items in id order, so a second build gives the same index (D084)."""
    d = items.shape[1]
    with faiss_threads(1):
        if kind == "flat":
            index = faiss.IndexFlatIP(d)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = EF_CONSTRUCTION
        elif kind == "ivf":
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(
                quantizer, d, nlist_of(len(items)), faiss.METRIC_INNER_PRODUCT
            )  # faiss's wrapper keeps a reference to the quantizer
            index.train(items)
        else:
            raise ValueError(f"unknown index {kind!r}, expected one of {KINDS}")
        index.add(items)
    return index


def search_params(kind: str, param: int) -> faiss.SearchParameters | None:
    if kind == "hnsw":
        params = faiss.SearchParametersHNSW()
        params.efSearch = param
        return params
    if kind == "ivf":
        params = faiss.SearchParametersIVF()
        params.nprobe = param
        return params
    return None


def search(index: faiss.Index, kind: str, param: int, queries: np.ndarray, k: int) -> np.ndarray:
    """Item ids of the top k, 0 for an empty place."""
    _, labels = index.search(queries, k, params=search_params(kind, param))
    return np.where(labels >= 0, labels + 1, 0)


def exact_scores(queries: np.ndarray, items: np.ndarray) -> torch.Tensor:
    """(B, N + 1) fp32 scores with column j for item j; column 0, the padding id, is -inf."""
    with eval_autocast(CPU):
        s = torch.from_numpy(queries) @ torch.from_numpy(items).T
    return torch.cat([torch.full((len(s), 1), float("-inf")), s], dim=1)


def recall_at_10(found: np.ndarray, scores: torch.Tensor) -> np.ndarray:
    """Per user: the share of the 10 returned places whose item's exact score is at least the
    10th largest exact score; an empty place counts as a miss."""
    found = torch.from_numpy(found[:, :K])
    tenth = scores.topk(K, dim=1).values[:, -1:]
    counted = (scores.gather(1, found) >= tenth) & (found > 0)
    return counted.sum(1).numpy() / K


def masked_ndcg(
    found: np.ndarray, scores: torch.Tensor, history: torch.Tensor, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per user: NDCG@10 of the target in the returned list after history items are dropped,
    with ties against the target (METHODS 6), and whether fewer than 10 items were left.
    `history` is a (B, N + 1) boolean matrix of each user's history items."""
    found = torch.from_numpy(found)
    rows = torch.arange(len(found))[:, None]
    left = (found > 0) & ~history[rows, found]
    target = torch.from_numpy(targets)[:, None]
    target_score = scores.gather(1, target)
    is_target = found == target
    above = left & ~is_target & (scores.gather(1, found) >= target_score)
    rank = 1 + above.sum(1)
    hit = (left & is_target).any(1) & (rank <= K)
    ndcg = torch.where(hit, 1.0 / torch.log2(rank.double() + 1.0), torch.zeros(1).double())
    return ndcg.numpy(), (left.sum(1) < K).numpy()


def history_matrix(split: EvalSplit, users: np.ndarray) -> torch.Tensor:
    """(len(users), N + 1) booleans: True where the item is in the user's validation input."""
    indptr, items = split.inputs.indptr, split.inputs.items
    lengths = indptr[users + 1] - indptr[users]
    rows = np.repeat(np.arange(len(users)), lengths)
    cols = np.concatenate([items[indptr[u] : indptr[u + 1]] for u in users]) if len(users) else []
    out = torch.zeros((len(users), split.n_items + 1), dtype=torch.bool)
    out[torch.from_numpy(rows), torch.as_tensor(cols, dtype=torch.long)] = True
    return out


def measure(
    indexes: dict[str, faiss.Index],
    queries: np.ndarray,
    items: np.ndarray,
    split: EvalSplit,
    batch_size: int = 1024,
) -> list[dict]:
    """recall@10, masked NDCG@10 and the share of short lists at every search point.

    Users are taken in order of k' = min(N, 10 + h), h their history size, so that each batch
    asks few distinct k'; each user is searched with its own k' (D084)."""
    require_validation(split)
    n = split.n_items
    h = split.inputs.lengths()
    k_prime = np.minimum(n, K + h)
    order = np.lexsort((np.arange(len(h)), k_prime))
    points = search_points(n)
    recall = {p: np.zeros(len(h)) for p in points}
    ndcg = {p: np.zeros(len(h)) for p in points}
    short = {p: np.zeros(len(h), dtype=bool) for p in points}
    for a in range(0, len(order), batch_size):
        users = order[a : a + batch_size]
        scores = exact_scores(queries[users], items)
        history = history_matrix(split, users)
        targets = split.targets[users].astype(np.int64)
        if (targets < 1).any():
            raise ValueError("leave-one-out validation targets are items 1..N")
        for kind, param in points:
            found = search(indexes[kind], kind, param, queries[users], K)
            recall[kind, param][users] = recall_at_10(found, scores)
            for kp in np.unique(k_prime[users]):
                sel = np.flatnonzero(k_prime[users] == kp)
                found = search(indexes[kind], kind, param, queries[users[sel]], int(kp))
                value, few = masked_ndcg(found, scores[sel], history[sel], targets[sel])
                ndcg[kind, param][users[sel]] = value
                short[kind, param][users[sel]] = few
    return [
        {
            "index": kind,
            "param": param,
            "primary": param == primary_point(kind, n),
            "recall@10": float(recall[kind, param].mean()),
            "ndcg@10": float(ndcg[kind, param].mean()),
            "short_list_share": float(short[kind, param].mean()),
            "users": len(h),
        }
        for kind, param in points
    ]
