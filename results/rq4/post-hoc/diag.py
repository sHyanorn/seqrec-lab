"""sr-diag: why gSASRec's HNSW recall@10 is low (read only from the saved RQ4 indexes).

Per run: item vectors from the saved IndexFlatIP, query vectors from the saved latency users
(2,000 single + 101 x 256 batch rows, uniform draws over validation users). Exact scores =
query x items in fp32; recall@10 counts a returned item when its exact score is at least the
10th largest exact score, an empty place (-1) as a miss, as `seqrec.rq4.search.recall_at_10`.

usage: python -I diag.py <index dir> <out json> <run_id>...
"""

import json
import sys

import faiss
import numpy as np

K, M, EFC, EFS = 10, 32, 40, (16, 64, 256)
CHUNK = 1024
faiss.omp_set_num_threads(2)


def load(idx_dir, run):
    flat = faiss.read_index(f"{idx_dir}/{run}.flat.faiss")
    X = flat.reconstruct_n(0, flat.ntotal).astype(np.float32)
    z = np.load(f"{idx_dir}/{run}.queries.npz")
    if int(z["n_items"]) != len(X):
        raise ValueError(f"{run}: n_items {int(z['n_items'])} != flat index {len(X)}")
    Q = np.concatenate([z["single"], z["batches"].reshape(-1, X.shape[1])]).astype(np.float32)
    hnsw = faiss.read_index(f"{idx_dir}/{run}.hnsw.faiss")
    return X, np.ascontiguousarray(Q), hnsw


def exact_pass(Q, X, labels):
    """One pass over the exact scores: the ids of each query's exact top 10, the mean of all
    scores, and per-user recall@10 of every label array in `labels`."""
    top = np.empty((len(Q), K), np.int64)
    hits = {name: np.empty(len(Q)) for name in labels}
    total = 0.0
    for a in range(0, len(Q), CHUNK):
        S = Q[a : a + CHUNK] @ X.T
        part = np.argpartition(-S, K - 1, axis=1)[:, :K]
        tenth = np.take_along_axis(S, part, 1).min(1, keepdims=True)
        top[a : a + CHUNK] = part
        total += float(S.sum(dtype=np.float64))
        for name, lab in labels.items():
            lab = lab[a : a + CHUNK]
            ok = lab >= 0
            got = np.take_along_axis(S, np.where(ok, lab, 0), 1)
            hits[name][a : a + CHUNK] = ((got >= tenth) & ok).sum(1) / K
    return top, total / (len(Q) * len(X)), hits


def build_hnsw(X, metric):
    faiss.omp_set_num_threads(1)  # as the registered build: one thread, items in id order
    index = faiss.IndexHNSWFlat(X.shape[1], M, metric)
    index.hnsw.efConstruction = EFC
    index.add(X)
    faiss.omp_set_num_threads(2)
    return index


def search(index, Q, ef):
    p = faiss.SearchParametersHNSW()
    p.efSearch = ef
    return index.search(Q, K, params=p)[1]


def in_degree0(index):
    """Level-0 in-degree of every node of the HNSW graph."""
    h = index.hnsw
    nb = faiss.vector_to_array(h.neighbors)
    off = faiss.vector_to_array(h.offsets)[: index.ntotal].astype(np.int64)
    lo, hi = int(h.cum_nb_neighbors(0)), int(h.cum_nb_neighbors(1))
    rows = nb[off[:, None] + np.arange(lo, hi)[None, :]]
    return np.bincount(rows[rows >= 0], minlength=index.ntotal)


def summary(v):
    return {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)),
            "p50": float(np.median(v)), "max": float(np.max(v))}


def stat(r):
    return {"mean": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r)))}


def graph_stats(deg, top, xn):
    return {
        "share_items_in_degree0": float((deg == 0).mean()),
        "share_top10_slots_in_degree0": float((deg[top] == 0).mean()),
        "in_degree_top10_mean": float(deg[top].mean()),
        "in_degree_all_mean": float(deg.mean()),
        "corr_in_degree_norm": float(np.corrcoef(deg, xn)[0, 1]),
    }


def diagnose(idx_dir, run):
    X, Q, saved = load(idx_dir, run)
    xn, qn = np.linalg.norm(X, axis=1), np.linalg.norm(Q, axis=1)

    ip = build_hnsw(X, faiss.METRIC_INNER_PRODUCT)
    # Post hoc diagnostic: MIPS -> nearest neighbour. One extra coordinate makes every item
    # norm equal to the largest; ||q' - x'||^2 = ||q||^2 + max^2 - 2 q.x, so the L2 order of
    # the augmented vectors is the inner-product order of the originals.
    big = xn.max()
    Xa = np.hstack([X, np.sqrt(np.maximum(big**2 - xn**2, 0))[:, None]]).astype(np.float32)
    Qa = np.ascontiguousarray(np.hstack([Q, np.zeros((len(Q), 1), np.float32)]))
    l2 = build_hnsw(Xa, faiss.METRIC_L2)

    labels = {}
    for ef in EFS:
        labels[f"rebuilt_{ef}"] = search(ip, Q, ef)
        labels[f"saved_{ef}"] = search(saved, Q, ef)
        labels[f"l2aug_{ef}"] = search(l2, Qa, ef)
    top, score_mean, hits = exact_pass(Q, X, labels)

    norm_rank = xn.argsort().argsort() / (len(xn) - 1)  # 0 smallest norm, 1 largest
    mean_dir = X.mean(0)
    return {
        "run": run, "items": len(X), "dim": X.shape[1], "queries": len(Q),
        "item_norm": summary(xn),
        "query_norm": summary(qn),
        "top10_item_norm_mean": float(xn[top].mean()),
        "top10_norm_percentile_mean": float(norm_rank[top].mean()),
        "top10_share_in_top1pct_norm": float((norm_rank[top] >= 0.99).mean()),
        "distinct_top10_items": int(len(np.unique(top))),
        "norm_of_mean_item_over_mean_norm": float(np.linalg.norm(mean_dir) / xn.mean()),
        "cos_query_mean_item_dir": summary(Q @ mean_dir / (qn * np.linalg.norm(mean_dir))),
        "score_mean_all_items": score_mean,
        "ip_graph": graph_stats(in_degree0(ip), top, xn),
        "l2aug_graph": graph_stats(in_degree0(l2), top, xn),
        "hnsw_ip": {
            ef: {
                "rebuilt": stat(hits[f"rebuilt_{ef}"]),
                "saved": stat(hits[f"saved_{ef}"]),
                "rows_identical_to_saved": float(
                    (labels[f"rebuilt_{ef}"] == labels[f"saved_{ef}"]).all(1).mean()
                ),
            }
            for ef in EFS
        },
        "hnsw_l2_augmented_post_hoc": {ef: stat(hits[f"l2aug_{ef}"]) for ef in EFS},
    }


if __name__ == "__main__":
    idx_dir, out_path, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    results = []
    for run in runs:
        results.append(diagnose(idx_dir, run))
        print(json.dumps(results[-1]), flush=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
