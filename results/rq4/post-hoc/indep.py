"""Independent check of RQ4's low gSASRec recall (read only; no seqrec import, no data).

Per run: the checkpoint's output table rows 1..N against the saved IndexFlatIP; my own exact
top 10 in float64; HNSW and IVF rebuilt from the checkpoint (not from the saved index) and
searched with the saved latency query vectors; the saved HNSW and IVF searched too; mechanism
checks (item order permuted, MIPS->L2 reduction, IVF coarse coverage of the exact top 10).

usage: python -I indep.py <runs root> <index dir> <out json> <run_id>...
"""

import hashlib
import io
import json
import math
import sys

import faiss
import numpy as np
import torch

K = 10
CH = 2048
faiss.omp_set_num_threads(2)


def exact_top(Q, X):
    """float64 exact scores: per query the 10th largest score, and the ids of the top 10."""
    tenth = np.empty(len(Q))
    top = np.empty((len(Q), K), np.int64)
    X64 = X.astype(np.float64)
    for a in range(0, len(Q), CH):
        S = Q[a : a + CH].astype(np.float64) @ X64.T
        part = np.argpartition(-S, K - 1, axis=1)[:, :K]
        top[a : a + CH] = part
        tenth[a : a + CH] = np.take_along_axis(S, part, 1).min(1)
    return tenth, top


def recall(Q, X, tenth, labels):
    """Share of the 10 returned ids (faiss ids 0..N-1, -1 empty) whose float64 exact score is at
    least the 10th largest, with a relative slack of 1e-6 for fp32 rounding."""
    X64 = X.astype(np.float64)
    out = np.empty(len(Q))
    for a in range(0, len(Q), CH):
        lab = labels[a : a + CH]
        ok = lab >= 0
        got = np.einsum("bd,bkd->bk", Q[a : a + CH].astype(np.float64), X64[np.where(ok, lab, 0)])
        t = tenth[a : a + CH, None]
        out[a : a + CH] = ((got >= t - 1e-6 * np.abs(t)) & ok).sum(1) / K
    return out


def build(kind, X, metric=faiss.METRIC_INNER_PRODUCT):
    faiss.omp_set_num_threads(1)
    d = X.shape[1]
    if kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, 32, metric)
        idx.hnsw.efConstruction = 40
    else:
        q = faiss.IndexFlatIP(d) if metric == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(d)
        idx = faiss.IndexIVFFlat(q, d, round(math.sqrt(len(X))), metric)
        idx.train(X)

    idx.add(X)
    faiss.omp_set_num_threads(2)
    return idx


def search(idx, kind, p, Q):
    if kind == "hnsw":
        sp = faiss.SearchParametersHNSW()
        sp.efSearch = p
    else:
        sp = faiss.SearchParametersIVF()
        sp.nprobe = p
    return idx.search(Q, K, params=sp)[1]


def one(runs_root, idx_dir, run):
    ds = run.split("-loo-")[0].split("-", 2)
    arm = run.split("-loo-")[0]
    dataset = next(d for d in ("ml-1m", "steam", "video-games") if arm.endswith("-" + d))
    arm = arm.removesuffix("-" + dataset)
    rd = f"{runs_root}/m3-final-{dataset}/{run}"
    raw = open(f"{rd}/best.pt", "rb").read()
    summary = json.load(open(f"{rd}/summary.json"))
    cfg = json.load(open(f"{rd}/config.json"))
    hash_ok = hashlib.sha256(raw).hexdigest()[:16] == summary["checkpoint_hash"]
    w = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["net"]
    table = w["output.weight"] if "output.weight" in w else w["item.weight"]
    T = table.numpy().astype(np.float32)
    X = np.ascontiguousarray(T[1:])
    flat = faiss.read_index(f"{idx_dir}/{run}.flat.faiss")
    Xs = flat.reconstruct_n(0, flat.ntotal)
    z = np.load(f"{idx_dir}/{run}.queries.npz")
    Q = np.ascontiguousarray(
        np.concatenate([z["single"], z["batches"].reshape(-1, X.shape[1])]).astype(np.float32)
    )
    n = len(X)
    nlist = round(math.sqrt(n))
    nprobe = round(nlist / 10)
    tenth, top = exact_top(Q, X)
    res = {
        "run": run, "arm": arm, "dataset": dataset, "hash_ok": hash_ok,
        "shared_output": "output.weight" not in w, "cfg_shared_output": cfg["params"].get("shared_output"),
        "table_rows": len(T), "items": n, "n_items_npz": int(z["n_items"]),
        "pad_row_norm": float(np.linalg.norm(T[0])),
        "ckpt_equals_saved_flat": bool(np.array_equal(X, Xs)),
        "ckpt_shifted_equals_saved_flat": bool(len(T) > n and np.array_equal(T[:-1], Xs)),
        "queries": len(Q), "nlist": nlist, "nprobe": nprobe,
    }
    # saved and rebuilt indexes
    for kind, p in (("hnsw", 16), ("hnsw", 64), ("hnsw", 256), ("ivf", nprobe)):
        saved = faiss.read_index(f"{idx_dir}/{run}.{kind}.faiss")
        ls = search(saved, kind, p, Q)
        mine = build(kind, X)
        lm = search(mine, kind, p, Q)
        res[f"{kind}{p}_saved"] = float(recall(Q, X, tenth, ls).mean())
        res[f"{kind}{p}_rebuilt"] = float(recall(Q, X, tenth, lm).mean())
        res[f"{kind}{p}_same_rows"] = float((ls == lm).all(1).mean())
    # item order permuted before the build: id-order artefact?
    rng = np.random.default_rng(7)
    perm = rng.permutation(n)
    for kind, p in (("hnsw", 16), ("ivf", nprobe)):
        idx = build(kind, np.ascontiguousarray(X[perm]))
        lab = search(idx, kind, p, Q)
        lab = np.where(lab >= 0, perm[np.maximum(lab, 0)], -1)
        res[f"{kind}{p}_permuted"] = float(recall(Q, X, tenth, lab).mean())
    # MIPS -> L2 reduction (one added coordinate), the same build parameters
    xn = np.linalg.norm(X, axis=1)
    Xa = np.ascontiguousarray(np.hstack([X, np.sqrt(np.maximum(xn.max() ** 2 - xn**2, 0))[:, None]]).astype(np.float32))
    Qa = np.ascontiguousarray(np.hstack([Q, np.zeros((len(Q), 1), np.float32)]))
    for kind, p in (("hnsw", 16), ("ivf", nprobe)):
        idx = build(kind, Xa, faiss.METRIC_L2)
        res[f"{kind}{p}_l2_reduction"] = float(recall(Q, X, tenth, search(idx, kind, p, Qa)).mean())
    # IVF: coverage of the exact top 10 by the probed lists, and where the top items' lists rank
    ivf = build("ivf", X)
    cent = ivf.quantizer.reconstruct_n(0, nlist)
    _, assign = ivf.quantizer.search(X, 1)
    assign = assign[:, 0]
    sizes = np.bincount(assign, minlength=nlist)
    order = np.argsort(-(Q @ cent.T), axis=1)  # probe order by <q, centroid>
    rank_of_list = np.empty_like(order)
    rows = np.arange(len(Q))[:, None]
    rank_of_list[rows, order] = np.arange(nlist)[None, :]
    lr = rank_of_list[rows, assign[top]]  # (B, 10) probe rank of each exact top-10 item's list
    res["ivf_centroid_norm_mean"] = float(np.linalg.norm(cent, axis=1).mean())
    res["ivf_list_size_min_max"] = [int(sizes.min()), int(sizes.max())]
    res["ivf_top10_in_probed_share"] = float((lr < nprobe).mean())
    res["ivf_top10_list_rank_median"] = float(np.median(lr))
    res["ivf_distinct_lists_of_top10_mean"] = float(np.mean([len(set(r)) for r in assign[top]]))
    # geometry
    m = X.mean(0)
    res["norm_cv"] = float(xn.std() / xn.mean())
    res["mean_dir_ratio"] = float(np.linalg.norm(m) / xn.mean())
    res["cos_q_mean"] = float(np.mean(Q @ m / (np.linalg.norm(Q, axis=1) * np.linalg.norm(m))))
    nr = xn.argsort().argsort() / (n - 1)
    res["top10_norm_pct"] = float(nr[top].mean())
    res["top10_score_max_mean"] = float(np.mean([(Q[i].astype(np.float64) @ X[top[i]].T.astype(np.float64)).max() for i in range(0, len(Q), 97)]))
    return res


if __name__ == "__main__":
    runs_root, idx_dir, out, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    res = []
    for r in runs:
        res.append(one(runs_root, idx_dir, r))
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
