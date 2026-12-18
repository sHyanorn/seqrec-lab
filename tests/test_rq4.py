"""RQ4 (METHODS 10, D084): reproduction, vectors, indexes, measures, latency harness and
isolation, on synthetic data and small models trained on CPU."""

import csv
import functools
import gc
import hashlib
import json
import os
import shutil
import time
import weakref
from dataclasses import replace
from pathlib import Path

import faiss
import numpy as np
import pytest
import torch
from planted import planted_frame
from scipy import stats

from seqrec import models  # noqa: F401  registers the arms
from seqrec.data import splits as split_types
from seqrec.data.preprocess import build_log
from seqrec.data.stats import log_stats, split_stats, write_csv
from seqrec.data.store import build_splits, load_log, load_splits, log_path
from seqrec.eval.ranking import evaluate
from seqrec.rq4 import hypothesis, latency, runs, search
from seqrec.runner import run as run_mod
from seqrec.runner.config import RunConfig

CPU = torch.device("cpu")
QUIET = {"log": lambda _: None}
PARAMS = {"dim": 32, "lr": 3e-3}


def _cfg(seed, arm="sasrec-ce"):
    return RunConfig(
        "b", "ml-1m", "loo", arm, seed, "final", params=PARAMS, max_epochs=3, patience=3,
        start_limit=0, max_len=30,
    )  # fmt: skip


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Three trained final runs on planted data, seed 1 tested once, and the statistics of
    the data as `seqrec data prepare` writes them."""
    root = tmp_path_factory.mktemp("rq4")
    data = root / "data"
    build_log(planted_frame(n_items=150, users=500, length=(20, 40))).save(log_path(data, "ml-1m"))
    load_splits.cache_clear()
    runs_dir = root / "runs"
    cfgs = [_cfg(1), _cfg(2), _cfg(1, "gsasrec")]
    for cfg in cfgs:
        run_mod.execute(cfg, runs_dir, data, CPU, **QUIET)
    run_mod.test_run(cfgs[0], runs_dir, data, CPU, **QUIET)
    log = load_log(data, "ml-1m")
    splits, _ = build_splits(log, "loo")
    stats_csv = root / "stats.csv"
    write_csv(
        stats_csv,
        [log_stats("ml-1m", log, {"rows_read": len(log), "rows_skipped": 0}),
         split_stats("ml-1m", splits)],
    )  # fmt: skip
    load_splits.cache_clear()
    yield {"data": data, "stats": stats_csv, "dirs": [runs_dir / "b" / c.run_id for c in cfgs]}
    load_splits.cache_clear()


def _copy(run_dir, tmp_path):
    out = tmp_path / run_dir.name
    shutil.copytree(run_dir, out)
    return out


def _verify(run_dir, ws, prepared=None):
    committed = runs.fingerprints(ws["stats"])
    return runs.verify(runs.load(run_dir, ws["data"]), committed, prepared or committed)[0]


# Reproduction (D084)


def test_a_trained_run_reproduces(trained):
    record = _verify(trained["dirs"][0], trained)
    assert record["passed"] and record["difference"] == 0


def test_a_flipped_byte_in_the_checkpoint_stops_the_run(trained, tmp_path):
    run_dir = _copy(trained["dirs"][0], tmp_path)
    best = bytearray((run_dir / "best.pt").read_bytes())
    best[len(best) // 2] ^= 0x01
    (run_dir / "best.pt").write_bytes(bytes(best))
    with pytest.raises(runs.ReproductionError, match="best.pt should hash to"):
        runs.load(run_dir, trained["data"])


def test_another_seeds_checkpoint_fails_the_ndcg_check(trained, tmp_path):
    """Seed 2's weights in seed 1's directory, with the hash made to match: only the
    validation NDCG@10 can catch it. On these runs the seeds differ by more than 1e-3."""
    one, two = trained["dirs"][:2]
    summaries = [json.loads((d / "summary.json").read_text()) for d in (one, two)]
    gap = abs(summaries[0]["validation"]["ndcg@10"] - summaries[1]["validation"]["ndcg@10"])
    assert gap > runs.NDCG_TOLERANCE
    run_dir = _copy(one, tmp_path)
    shutil.copy(two / "best.pt", run_dir / "best.pt")
    summary = summaries[0] | {"checkpoint_hash": summaries[1]["checkpoint_hash"]}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    record = _verify(run_dir, trained)
    assert not record["passed"] and abs(record["difference"]) > runs.NDCG_TOLERANCE


def test_other_data_fail_the_fingerprint_checks(trained):
    committed = runs.fingerprints(trained["stats"])
    other = {key: "0" * 16 for key in committed}
    run = runs.load(trained["dirs"][0], trained["data"])
    record, _ = runs.verify(run, committed, other)
    assert not record["passed"] and not record["data"]
    record, _ = runs.verify(run, other, other)
    assert not record["passed"] and not record["full_fingerprint"]
    record, _ = runs.verify(replace(run, log_fingerprint="0" * 16), committed, committed)
    assert not record["passed"] and not record["data"]
    record, _ = runs.verify(replace(run, train_fingerprint="0" * 16), committed, committed)
    assert not record["passed"] and not record["train_fingerprint"]


def test_a_checkpoint_saved_from_the_gpu_loads_on_the_cpu(trained, tmp_path, monkeypatch):
    """The Pods saved best.pt from CUDA tensors; torch records the device with each tensor."""
    run_dir = _copy(trained["dirs"][0], tmp_path)
    weights = torch.load(run_dir / "best.pt", weights_only=True)
    with monkeypatch.context() as m:
        m.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        torch.save(weights, run_dir / "best.pt")
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="CUDA"):
        m.setattr(torch.cuda, "is_available", lambda: False)  # a machine without CUDA
        torch.load(run_dir / "best.pt", weights_only=True)  # fails there without a device
    summary = json.loads((run_dir / "summary.json").read_text())
    digest = hashlib.sha256((run_dir / "best.pt").read_bytes()).hexdigest()[:16]
    (run_dir / "summary.json").write_text(json.dumps(summary | {"checkpoint_hash": digest}))
    assert _verify(run_dir, trained)["passed"]


def test_rq4_takes_leave_one_out_final_runs_of_the_four_arms_only(trained, tmp_path):
    run_dir = _copy(trained["dirs"][0], tmp_path)
    config = json.loads((run_dir / "config.json").read_text())
    (run_dir / "config.json").write_text(json.dumps(config | {"phase": "anchor"}))
    with pytest.raises(ValueError, match="leave-one-out final runs"):
        runs.load(run_dir, trained["data"])


# The published checkpoints (D091)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = os.environ.get("SEQREC_CHECKPOINTS")  # the directory `fetch` unpacked
REPRODUCED = 3.1e-6  # above 3.05e-06, the largest GPU-to-CPU difference in reproduction.csv
NUMBERS = ("validation_ndcg@10", "summary_ndcg@10", "difference")


def _records(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def _differences(found: Path, committed: Path) -> list[str]:
    """Each value of `committed` that `found` does not give again: a number off by more
    than REPRODUCED, any other value at all."""
    ours, out = _records(found), []
    for run_id, row in _records(committed).items():
        got = ours.get(run_id, {"error": "not recomputed"})
        for key, value in row.items():
            mine = got.get(key, "")
            if not (
                abs(float(mine) - float(value)) <= REPRODUCED
                if key in NUMBERS and mine
                else mine == value
            ):
                out.append(f"{run_id} {key}: {mine or got.get('error')} against {value}")
    return out


@pytest.mark.skipif(not CHECKPOINTS, reason="SEQREC_CHECKPOINTS names no unpacked checkpoints")
def test_the_published_checkpoints_give_the_committed_reproduction(tmp_path):
    """Each run of results/rq4/reproduction.csv from the release's files, on CPU, with the
    data that `seqrec data prepare` writes to data/."""
    committed = ROOT / "results" / "rq4" / "reproduction.csv"
    dirs = [
        Path(CHECKPOINTS) / f"m3-final-{r['dataset']}" / run_id
        for run_id, r in _records(committed).items()
    ]
    stats = ROOT / "results" / "data" / "stats.csv"
    runs.verify_runs(dirs, ROOT / "data", stats, stats, tmp_path / "reproduction.csv")
    assert _differences(tmp_path / "reproduction.csv", committed) == []


def test_the_same_checkpoint_gives_the_same_reproduction(trained, tmp_path):
    args = (trained["data"], trained["stats"], trained["stats"])
    runs.verify_runs(trained["dirs"][:1], *args, tmp_path / "committed.csv")
    runs.verify_runs(trained["dirs"][:1], *args, tmp_path / "found.csv")
    assert _differences(tmp_path / "found.csv", tmp_path / "committed.csv") == []


def test_one_wrong_tensor_fails_the_reproduction(trained, tmp_path):
    """Seed 1's item table shifted by one row: the file differs from its record, and with the
    record's hash made to match, the recomputed NDCG@10 tells."""
    args = (trained["data"], trained["stats"], trained["stats"])
    committed, found = tmp_path / "committed.csv", tmp_path / "found.csv"
    runs.verify_runs(trained["dirs"][:1], *args, committed)
    run_dir = _copy(trained["dirs"][0], tmp_path)
    weights = torch.load(run_dir / "best.pt", weights_only=True)
    weights["net"]["item.weight"] = weights["net"]["item.weight"].roll(1, dims=0)
    torch.save(weights, run_dir / "best.pt")
    runs.verify_runs([run_dir], *args, found)
    wrong_file = _differences(found, committed)
    assert any("checkpoint_hash" in d and "best.pt should hash to" in d for d in wrong_file)
    summary = json.loads((run_dir / "summary.json").read_text())
    digest = run_mod.file_hash(run_dir / "best.pt")
    (run_dir / "summary.json").write_text(json.dumps(summary | {"checkpoint_hash": digest}))
    found.unlink()
    runs.verify_runs([run_dir], *args, found)
    assert {d.split()[1].rstrip(":") for d in _differences(found, committed)} >= {
        "checkpoint_hash", "validation_ndcg@10", "difference"
    }  # fmt: skip


# Vectors and the two run checks


def test_query_times_item_table_equals_scores(trained):
    run = runs.load(trained["dirs"][0], trained["data"])
    items = search.item_vectors(run.model.net)
    queries, result = search.validation_queries(run.model.net, run.validation, run.max_len)
    assert items.shape == (run.validation.n_items, 32) and len(queries) == len(run.validation)
    assert runs.check_scores(run, queries, items) <= runs.SCORE_TOLERANCE
    assert result.metrics == evaluate(run.model.score, run.validation, run.max_len).metrics


def test_query_vectors_do_not_keep_each_batchs_hidden_states(trained, monkeypatch):
    """A batch's (B, L, d) output is freed before the next forward pass; kept alive through the
    query vectors it would take 14.4 GB on Steam at d = 256."""
    run = runs.load(trained["dirs"][0], trained["data"])
    net, forward = run.model.net, run.model.net.forward
    outputs, alive = [], []

    def recording(ids):
        gc.collect()
        alive.append(sum(out() is not None for out in outputs))
        out = forward(ids)
        outputs.append(weakref.ref(out))
        return out

    monkeypatch.setattr(net, "forward", recording)
    monkeypatch.setattr(search, "evaluate", functools.partial(evaluate, batch_size=100))
    search.validation_queries(net, run.validation, run.max_len)
    assert len(outputs) > 1 and alive == [0] * len(outputs)


def test_the_flat_masked_path_gives_the_exact_validation_ndcg(trained):
    run = runs.load(trained["dirs"][2], trained["data"])
    queries, result = search.validation_queries(run.model.net, run.validation, run.max_len)
    exact = result.metrics["ndcg@10"]
    rows = runs.measure_run(run, queries, exact)
    flat = next(r for r in rows if r["index"] == "flat")
    assert flat["ndcg@10"] == pytest.approx(exact, abs=1e-12)
    assert flat["recall@10"] == 1.0
    assert {r["index"] for r in rows} == set(search.KINDS)
    assert all(r["users"] == len(run.validation) for r in rows)


# Indexes on synthetic vectors


def _vectors(n=600, d=16, queries=200, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((20, d))
    items = centres[rng.integers(0, 20, n)] + 0.3 * rng.standard_normal((n, d))
    q = centres[rng.integers(0, 20, queries)] + 0.3 * rng.standard_normal((queries, d))
    return items.astype(np.float32), q.astype(np.float32)


def test_exhaustive_settings_return_the_exact_top_10():
    items, q = _vectors()
    exact = search.exact_scores(q, items)
    top = exact.topk(10, dim=1).indices.numpy()  # columns are item ids
    hnsw, ivf = search.build("hnsw", items), search.build("ivf", items)
    for found in (
        search.search(hnsw, "hnsw", len(items), q, 10),
        search.search(ivf, "ivf", search.nlist_of(len(items)), q, 10),
        search.search(search.build("flat", items), "flat", 0, q, 10),
    ):
        assert np.array_equal(found, top)
        assert search.recall_at_10(found, exact).min() == 1.0


def test_a_tie_at_rank_10_counts_against_neither_index():
    items, q = _vectors(n=100, queries=1)
    exact = search.exact_scores(q, items)
    order = exact[0].argsort(descending=True).numpy()  # item ids, best first
    items[order[10] - 1] = items[order[9] - 1]  # items at ranks 10 and 11 tie
    exact = search.exact_scores(q, items)
    assert exact[0, order[9]] == exact[0, order[10]]
    first, second = order[:10].copy(), np.r_[order[:9], order[10]]
    for found in (first, second):
        assert search.recall_at_10(found[None], exact)[0] == 1.0
    assert search.recall_at_10(np.r_[order[:9], order[11]][None], exact)[0] == 0.9


def test_an_empty_place_counts_as_a_miss():
    items, q = _vectors(n=100, queries=1)
    exact = search.exact_scores(q, items)
    found = exact.topk(10, dim=1).indices.numpy()
    found[0, -1] = 0
    assert search.recall_at_10(found, exact)[0] == 0.9


def test_a_second_build_gives_the_same_index():
    items, q = _vectors(n=2000)
    for kind, param in (("hnsw", 16), ("ivf", 4)):
        one = search.search(search.build(kind, items), kind, param, q, 10)
        two = search.search(search.build(kind, items), kind, param, q, 10)
        assert np.array_equal(one, two)


def test_a_larger_k_does_not_widen_the_hnsw_search():
    """D084: the first 10 results at efSearch 16 are the same for k = 10 and k = 200."""
    items, q = _vectors(n=5000, d=32, queries=300)
    index = search.build("hnsw", items)
    ten = search.search(index, "hnsw", 16, q, 10)
    wide = search.search(index, "hnsw", 16, q, 200)
    assert np.array_equal(ten, wide[:, :10])
    assert (wide == 0).any()  # the search reached fewer than 200 items: empty places
    assert search.recall_at_10(ten, search.exact_scores(q, items)).mean() < 1  # approximate


def test_the_search_points_of_d084():
    assert [search.nlist_of(n) for n in (3416, 11961, 25612)] == [58, 109, 160]
    assert (search.nlist_of(162035), search.primary_nprobe(162035)) == (403, 40)  # D086
    assert [search.primary_nprobe(n) for n in (3416, 11961, 25612)] == [6, 11, 16]
    ivf = {n: [p for k, p in search.search_points(n) if k == "ivf"] for n in (3416, 11961, 25612)}
    assert ivf == {
        3416: [1, 2, 4, 6, 8, 16, 32],
        11961: [1, 2, 4, 8, 11, 16, 32, 64],
        25612: [1, 2, 4, 8, 16, 32, 64],
    }
    assert [p for k, p in search.search_points(3416) if k == "hnsw"] == [16, 32, 64, 128, 256]
    assert search.primary_point("hnsw", 3416) == 16
    index = search.build("hnsw", _vectors(n=100, queries=1)[0])  # index.hnsw points into it
    assert index.hnsw.nb_neighbors(1) == 32  # M: links per node above level 0, which keeps 2M
    assert index.hnsw.efConstruction == 40


def test_masked_ndcg_drops_history_and_counts_ties_against_the_target():
    scores = torch.tensor([[float("-inf"), 5.0, 4.0, 4.0, 3.0, 2.0]])
    history = torch.tensor([[False, True, False, False, False, False]])
    # target 3 ties with item 2; item 1 is history and dropped; place 0 is empty
    ndcg, short = search.masked_ndcg(np.array([[1, 2, 3, 0]]), scores, history, np.array([3]))
    assert ndcg[0] == pytest.approx(1 / np.log2(3)) and short[0]
    ndcg, _ = search.masked_ndcg(np.array([[1, 2, 4]]), scores, history, np.array([3]))
    assert ndcg[0] == 0  # target not returned


# Isolation (METHODS 11.6, D084)


def test_rq4_refuses_any_split_but_validation(trained):
    splits, _ = load_splits(trained["data"], "ml-1m", "loo")
    test = splits.test.unseal("read")  # test code only; src/seqrec/rq4 never unseals
    run = runs.load(trained["dirs"][0], trained["data"])
    with pytest.raises(ValueError, match="validation split only"):
        search.validation_queries(run.model.net, test, run.max_len)
    items = search.item_vectors(run.model.net)
    with pytest.raises(ValueError, match="validation split only"):
        search.measure({}, np.zeros((len(test), 32), np.float32), items, test)


def test_rq4_reads_no_test_data(trained, monkeypatch):
    """Load, verify and measure with every opening of the test split but the invariant
    checks' made to fail."""
    load_splits(trained["data"], "ml-1m", "loo")  # built, and checked, before the patch
    unseal = split_types.TestHandle.unseal

    def checks_only(self, purpose):
        if purpose != "check":
            raise AssertionError(f"test split opened for {purpose!r}")
        return unseal(self, purpose)

    monkeypatch.setattr(split_types.TestHandle, "unseal", checks_only)
    run = runs.load(trained["dirs"][0], trained["data"])
    record, queries = runs.verify(run, *[runs.fingerprints(trained["stats"])] * 2)
    runs.measure_run(run, queries, record["validation_ndcg@10"])


def _tree(run_dir: Path) -> dict:
    return {
        p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(run_dir.iterdir())
    }


def test_rq4_leaves_a_tested_run_directory_unchanged(trained, tmp_path):
    run_dir = trained["dirs"][0]
    assert (run_dir / "test_access.jsonl").exists()
    before = _tree(run_dir)
    out = tmp_path / "runs.csv"
    runs.measure_runs([run_dir], trained["data"], trained["stats"], trained["stats"], out, **QUIET)
    assert _tree(run_dir) == before


# Commands and files


def test_measure_resumes_after_the_runs_already_written(trained, tmp_path, monkeypatch):
    out = tmp_path / "runs.csv"
    args = (trained["data"], trained["stats"], trained["stats"], out)
    runs.measure_runs(trained["dirs"][:1], *args, **QUIET)
    first = out.read_text()

    def must_not_run(*a, **k):
        raise AssertionError("measured again")

    monkeypatch.setattr(runs, "measure_run", must_not_run)
    runs.measure_runs(trained["dirs"][:1], *args, **QUIET)
    assert out.read_text() == first
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(search.search_points(int(rows[0]["items"])))


def test_a_run_that_does_not_reproduce_stops_measure(trained, tmp_path):
    run_dir = _copy(trained["dirs"][0], tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["validation"]["ndcg@10"] += 0.01
    (run_dir / "summary.json").write_text(json.dumps(summary))
    out = tmp_path / "runs.csv"
    with pytest.raises(runs.ReproductionError, match="does not reproduce"):
        runs.measure_runs([run_dir], trained["data"], trained["stats"], trained["stats"], out)
    assert not out.exists()


def test_verify_writes_every_run_reports_the_failures_and_resumes(trained, tmp_path, monkeypatch):
    bad = _copy(trained["dirs"][1], tmp_path)
    (bad / "best.pt").write_bytes(b"x" + (bad / "best.pt").read_bytes()[1:])
    out = tmp_path / "verify.csv"
    args = (trained["data"], trained["stats"], trained["stats"], out)
    failed = runs.verify_runs([trained["dirs"][0], bad], *args)
    assert [r["run_id"] for r in failed] == [bad.name]
    with out.open() as f:
        assert [r["passed"] for r in csv.DictReader(f)] == ["True", "False"]
    first = out.read_text()

    def must_not_run(*a, **k):
        raise AssertionError("verified again")

    monkeypatch.setattr(runs, "verify", must_not_run)
    assert [r["run_id"] for r in runs.verify_runs([trained["dirs"][0], bad], *args)] == [bad.name]
    assert out.read_text() == first


def test_the_latency_harness_writes_rounds_summary_and_machine(trained, tmp_path, monkeypatch):
    def few_users(n):
        return latency.latency_users(n, single=30, batch=8, batches=4)

    monkeypatch.setattr(runs, "latency_users", few_users)
    monkeypatch.setattr(latency, "WARMUP", 5)
    saved = tmp_path / "saved"
    runs.measure_runs(trained["dirs"][:2], trained["data"], trained["stats"], trained["stats"],
                      tmp_path / "runs.csv", save_dir=saved, **QUIET)  # fmt: skip
    summary = latency.run_latency(saved, tmp_path / "out", rounds=2, **QUIET)
    assert len(summary) == 2 * len(search.KINDS)
    assert all(r["rounds"] == 2 and r["single_median_spread"] >= 0 for r in summary)
    with (tmp_path / "out" / "latency_rounds.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2 * 2 * len(search.KINDS)
    record = json.loads((tmp_path / "out" / "latency_machine.json").read_text())
    assert record["faiss"] == faiss.__version__ and record["single_threads"] == 1


class SlowIndex:
    """Records each search and takes at least 1 ms over it."""

    def __init__(self):
        self.calls = []

    def search(self, queries, k, params=None):
        self.calls.append(len(queries))
        time.sleep(0.001)
        return None, np.zeros((len(queries), k), dtype=np.int64)


def test_latency_warms_up_untimed_and_times_each_search():
    rng = np.random.default_rng(0)
    index = SlowIndex()
    single = latency.time_single(index, "flat", 0, rng.random((30, 4), np.float32), warmup=5)
    assert len(single) == 30 and index.calls == [1] * 35 and single.min() >= 1e6
    index = SlowIndex()
    batches = latency.time_batches(index, "flat", 0, rng.random((5, 8, 4), np.float32))
    assert len(batches) == 4 and index.calls == [8] * 5 and batches.min() >= 1e6


def test_each_user_is_searched_with_its_own_k_prime(trained, monkeypatch):
    """k' = min(N, 10 + h), h the user's whole validation input (D084)."""
    run = runs.load(trained["dirs"][0], trained["data"])
    queries, _ = search.validation_queries(run.model.net, run.validation, run.max_len)
    user_of = {q.tobytes(): u for u, q in enumerate(queries)}
    assert len(user_of) == len(queries)
    calls = []
    real = search.search

    def recording(index, kind, param, q, k):
        calls.append((kind, param, k, [user_of[row.tobytes()] for row in q]))
        return real(index, kind, param, q, k)

    monkeypatch.setattr(search, "search", recording)
    items = search.item_vectors(run.model.net)
    search.measure({k: search.build(k, items) for k in search.KINDS}, queries, items,
                   run.validation, batch_size=64)  # fmt: skip
    k_prime = np.minimum(run.validation.n_items, 10 + run.validation.inputs.lengths())
    assert (k_prime > 10).all()  # masked searches are told apart from the top-10 ones by k
    for point in search.search_points(run.validation.n_items):
        masked = [(k, u) for kind, param, k, u in calls if (kind, param) == point and k > 10]
        assert sorted(u for _, users in masked for u in users) == list(range(len(queries)))
        assert all(k_prime[u] == k for k, users in masked for u in users)


def test_latency_users_are_fixed_and_distinct_within_each_group():
    single, batches = latency.latency_users(6040)
    again = latency.latency_users(6040)
    assert np.array_equal(single, again[0]) and np.array_equal(batches, again[1])
    assert len(set(single)) == 2000 and batches.shape == (101, 256)
    assert all(len(set(b)) == 256 for b in batches)


def test_the_rq4_files_are_not_taken_for_exports_of_another_machine(tmp_path):
    from seqrec.runner.export import earlier_exports

    (tmp_path / "results" / "rq4").mkdir(parents=True)
    assert earlier_exports(tmp_path / "results") == [tmp_path / "results" / "laptop"]


# Hypothesis (D084)


def test_welch_interval_matches_scipy():
    rng = np.random.default_rng(3)
    for n_a, n_b in ((10, 10), (5, 6), (6, 10)):
        a, b = rng.normal(0.9, 0.01, n_a), rng.normal(0.88, 0.02, n_b)
        ours = hypothesis.welch_interval(a, b)
        theirs = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
        assert ours == pytest.approx((theirs.low, theirs.high), rel=1e-10)


def _recall(*means):
    return dict(zip(hypothesis.ARMS, ([m, m + 0.001, m - 0.001] for m in means), strict=True))


def test_the_three_readings_of_the_hypothesis():
    near = _recall(0.900, 0.901, 0.902, 0.903)
    assert len(hypothesis.pairs(near)) == 6
    assert hypothesis.reading(hypothesis.pairs(near)) == hypothesis.DOES_NOT_HOLD
    far = _recall(0.900, 0.901, 0.902, 0.850)
    assert hypothesis.reading(hypothesis.pairs(far)) == hypothesis.HOLDS
    wide = _recall(0.900, 0.901, 0.902, 0.903) | {"gsasrec": [0.80, 0.90, 1.00]}
    assert hypothesis.reading(hypothesis.pairs(wide)) == hypothesis.NOT_DECIDED


def test_a_pair_without_an_interval_leaves_the_hypothesis_not_decided():
    one_run = _recall(0.900, 0.901, 0.902, 0.903) | {"gsasrec": [0.9]}
    pairs = hypothesis.pairs(one_run)
    assert sum(p["low"] is None for p in pairs) == 3
    assert hypothesis.reading(pairs) == hypothesis.NOT_DECIDED
    no_variance = _recall(0.900, 0.901, 0.902, 0.903) | {
        "sasrec-ss": [0.901, 0.901], "gsasrec": [0.901, 0.901],
    }  # fmt: skip
    assert hypothesis.reading(hypothesis.pairs(no_variance)) == hypothesis.NOT_DECIDED
    missing = {a: v for a, v in _recall(0.9, 0.9, 0.9, 0.8).items() if a != "gsasrec"}
    assert hypothesis.reading(hypothesis.pairs(missing)) == hypothesis.NOT_DECIDED
    beyond = one_run | {"sasrec-bce": [0.80, 0.801, 0.799]}
    assert hypothesis.reading(hypothesis.pairs(beyond)) == hypothesis.HOLDS
