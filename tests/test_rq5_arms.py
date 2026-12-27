"""A6 and A7 as arms (D087, D088): training, scoring and precision, each reference's
initialisation, their tuning spaces, and their place outside RQ4's large catalogue and
outside every RQ1 and RQ2 analysis."""

import csv
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import assert_same_step, one_step, random_frame

from seqrec.analysis import bootstrap, confirm, power
from seqrec.cli import main as cli_main
from seqrec.data.preprocess import build_log
from seqrec.data.registry import EXTENSION, EXTENSION_ARMS, RQ5_ARMS, RQ5_SEEDS, to_seconds
from seqrec.data.store import build_splits, load_splits, log_path
from seqrec.models import esasrec, hstu, trainer
from seqrec.runner import run as run_mod
from seqrec.runner.batch import SeedCountRefused, require_seed_record
from seqrec.runner.config import Plan, RunConfig, default_limits
from seqrec.runner.run import ARMS
from seqrec.runner.tune import OUTPUT, SHARED_SPACE, SPACES

CPU = torch.device("cpu")
QUIET = {"log": lambda _: None}
REPO = Path(__file__).resolve().parents[1]
NETS = {"hstu": hstu.HSTU, "esasrec": esasrec.ESASRec}


@pytest.fixture(scope="module")
def train():
    splits, _ = build_splits(build_log(random_frame()), "loo")
    return splits.train


def cfg(arm, dataset="ml-1m", **params):
    return RunConfig("rq5-b", dataset, "loo", arm, 1, "tune", params=params, max_len=8)


def inputs_and_times(train, rows=3, length=8):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, train.n_items + 1, (rows, length), generator=g)
    times = torch.randint(0, 10**6, (rows, length), generator=g).sort(dim=1).values
    return ids, times


def score(model, ids, times):
    return model.score(ids, times) if model.timed else model.score(ids)


def test_the_arms_of_rq5_are_the_two_new_ones():
    assert RQ5_ARMS == ("hstu", "esasrec") and set(RQ5_ARMS) <= set(ARMS)
    assert ARMS["hstu"].timed is True and ARMS["esasrec"].timed is False
    assert [default_limits(arm) for arm in RQ5_ARMS] == [(300, 30)] * 2  # as SASRec (5.2)


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_each_arm_trains_and_scores_in_fp32(arm, train):
    model = ARMS[arm](cfg(arm, dim=16), train, CPU)
    assert np.isfinite(model.train_epoch(train, 0)["loss"])
    scores = score(model, *inputs_and_times(train))
    assert scores.shape == (3, train.n_items + 1) and scores.dtype == torch.float32
    assert torch.isfinite(scores).all()


def test_a_model_is_scored_with_times_exactly_when_it_reads_them(train):
    ids, times = inputs_and_times(train)
    with pytest.raises(TypeError, match="exactly when it reads them"):
        ARMS["hstu"](cfg("hstu", dim=16), train, CPU).score(ids)
    for arm in ("esasrec", "sasrec-ce", "bert4rec"):
        with pytest.raises(TypeError, match="exactly when it reads them"):
            ARMS[arm](cfg(arm, dim=16), train, CPU).score(ids, times)


@pytest.mark.parametrize(
    ("dataset", "seconds"),
    [("ml-1m", lambda t: t), ("steam", lambda t: t * 86_400), ("video-games", lambda t: t // 1000)],
    ids=["ml-1m", "steam", "video-games"],
)
def test_hstu_reads_every_dataset_in_seconds(dataset, seconds, train):
    """D088: training times and scoring times are converted from the unit of the source, so
    one gap falls in one bucket on every dataset."""
    model = ARMS["hstu"](cfg("hstu", dataset, dim=16), train, CPU)
    assert model.data.times.tolist() == seconds(train.seqs.ts).tolist()
    ids, times = inputs_and_times(train)
    times = times * 1000  # far enough apart for every unit to change a bucket
    torch.testing.assert_close(model.score(ids, times), model.scores(ids, seconds(times)))
    assert to_seconds(times, dataset).tolist() == seconds(times).tolist()
    if dataset != "ml-1m":
        assert not torch.allclose(model.score(ids, times), model.scores(ids, times))


def test_hstu_scores_with_the_times_of_the_inputs(train):
    """Other times give other scores, and a constant shift of every time gives the same:
    only gaps are read."""
    model = ARMS["hstu"](cfg("hstu", dim=16), train, CPU)
    ids, times = inputs_and_times(train)
    base = model.score(ids, times)
    assert not torch.allclose(base, model.score(ids, torch.zeros_like(times)))
    torch.testing.assert_close(base, model.score(ids, times + 86_400))


def test_hstu_scores_and_trains_on_cosines_at_temperature_0_05(train):
    """The registration, section 2: unit vectors on both sides and the published temperature,
    in the scores and in the loss."""
    model = ARMS["hstu"](cfg("hstu", dim=16, dropout=0.0), train, CPU)
    model.net.eval()
    ids, times = inputs_and_times(train)
    items = F.normalize(model.net.item.weight[1:], dim=-1)
    with torch.no_grad():
        user = model.net(ids, times)[:, -1]
        torch.testing.assert_close(user.norm(dim=-1), torch.ones(len(ids)))
        torch.testing.assert_close(model.score(ids, times)[:, 1:], user @ items.T / 0.05)
        batch = model.make_batch(model.data.rows[:4], model.gen)
        labelled = batch.labels > 0
        logits = model.net(batch.inputs, batch.times)[labelled] @ items.T / 0.05
        expected = F.cross_entropy(logits, batch.labels[labelled] - 1)
        torch.testing.assert_close(model.loss(batch), expected)


def test_hstu_computes_its_logits_in_fp32_outside_autocast(train, monkeypatch):
    """D088: under bf16 autocast the cosines over 0.05 are still computed in fp32."""
    model = ARMS["hstu"](cfg("hstu", dim=16), train, CPU)
    batch = model.make_batch(model.data.rows[:4], model.gen)
    seen = []
    full_ce = hstu.losses.full_ce

    def spy(h, w, y, **kw):
        seen.append((h.dtype, w.dtype, torch.is_autocast_enabled("cpu")))
        return full_ce(h, w, y, **kw)

    monkeypatch.setattr(hstu.losses, "full_ce", spy)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.loss(batch)
    assert seen == [(torch.float32, torch.float32, False)]


# Dropout modules called in one block: HSTU's on the gated output; eSASRec's on the SwiGLU
# product and on each of the two residual branches (its attention weights are dropped by
# the attention's own rate).
DROPOUT_CALLS_IN_A_BLOCK = {"hstu": 1, "esasrec": 3}


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_every_dropout_acts_in_training_and_none_in_evaluation(arm, train):
    """Dropout is tuned (registration, section 4.3), so each place it is applied has to act."""
    model = ARMS[arm](cfg(arm, dim=16, dropout=0.5), train, CPU)
    net = model.net
    ids, times = inputs_and_times(train)
    args = (ids, times) if model.timed else (ids,)
    drops = [m for m in net.modules() if isinstance(m, torch.nn.Dropout)]
    rates = [(m, "p") for m in drops]
    rates += [
        (m, "dropout") for m in net.modules() if isinstance(getattr(m, "dropout", None), float)
    ]
    assert {getattr(m, name) for m, name in rates} == {0.5}
    assert len(rates) - len(drops) == (len(net.blocks) if arm == "esasrec" else 0)
    calls = []
    for d in drops:
        d.register_forward_hook(lambda module, *_: calls.append(module))
    with torch.no_grad():
        still = net.eval()(*args)
        assert torch.equal(net(*args), still)
        net.train()
        calls.clear()
        net(*args)
        assert len(calls) == 1 + DROPOUT_CALLS_IN_A_BLOCK[arm] * len(net.blocks)
        assert set(calls) == set(drops)
        for one in [*rates, None]:
            for rate in rates:
                setattr(*rate, 0.5 if rate is one else 0.0)
            # each rate alone changes the outputs; with all of them off nothing is left
            assert torch.allclose(net(*args), still) == (one is None)


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_a_separate_output_table_is_the_one_trained_and_scored(arm, train):
    """Output sharing is tuned (registration, section 4.3). With a separate table the loss
    and the scores read that table and never the input table."""
    model = ARMS[arm](cfg(arm, dim=16, dropout=0.0, shared_output=False), train, CPU)
    net = model.net.eval()
    ids, times = inputs_and_times(train)
    args = (ids, times) if model.timed else (ids,)

    def table():
        w = net.output.weight
        return F.normalize(w, dim=-1) / 0.05 if arm == "hstu" else w

    with torch.no_grad():
        assert not torch.equal(net.output.weight, net.item.weight)
        torch.testing.assert_close(score(model, ids, times), net(*args)[:, -1] @ table().T)
        batch = model.make_batch(model.data.rows[:4], model.gen)
        labelled = batch.labels > 0
        inputs = (batch.inputs, batch.times) if model.timed else (batch.inputs,)
        logits = net(*inputs)[labelled] @ table()[1:].T
        expected = F.cross_entropy(logits, batch.labels[labelled] - 1)
        torch.testing.assert_close(model.loss(batch), expected)
        before = score(model, ids, times)
        net.output.weight[1:] += 1.0
        assert not torch.allclose(score(model, ids, times), before)


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_each_arm_starts_from_its_references_initialisation(arm, train, monkeypatch):
    """D088: `reset_parameters` (tested against each reference in test_hstu.py and
    test_esasrec.py) is the only initialisation an arm runs; the one A1 to A5 share is not."""
    calls = []
    original = NETS[arm].reset_parameters
    monkeypatch.setattr(NETS[arm], "reset_parameters", lambda net: calls.append(net))
    monkeypatch.setattr(trainer, "init_weights", lambda net: pytest.fail("shared init ran"))
    model = ARMS[arm](cfg(arm, dim=16), train, CPU)
    assert calls == [model.net]
    monkeypatch.setattr(NETS[arm], "reset_parameters", original)
    torch.manual_seed(0)
    a = ARMS[arm](cfg(arm, dim=16), train, CPU).net.state_dict()
    torch.manual_seed(0)
    fresh = NETS[arm](train.n_items, 8, 16, 2, 1, 0.1, *((4,) if arm == "esasrec" else ()), True)
    fresh.reset_parameters()
    assert all(torch.equal(a[k], v) for k, v in fresh.state_dict().items())


def test_the_shared_initialisation_still_serves_a1_to_a5(train, monkeypatch):
    calls = []
    monkeypatch.setattr(trainer, "init_weights", calls.append)
    params = {"sasrec-ss": {"negatives": 4}, "gsasrec": {"negatives": 4}}
    models = [ARMS[arm](cfg(arm, dim=16, **params.get(arm, {})), train, CPU)
              for arm in power.NEURAL_ARMS]  # fmt: skip
    assert calls == [m.net for m in models]


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_training_under_autocast_runs_the_encoder_in_bf16(arm, train):
    """METHODS 5.1, as for A1 to A5. A6's unit vectors and cosine logits stay fp32 (D088)."""
    model = ARMS[arm](cfg(arm, dim=16), train, CPU)
    assert model.amp is False
    seen = []
    inner = next(m for m in model.net.modules() if isinstance(m, torch.nn.Linear))
    inner.register_forward_hook(lambda module, args, out: seen.append(out.dtype))
    model.train_epoch(train, 0)
    assert set(seen) == {torch.float32}
    seen.clear()
    model.amp = True
    assert np.isfinite(model.train_epoch(train, 1)["loss"])
    assert set(seen) == {torch.bfloat16}
    if arm == "hstu":
        batch = model.make_batch(model.data.rows[:4], model.gen)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert model.net(batch.inputs, batch.times).dtype == torch.float32
            assert model.loss(batch).dtype == torch.float32


def step_with_chunk(arm, train, chunk):
    torch.manual_seed(0)
    model = ARMS[arm](cfg(arm, dim=16, dropout=0.0, ce_chunk=chunk), train, CPU)
    return one_step(model, train)


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_chunked_ce_trains_like_plain_ce(arm, train, rounding_error):
    """The last comparison is with a chunked step whose loss reads hidden states off by four
    float32 epsilons, which stands for a build that rounds the chunked products its own
    way."""
    plain = step_with_chunk(arm, train, 0)
    assert_same_step(plain, step_with_chunk(arm, train, 7))
    rounding_error()
    assert_same_step(plain, step_with_chunk(arm, train, 7))


@pytest.mark.parametrize("arm", RQ5_ARMS)
def test_state_dict_is_a_snapshot_and_resumes_the_same_stream(arm, train):
    model = ARMS[arm](cfg(arm, dim=16), train, CPU)
    model.train_epoch(train, 0)
    saved, rng = model.state_dict(), torch.get_rng_state()
    frozen = {k: v.clone() for k, v in saved["net"].items()}
    model.train_epoch(train, 1)
    assert all(torch.equal(frozen[k], saved["net"][k]) for k in frozen)
    resumed = ARMS[arm](cfg(arm, dim=16), train, CPU)
    resumed.load_state_dict(saved)
    torch.set_rng_state(rng)
    resumed.train_epoch(train, 1)
    for k, v in model.net.state_dict().items():
        assert torch.equal(v, resumed.net.state_dict()[k]), k


def test_hyperparameters_are_those_of_the_registration(train):
    """docs/RQ5-NEW-ARMS.md: A6 tunes the shared space and output sharing and nothing else;
    A7 adds the width of its feed-forward layer."""
    assert SPACES["hstu"] == SHARED_SPACE | OUTPUT == SPACES["sasrec-ce"]
    assert set(SPACES["esasrec"]) == set(SPACES["hstu"]) | {"ffn_mult"}
    assert SPACES["esasrec"]["ffn_mult"].choices == (1, 2, 4)
    for arm in RQ5_ARMS:  # every corner of a space builds a model
        space = {k: v.choices for k, v in SPACES[arm].items() if hasattr(v, "choices")}
        for values in itertools.product(*([c[0], c[-1]] for c in space.values())):
            ARMS[arm](cfg(arm, **dict(zip(space, values, strict=True))), train, CPU)
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        ARMS["hstu"](cfg("hstu", ffn_mult=2), train, CPU)
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        ARMS["esasrec"](cfg("esasrec", negatives=5), train, CPU)
    for arm in RQ5_ARMS:
        with pytest.raises(ValueError, match="divisible"):
            ARMS[arm](cfg(arm, dim=10, heads=3), train, CPU)
    wide = ARMS["esasrec"](cfg("esasrec", dim=16, ffn_mult=2), train, CPU).net
    assert wide.blocks[0].ffn.gate.out_features == 32
    own = ARMS["hstu"](cfg("hstu", dim=16, shared_output=False), train, CPU).net
    assert own.output is not None and own.output.weight.shape == own.item.weight.shape


def test_the_earlier_registrations_do_not_name_the_new_arms():
    """D087: RQ4's large catalogue keeps A1 to A4, and the neural arms of RQ1 and RQ2, whose
    seed counts and final plans the runner checks, stay A1 to A5."""
    assert EXTENSION_ARMS == ("sasrec-bce", "sasrec-ce", "sasrec-ss", "gsasrec")
    assert power.NEURAL_ARMS == (*EXTENSION_ARMS, "bert4rec")
    for arm, dataset, phase in itertools.product(RQ5_ARMS, EXTENSION, ("tune", "final")):
        with pytest.raises(ValueError, match="RQ4's large catalogue"):
            RunConfig("rq5-b", dataset, "loo", arm, 1, phase)


def _finals(dataset, seeds, more=()):
    runs = [RunConfig("rq5-b", dataset, "loo", arm, s, "final") for arm, s in seeds]
    return Plan("rq5-b", 0.0, runs + list(more))


def test_a_final_plan_of_the_new_arms_needs_the_comparators_seeds(tmp_path):
    """Registration, section 4.4: the test reads are refused unless the plan holds seeds 1 to
    n of each of the two arms, with n the number of A2's final seeds on that dataset."""
    assert RQ5_SEEDS == {"ml-1m": 10, "video-games": 6, "steam": 5}
    for dataset, n in RQ5_SEEDS.items():
        full = [(arm, s) for arm in RQ5_ARMS for s in range(1, n + 1)]
        require_seed_record(_finals(dataset, full), tmp_path, None)  # no record is needed
        for wrong in (full[:-1], [*full, ("hstu", n + 1)], full[: len(full) // 2], [full[0]]):
            with pytest.raises(SeedCountRefused, match=f"seeds 1 to {n}"):
                require_seed_record(_finals(dataset, wrong), tmp_path, None)
    full = [(arm, s) for arm in RQ5_ARMS for s in range(1, 11)]
    with pytest.raises(SeedCountRefused, match="seeds 1 to 10"):
        require_seed_record(
            _finals("ml-1m", [(a, s) for a, s in full if s in (3, 7)]), tmp_path, None
        )
    for more in (
        RunConfig("rq5-b", "ml-1m", "loo", "sasrec-ce", 1, "final"),  # A2 is not trained again
        RunConfig("rq5-b", "ml-1m", "gts", "hstu", 1, "final"),
        RunConfig("rq5-b", "ml-1m", "loo", "hstu", 1, "final", shuffle="train_eval"),
        RunConfig("rq5-b", "ml-20m", "loo", "hstu", 1, "final"),
    ):
        with pytest.raises(SeedCountRefused, match="RQ5"):
            require_seed_record(_finals("ml-1m", full, more=[more]), tmp_path, None)


def test_a_final_plan_of_the_new_arms_holds_each_seed_once(tmp_path):
    """Registration, section 4.4: one final run for each arm and seed. A tag gives a second
    run of a seed another run id, and with other parameters a second read of the test split."""
    full = [(arm, s) for arm in RQ5_ARMS for s in range(1, 11)]
    for more in (
        [RunConfig("rq5-b", "ml-1m", "loo", "hstu", 1, "final", tag="b")],
        [RunConfig("rq5-b", "ml-1m", "loo", "esasrec", 10, "final", tag="x", params={"dim": 256})],
        [RunConfig("rq5-b", "ml-1m", "loo", a, s, "final", tag="b") for a, s in full],
    ):
        with pytest.raises(SeedCountRefused, match="one final run"):
            require_seed_record(_finals("ml-1m", full, more=more), tmp_path, None)
    tagged = [
        RunConfig("rq5-b", "steam", "loo", a, s, "final", tag="a")
        for a in RQ5_ARMS
        for s in range(1, 6)
    ]
    require_seed_record(Plan("rq5-b", 0.0, tagged), tmp_path, None)  # a tag alone is allowed


# --- through the runner, and the analysis -----------------------------------------------------


@pytest.fixture(scope="module")
def tested(tmp_path_factory):
    """One final run of each arm on a small log saved as MovieLens-1M: trained for two
    epochs, read once and exported."""
    root = tmp_path_factory.mktemp("rq5")
    runs, data, out = root / "runs", root / "data", root / "out"
    build_log(random_frame()).save(log_path(data, "ml-1m"))
    load_splits.cache_clear()
    results = {}
    for arm in RQ5_ARMS:
        run = RunConfig("rq5-b", "ml-1m", "loo", arm, 1, "final", params={"dim": 16},
                        max_epochs=2, max_len=8)  # fmt: skip
        run_mod.execute(run, runs, data, CPU, **QUIET)
        results[arm] = run_mod.test_run(run, runs, data, CPU, **QUIET)
    assert cli_main(["export", "--runs-dir", str(runs), "--out-dir", str(out)]) == 0
    load_splits.cache_clear()
    return runs, out, results


def test_both_arms_pass_training_one_test_read_and_export(tested):
    runs, out, results = tested
    with (out / "rq5-b.csv").open(encoding="utf-8", newline="") as f:
        exported = list(csv.DictReader(f))
    assert [(r["arm"], r["status"]) for r in exported] == [(a, "tested") for a in sorted(RQ5_ARMS)]
    for arm in RQ5_ARMS:
        assert 0 <= results[arm]["test"]["ndcg@10"] <= 1
        assert 0 <= results[arm]["test_inputs_shuffled"]["ndcg@10"] <= 1


def test_the_analysis_and_the_bootstrap_refuse_their_runs(tested, tmp_path):
    """D087: the arms of RQ5 enter no RQ1 or RQ2 family, nor the clock median that flags a
    run (METHODS 8), so a batch file with them stops `seqrec analyze` even beside the M3
    files, and the M3 tables keep recomputing byte for byte (test_confirm.py)."""
    runs, out, _ = tested
    m3 = [REPO / "results" / "volume-g2f1edjgjj" / f"m3-{p}-{d}.csv"
          for d in ("ml-1m", "video-games", "steam") for p in ("tune", "final")]  # fmt: skip
    with pytest.raises(ValueError, match="esasrec, hstu, RQ5's arms"):
        confirm.report([*m3, out / "rq5-b.csv"], tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="RQ5's arms have no F1 or F2"):
        bootstrap.read_runs(runs / "rq5-b")
