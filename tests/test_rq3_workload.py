"""RQ3 workloads (METHODS 9.1) on a CPU: the networks, mask forms, losses, precision and the
paths that only a GPU takes for real (unsupported backends, memory, compilation)."""

import dataclasses

import pytest
import torch

from seqrec.models import losses
from seqrec.models.bert4rec import BERT4Rec
from seqrec.models.sasrec import SASRec
from seqrec.models.trainer import init_weights
from seqrec.rq3 import repeat, workload
from seqrec.rq3.workload import Cell, Workload

CPU = torch.device("cpu")
SMALL = {"n_items": 40, "length": 10, "dim": 16, "precision": "fp32"}


@pytest.mark.parametrize("model", ["sasrec", "bert4rec"])
def test_both_mask_forms_give_the_arms_own_output_on_full_rows(model):
    """Full rows have no padding, so the padding mask, no mask (SASRec: SDPA's causal mask)
    and the arm's own attention module agree; the harness differs only in the kernel path."""
    torch.manual_seed(0)
    if model == "sasrec":
        own = SASRec(40, 10, 16, 2, 1, 0.1, True)
    else:
        own = BERT4Rec(40, 10, 16, 2, 1, 0.1)
    init_weights(own)
    own.eval()
    ids = workload.synthetic_batch(Cell(model=model, **SMALL), CPU)[0]
    expected = own(ids)
    for mask in ("none", "padding"):
        net = workload.build_net(Cell(model=model, mask=mask, **SMALL))
        net.load_state_dict(own.state_dict())
        net.eval()
        torch.testing.assert_close(net(ids), expected)


def test_sasrec_without_a_padding_mask_is_still_causal():
    net = workload.build_net(Cell(mask="none", **SMALL)).eval()
    ids = workload.synthetic_batch(Cell(**SMALL), CPU)[0]
    changed = ids.clone()
    changed[:, 6:] = 1
    torch.testing.assert_close(net(ids)[:, :6], net(changed)[:, :6])


@pytest.mark.parametrize("model", ["sasrec", "bert4rec"])
@pytest.mark.parametrize("loss", ["plain", "chunked", "proxy"])
def test_the_phased_step_computes_the_same_loss_as_the_step(model, loss):
    cell = Cell(model=model, loss=loss, **SMALL)
    a, b = Workload(cell, CPU), Workload(cell, CPU)
    a.net.eval(), b.net.eval()
    ticks = []
    torch.testing.assert_close(a.step(), b.phased_step(ticks.append))
    expected = {"plain": ["scoring", "loss"], "chunked": ["scoring+loss"], "proxy": ["proxy"]}
    assert ticks == ["encoder", *expected[loss], "backward", "optimizer"]


def test_the_proxy_replaces_scoring_and_loss_and_chunked_slices_the_logits(monkeypatch):
    calls = []
    real = losses.full_ce
    monkeypatch.setattr(
        losses, "full_ce", lambda *a, **k: calls.append(k["chunk"]) or real(*a, **k)
    )
    for loss in ("plain", "chunked", "proxy"):
        Workload(Cell(loss=loss, **SMALL), CPU).step()
    assert calls == [0, workload.CE_CHUNK]


def test_bert4rec_batches_mask_a_fixed_share_of_positions():
    cell = Cell(model="bert4rec", **SMALL)
    inputs, labels = workload.synthetic_batch(cell, CPU)
    masked = labels > 0
    assert int(masked.sum()) == round(0.2 * 128 * 10) == cell.labelled_positions
    assert (inputs[masked] == 41).all() and (inputs[~masked] <= 40).all()


def test_precision_sets_tf32_and_restores_it():
    before = torch.get_float32_matmul_precision()
    for name, inside in (("fp32", "highest"), ("tf32", "high"), ("bf16", "high")):
        with workload.precision(name):
            assert torch.get_float32_matmul_precision() == inside
        assert torch.get_float32_matmul_precision() == before
    assert Workload(Cell(**SMALL | {"precision": "bf16"}), CPU).amp


def test_plain_cross_entropy_where_it_fits_the_card():
    """D047: plain up to N = 18,345 at L = 800 (21.0 GiB); chunked at N = 25,600 and L = 800
    and at N = 100,000 from L = 200; H3b's plain cell holds 7.3 GiB of logits."""
    gib = 2**30
    assert workload.logits_bytes("sasrec", 18_345, 800) / gib == pytest.approx(21.0, abs=0.05)
    assert workload.logits_bytes("sasrec", 25_600, 200) / gib == pytest.approx(7.3, abs=0.05)
    forms = {
        (n, length): workload.ce_form("sasrec", n, length)
        for n in (18_345, 25_600, 100_000)
        for length in (100, 200, 400, 800)
    }
    chunked = {k for k, v in forms.items() if v == "chunked"}
    assert chunked == {(25_600, 800), (100_000, 200), (100_000, 400), (100_000, 800)}
    assert workload.ce_form("bert4rec", 100_000, 400) == "plain"  # a fifth of the positions


def test_cells_refuse_flash_with_a_mask_and_unknown_fields():
    with pytest.raises(ValueError, match="flash"):
        Cell(backend="flash", mask="padding")
    with pytest.raises(ValueError, match="unknown"):
        Cell.from_dict({"n_items": 10, "heads": 2})
    with pytest.raises(ValueError, match="precision"):
        Cell(precision="fp16")


def test_a_backend_that_does_not_run_is_recorded_as_unsupported():
    spec = {"cell": SMALL | {"backend": "efficient", "mask": "none"}, "measure": "short"}
    result = repeat.measure(spec, CPU)
    assert result["status"] == "unsupported" and "No" in result["error"]


def test_plain_cross_entropy_that_does_not_fit_falls_back_to_chunked(monkeypatch):
    real = Workload.step

    def step(self):
        if self.cell.loss == "plain":
            raise torch.OutOfMemoryError("planted")
        return real(self)

    monkeypatch.setattr(Workload, "step", step)
    work, ran = repeat.first_step(Cell(**SMALL), CPU, torch.compile, fallback=True)
    assert ran == dataclasses.replace(Cell(**SMALL), loss="chunked") and work.cell == ran
    with pytest.raises(torch.OutOfMemoryError):
        repeat.first_step(Cell(**SMALL), CPU, torch.compile, fallback=False)


def test_a_compiled_cell_that_fails_is_unsupported_and_an_eager_failure_raises(monkeypatch):
    def broken(net):
        def call(*args):
            raise RuntimeError("planted compiler failure")

        return call

    with pytest.raises(workload.UnsupportedError, match="compile"):
        repeat.first_step(Cell(compile=True, **SMALL), CPU, broken, fallback=True)
    monkeypatch.setattr(Workload, "step", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        repeat.first_step(Cell(**SMALL), CPU, torch.compile, fallback=True)


def test_inference_returns_the_top_ten_items_of_the_full_catalogue():
    for model in ("sasrec", "bert4rec"):
        work = Workload(Cell(model=model, **SMALL), CPU)
        work.net.eval()
        top = work.infer(workload.inference_batch(work.cell, 3, CPU))
        assert top.shape == (3, 10) and int(top.max()) < 40  # columns 0..39 are items 1..40


@pytest.mark.slow
def test_an_extra_measurement_that_runs_out_of_memory_is_recorded_and_skipped(monkeypatch):
    def full(self, tick):
        raise torch.OutOfMemoryError("planted")

    monkeypatch.setattr(Workload, "phased_step", full)
    monkeypatch.setattr(repeat, "WARMUP_S", 0.0)
    spec = {"cell": SMALL, "measure": "short", "extras": ["phases", "inference"]}
    result = repeat.measure(spec, CPU)
    assert result["status"] == "ok" and "planted" in result["extras_failed"]["phases"]
    assert set(result["inference_s"]) == {"1", "256"} and "phases_s" not in result


def test_a_compiled_cell_whose_chunked_fallback_fails_is_unsupported(monkeypatch):
    def step(self):
        if self.cell.loss == "plain":
            raise torch.OutOfMemoryError("planted")
        raise RuntimeError("planted failure of the chunked step")

    monkeypatch.setattr(Workload, "step", step)
    with pytest.raises(workload.UnsupportedError, match="compile: .*chunked"):
        repeat.first_step(Cell(compile=True, **SMALL), CPU, lambda net: net, fallback=True)
    with pytest.raises(RuntimeError, match="chunked"):
        repeat.first_step(Cell(**SMALL), CPU, lambda net: net, fallback=True)
