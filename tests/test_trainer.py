"""Two settings every neural arm trains with that no output on small data shows: gradient
clipping before Adam's step (METHODS 5.1) and the epsilon of each layer normalisation."""

import inspect

import pytest
import torch
import torch.nn.functional as F
from conftest import random_frame

import seqrec.models  # noqa: F401  (registers the arms)
from seqrec.analysis.power import NEURAL_ARMS
from seqrec.data.preprocess import build_log
from seqrec.data.registry import RQ5_ARMS
from seqrec.data.store import build_splits
from seqrec.runner.config import RunConfig
from seqrec.runner.run import ARMS

CPU = torch.device("cpu")
TRAINED = (*NEURAL_ARMS, *RQ5_ARMS)
EPSILON = {
    # D025: LayerNorm epsilon 1e-8 as in the SASRec code [31], 1e-12 as BertLayer [32].
    "sasrec-bce": 1e-8,
    "sasrec-ce": 1e-8,
    "sasrec-ss": 1e-8,
    "gsasrec": 1e-8,
    "bert4rec": 1e-12,
    # D088: HSTU's 1e-6 as in its authors' code; eSASRec keeps PyTorch's 1e-5.
    "hstu": 1e-6,
    "esasrec": 1e-5,
}


@pytest.fixture(scope="module")
def train():
    splits, _ = build_splits(build_log(random_frame()), "loo")
    return splits.train


def model_of(arm, train):
    params = {"negatives": 4} if arm in ("sasrec-ss", "gsasrec") else {}
    cfg = RunConfig("b", "ml-1m", "loo", arm, 1, "tune", params={"dim": 16, **params}, max_len=8)
    torch.manual_seed(0)
    return ARMS[arm](cfg, train, CPU)


@pytest.mark.parametrize("arm", TRAINED)
def test_adam_steps_on_gradients_clipped_to_norm_5(arm, train, monkeypatch):
    """The loss is scaled so that every step's gradient norm is far above 5, and the norm
    is read where Adam takes the gradients. Weights and losses cannot show where clipping
    happens: Adam's update barely changes when a gradient is rescaled."""
    model = model_of(arm, train)
    loss, step = model.loss, model.opt.step
    monkeypatch.setattr(model, "loss", lambda batch: 1000 * loss(batch))
    seen = []

    def recorded_step(*args, **kwargs):
        grads = [p.grad for g in model.opt.param_groups for p in g["params"] if p.grad is not None]
        seen.append(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item())
        return step(*args, **kwargs)

    monkeypatch.setattr(model.opt, "step", recorded_step)
    model.train_epoch(train, 0)
    assert seen
    # at most 5, and not below it: only a gradient above 5 is rescaled to norm 5
    assert all(5.0 * (1 - 1e-4) <= norm <= 5.0 * (1 + 1e-5) for norm in seen), seen


@pytest.mark.parametrize("arm", EPSILON)
def test_each_layer_norm_takes_the_epsilon_of_the_arms_source(arm, train, monkeypatch):
    """Records the epsilon of every layer normalisation the network runs in a training
    epoch and in scoring, through modules and through the functional form alike."""
    assert set(EPSILON) == set(TRAINED)
    layer_norm = F.layer_norm
    signature = inspect.signature(layer_norm)
    used = []

    def recorded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        used.append(bound.arguments["eps"])
        return layer_norm(*args, **kwargs)

    monkeypatch.setattr(F, "layer_norm", recorded)
    model = model_of(arm, train)
    model.train_epoch(train, 0)
    ids = torch.randint(1, train.n_items + 1, (3, 8), generator=torch.Generator().manual_seed(0))
    if model.timed:
        model.score(ids, torch.arange(24).view(3, 8))
    else:
        model.score(ids)
    assert used and set(used) == {EPSILON[arm]}, sorted(set(used))
