import numpy as np
import pandas as pd
import pytest
import torch


def frame(rows):
    """rows: (user, item, ts) tuples in file order."""
    users, items, ts = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "user": [str(u) for u in users],
            "item": [str(i) for i in items],
            "ts": np.asarray(ts, dtype=np.int64),
            "row": np.arange(len(rows), dtype=np.int64),
        }
    )


def random_frame(seed=0, users=60, items=40, per_user=(6, 15), t_max=1000):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        n = rng.integers(*per_user)
        for i, t in zip(
            rng.choice(items, n, replace=False), np.sort(rng.integers(0, t_max, n)), strict=True
        ):
            rows.append((f"u{u:03d}", f"i{i:03d}", int(t)))
    rng.shuffle(rows)
    return frame(rows)


@pytest.fixture
def toy_frame():
    return random_frame()


def one_step(model, train) -> tuple[float, dict]:
    """The loss of an epoch that is one step, and the gradients the step left."""
    from seqrec.models.trainer import BATCH_SIZE

    assert len(model.data.rows) <= BATCH_SIZE
    loss = model.train_epoch(train, 0)["loss"]
    return loss, {name: p.grad for name, p in model.net.named_parameters()}


def assert_same_step(a, b) -> None:
    """`a` and `b` are `one_step` of two models that start alike and compute one loss along
    two paths. Their losses and gradients are compared, and the weights after the step are
    not: Adam's first step is lr g / (|g| + 1e-8), so a gradient that is all rounding error
    still moves its weight, at 1e-9 by a tenth of the learning rate, in the direction that
    path happened to round. The key bias of an attention is such a place on every machine,
    since a constant added to all keys leaves the softmax over them as it was, and any
    gradient near 1e-8 is one. Rounding error enters a gradient in proportion; an entry
    is allowed 1e-5 of the network's largest gradient plus 1e-4 of its own size."""
    (loss_a, grads_a), (loss_b, grads_b) = a, b
    assert loss_a == pytest.approx(loss_b, rel=1e-5)
    assert grads_a.keys() == grads_b.keys()
    largest = max(g.abs().max().item() for g in grads_a.values())
    for name, g in grads_a.items():
        torch.testing.assert_close(
            g, grads_b[name], atol=1e-5 * largest, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}"
        )


@pytest.fixture
def rounding_error(monkeypatch):
    """Call it, and from then on the full cross-entropy reads hidden states that are off by
    a few units in the last place: what one computation gives on two builds of PyTorch, or
    along two paths of one build."""

    def start(units: int = 4) -> None:
        from seqrec.models import losses

        exact = losses._ce_sum

        def rounded(h, *rest):
            noise = torch.randn(h.shape, generator=torch.Generator().manual_seed(0))
            return exact(h * (1 + units * torch.finfo(h.dtype).eps * noise), *rest)

        monkeypatch.setattr(losses, "_ce_sum", rounded)

    return start
