"""Synthetic RQ3 workloads (METHODS 9.1): SASRec and BERT4Rec train steps and inference on
batches with real shapes.

The networks are the arms' own (`models.sasrec`, `models.bert4rec`) with their default
hyperparameters, 2 blocks and 1 head; only the attention module is swapped for one that can
leave out the padding mask and label its kernels for the profiler. The step follows the
trainer: bf16 autocast around the forward pass and loss, then backward, gradient clipping and
Adam. One batch is drawn before timing and reused, so building batches is not timed.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import record_function

from seqrec.models import losses
from seqrec.models.bert4rec import BERT4Rec
from seqrec.models.sasrec import Attention, SASRec
from seqrec.models.trainer import CLIP_NORM, SHARED_DEFAULTS, init_weights
from seqrec.rq3.timing import ATTENTION_LABEL

MODELS = ("sasrec", "bert4rec")
BACKENDS = {
    "math": SDPBackend.MATH,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "flash": SDPBackend.FLASH_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}
FUSED = ("efficient", "flash", "cudnn")  # METHODS 9.3, H3a
MASKS = ("none", "padding")  # whether the padding mask is passed; SASRec is causal either way
PRECISIONS = ("fp32", "tf32", "bf16")
LOSSES = ("plain", "chunked", "proxy")
BATCH = 128
INFERENCE_BATCHES = (1, 256)
TOP_K = 10
BLOCKS, HEADS = 2, 1
MASK_PROB = 0.2  # BERT4Rec's default (models.bert4rec)
BYTES_PER_LOGIT = 12  # full cross-entropy, measured by scripts/check_env.py (D047)
PLAIN_LIMIT_BYTES = 24 * 2**30  # D047: logits beyond the card's 24 GiB are chunked
CE_CHUNK = 2_048  # positions per slice of chunked cross-entropy
SEED = 0


class UnsupportedError(RuntimeError):
    """The cell's backend, mask form or compilation does not run here (METHODS 9.1)."""


@dataclass(frozen=True)
class Cell:
    model: str = "sasrec"
    n_items: int = 25_600
    length: int = 200
    dim: int = 64
    backend: str = "default"
    mask: str = "padding"
    precision: str = "bf16"
    compile: bool = False
    loss: str = "plain"

    def __post_init__(self):
        checks = {
            "model": self.model in MODELS,
            "backend": self.backend == "default" or self.backend in BACKENDS,
            "mask": self.mask in MASKS,
            "precision": self.precision in PRECISIONS,
            "loss": self.loss in LOSSES,
            "shape": min(self.n_items, self.length, self.dim) > 0,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"cell {asdict(self)}: invalid {bad}")
        if self.backend == "flash" and self.mask == "padding":
            raise ValueError("flash accepts no explicit mask (METHODS 9.1)")

    @classmethod
    def from_dict(cls, d: dict) -> Cell:
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"unknown cell fields {unknown}")
        return cls(**d)

    @property
    def key(self) -> str:
        c = "compiled" if self.compile else "eager"
        return (
            f"{self.model}-N{self.n_items}-L{self.length}-d{self.dim}-{self.backend}-"
            f"{self.mask}-{self.precision}-{c}-{self.loss}"
        )

    @property
    def labelled_positions(self) -> int:
        """Rows of the logits: every position for SASRec, the masked ones for BERT4Rec."""
        positions = BATCH * self.length
        return positions if self.model == "sasrec" else round(MASK_PROB * positions)


def logits_bytes(model: str, n_items: int, length: int) -> int:
    return (
        Cell(model=model, n_items=n_items, length=length).labelled_positions
        * n_items
        * (BYTES_PER_LOGIT)
    )


def ce_form(model: str, n_items: int, length: int) -> str:
    """Plain cross-entropy where its logits fit the card, chunked elsewhere (METHODS 9.1)."""
    return "plain" if logits_bytes(model, n_items, length) <= PLAIN_LIMIT_BYTES else "chunked"


class CellAttention(Attention):
    """The arms' attention with the mask form of the cell: `padding` passes the model's own
    boolean mask, `none` passes none (SASRec then asks SDPA for its causal mask)."""

    def __init__(self, dim: int, heads: int, dropout: float, mask: str, causal: bool):
        super().__init__(dim, heads, dropout)
        self.mask, self.causal = mask, causal
        self.label = False  # set while profiling

    def forward(self, query: torch.Tensor, context: torch.Tensor, allowed: torch.Tensor):
        b, n, d = query.shape
        h = self.heads
        q = self.query(query).view(b, n, h, d // h).transpose(1, 2)
        k, v = self.key_value(context).view(b, n, 2, h, d // h).permute(2, 0, 3, 1, 4)
        p = self.dropout if self.training else 0.0
        mask = allowed if self.mask == "padding" else None
        causal = self.causal and mask is None
        with record_function(ATTENTION_LABEL) if self.label else contextlib.nullcontext():
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=p, is_causal=causal
            )
        return self.out(o.transpose(1, 2).reshape(b, n, d))


def build_net(cell: Cell) -> torch.nn.Module:
    torch.manual_seed(SEED)
    dropout = SHARED_DEFAULTS["dropout"]
    if cell.model == "sasrec":
        net = SASRec(cell.n_items, cell.length, cell.dim, BLOCKS, HEADS, dropout, True)
    else:
        net = BERT4Rec(cell.n_items, cell.length, cell.dim, BLOCKS, HEADS, dropout)
    for block in net.blocks:
        block.attn = CellAttention(cell.dim, HEADS, dropout, cell.mask, cell.model == "sasrec")
    init_weights(net)
    return net


def synthetic_batch(cell: Cell, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Full rows of random items (no padding). SASRec labels every position; BERT4Rec masks
    a fixed share of positions, which show the mask token and carry the item as label."""
    gen = torch.Generator().manual_seed(SEED)
    n, shape = cell.n_items, (BATCH, cell.length)
    items = torch.randint(1, n + 1, shape, generator=gen)
    if cell.model == "sasrec":
        labels = torch.randint(1, n + 1, shape, generator=gen)
        return items.to(device), labels.to(device)
    masked = torch.zeros(items.numel(), dtype=torch.bool)
    masked[torch.randperm(items.numel(), generator=gen)[: cell.labelled_positions]] = True
    masked = masked.view(shape)
    inputs = torch.where(masked, n + 1, items)
    return inputs.to(device), torch.where(masked, items, 0).to(device)


def inference_batch(cell: Cell, batch: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(SEED + batch)
    return torch.randint(1, cell.n_items + 1, (batch, cell.length), generator=gen).to(device)


@contextlib.contextmanager
def precision(name: str):
    """strict fp32 (TF32 off), TF32, or bf16 autocast with TF32 allowed as in training."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest" if name == "fp32" else "high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)


def backend(name: str):
    return contextlib.nullcontext() if name == "default" else sdpa_kernel([BACKENDS[name]])


class Workload:
    """One cell on one device: the train step, the same step cut into phases, the proxy step
    of H3b and inference with full scoring plus top-10."""

    def __init__(self, cell: Cell, device: torch.device, compile_fn=torch.compile):
        self.cell, self.device = cell, device
        self.net = build_net(cell).to(device)
        self.params = list(self.net.parameters())
        self.opt = torch.optim.Adam(
            self.params,
            lr=SHARED_DEFAULTS["lr"],
            betas=(0.9, 0.999),
            weight_decay=SHARED_DEFAULTS["weight_decay"],
        )
        self.forward = compile_fn(self.net) if cell.compile else self.net
        self.inputs, self.labels = synthetic_batch(cell, device)
        self.vector = torch.randn(cell.dim, generator=torch.Generator().manual_seed(SEED + 1)).to(
            device
        )
        self.amp = cell.precision == "bf16"

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def _table(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.cell.model == "sasrec":
            return self.net.output_table(), None
        return self.net.item.weight, self.net.bias

    def _hidden(self) -> tuple[torch.Tensor, torch.Tensor]:
        labelled = self.labels > 0
        return self.forward(self.inputs)[labelled], self.labels[labelled]

    def loss(self) -> torch.Tensor:
        h, y = self._hidden()
        if self.cell.loss == "proxy":
            return (h @ self.vector).sum()
        w, bias = self._table()
        chunk = CE_CHUNK if self.cell.loss == "chunked" else 0
        return losses.full_ce(h, w, y, bias=bias, n_items=self.cell.n_items, chunk=chunk)

    def _update(self, loss: torch.Tensor, tick=None) -> None:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if tick:
            tick("backward")
        torch.nn.utils.clip_grad_norm_(self.params, CLIP_NORM)
        self.opt.step()
        if tick:
            tick("optimizer")

    def step(self) -> torch.Tensor:
        with self._autocast():
            loss = self.loss()
        self._update(loss)
        return loss

    def phased_step(self, tick) -> torch.Tensor:
        """The train step with a tick after each phase (METHODS 9.2): encoder, output scoring,
        loss, backward, optimizer. Chunked cross-entropy computes scores and loss slice by
        slice, so the two are one phase there; the proxy replaces both."""
        with self._autocast():
            h, y = self._hidden()
            tick("encoder")
            if self.cell.loss == "proxy":
                loss = (h @ self.vector).sum()
                tick("proxy")
            elif self.cell.loss == "chunked":
                w, bias = self._table()
                loss = losses.full_ce(h, w, y, bias, n_items=self.cell.n_items, chunk=CE_CHUNK)
                tick("scoring+loss")
            else:
                w, bias = self._table()
                n = self.cell.n_items
                logits = h @ w[1 : n + 1].T
                if bias is not None:
                    logits = logits + bias[1 : n + 1]
                tick("scoring")
                loss = F.cross_entropy(losses._wide(logits), y - 1, reduction="sum") / len(y)
                del logits  # as in `step`, where the logits live only inside the loss call
                tick("loss")
        self._update(loss, tick)
        return loss

    @torch.no_grad()
    def infer(self, inputs: torch.Tensor) -> torch.Tensor:
        """Scores of items 1..N for the next item of every row, and the top 10."""
        n = self.cell.n_items
        with self._autocast():
            if self.cell.model == "sasrec":
                h = self.forward(inputs)[:, -1]
                scores = h @ self.net.output_table()[1 : n + 1].T
            else:
                h = self.forward(self.net.with_mask_token(inputs))[:, -1]
                scores = h @ self.net.item.weight[1 : n + 1].T + self.net.bias[1 : n + 1]
            return scores.topk(TOP_K, dim=1).indices

    def label_attention(self, on: bool) -> None:
        for block in self.net.blocks:
            block.attn.label = on


UNSUPPORTED = ("No available kernel", "No viable backend")  # CUDA, CPU


def is_unsupported(exc: BaseException) -> bool:
    """SDPA's refusal when no kernel of the allowed backends takes the inputs."""
    return isinstance(exc, RuntimeError) and any(text in str(exc) for text in UNSUPPORTED)
