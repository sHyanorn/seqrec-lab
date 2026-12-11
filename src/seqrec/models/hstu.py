"""HSTU backbone, arm A6 (docs/RQ5-NEW-ARMS.md; D088).

The network follows the authors' code (meta-recsys/generative-recommenders,
research/modeling/sequential/hstu.py). One block normalises its input without learned
scale, maps it through one bias-free matrix and SiLU to four parts u, v, q, k, and
computes attention as SiLU(q.k + bias) / L: pointwise, with no softmax, so the weights of
a position need not sum to one. The attended values are normalised, gated by u, projected,
and added to the block's input. The bias adds a learned term for the distance between two
positions and one for the bucketed time between them.

Inputs are left-padded. A padded position holds zeros after every block, so it adds
nothing as a key and its own output is zero. Positions count from the first kept item.
Outputs are L2-normalised.

Each position has two times: the time of its own item, used when the position is a key,
and a query time. The authors' data pipeline sets the query time to the time of the next
item, which is the item being predicted. Here the query time defaults to the position's
own item time, so no time of a predicted item enters the model; `query_times` exists so
the tests can give this network the same numbers as the authors' code.

The arm trains with full softmax cross-entropy on cosine similarity at temperature 0.05.
The encoder runs under the precision rule every arm shares (METHODS 5.1); normalisation
and logits are fp32, as in the authors' trainer, which is fp32 throughout.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from seqrec.data.splits import TrainSplit
from seqrec.models import batches, losses
from seqrec.models.trainer import SHARED_DEFAULTS, NeuralModel, resolve
from seqrec.runner.config import RunConfig
from seqrec.runner.run import max_len_of, register_arm

TEMPERATURE = 0.05
LN_EPS = 1e-6
NORM_EPS = 1e-6
BUCKETS = 128
BUCKET_WIDTH = 0.301
INIT_STD = 0.02


def time_buckets(query_times: torch.Tensor, key_times: torch.Tensor) -> torch.Tensor:
    """(B, L) and (B, L) int64 -> (B, L, L) buckets, entry [b, i, j] for query i and key j.

    A gap of d gives floor(ln(max(|d|, 1)) / 0.301), at most 128: gaps of 0 and 1 share
    bucket 0 and each further bucket spans a factor of about 1.35."""
    gap = query_times[:, :, None] - key_times[:, None, :]
    return (torch.log(gap.abs().clamp(min=1)) / BUCKET_WIDTH).long().clamp(min=0, max=BUCKETS)


def l2_normalise(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=NORM_EPS)


def causal_mask(real: torch.Tensor) -> torch.Tensor:
    """(B, 1, L, L) float mask, 1 where query i may read key j: j <= i and key j is real."""
    length = real.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool, device=real.device).tril()
    return (causal & real[:, None, :])[:, None].float()


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, max_len: int):
        super().__init__()
        self.heads = heads
        self.uvqk = nn.Parameter(torch.empty(dim, 4 * dim))
        self.time_bias = nn.Parameter(torch.empty(BUCKETS + 1))
        self.position_bias = nn.Parameter(torch.empty(max_len))  # indexed by i - j >= 0
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, buckets, distance, allowed):
        b, n, d = x.shape
        parts = F.silu(F.layer_norm(x, [d], eps=LN_EPS) @ self.uvqk)
        u, v, q, k = (p.view(b, n, self.heads, -1) for p in parts.split(d, dim=-1))
        bias = self.time_bias[buckets] + self.position_bias[distance]
        attn = torch.einsum("bnhd,bmhd->bhnm", q, k) + bias[:, None]
        attn = F.silu(attn) / n * allowed
        attended = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, d)
        gated = u.reshape(b, n, d) * F.layer_norm(attended, [d], eps=LN_EPS)
        return self.out(self.drop(gated)) + x


class HSTU(nn.Module):
    def __init__(self, n_items, max_len, dim, blocks, heads, dropout, shared_output):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.position = nn.Embedding(max_len, dim)
        self.output = None if shared_output else nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout, max_len) for _ in range(blocks))

    def reset_parameters(self) -> None:
        """The authors' initialisation: N(0, 0.02) for the block matrix and the bias tables,
        Xavier uniform for the output projection with PyTorch's default bias, a normal
        truncated at two standard deviations for item tables, Xavier normal for positions."""
        tables = [self.item] + ([] if self.output is None else [self.output])
        with torch.no_grad():
            for table in tables:
                nn.init.trunc_normal_(table.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)
                table.weight[0].zero_()
            nn.init.xavier_normal_(self.position.weight)
            for block in self.blocks:
                for p in (block.uvqk, block.time_bias, block.position_bias):
                    nn.init.normal_(p, std=INIT_STD)
                nn.init.xavier_uniform_(block.out.weight)
                bound = 1 / math.sqrt(block.out.in_features)
                nn.init.uniform_(block.out.bias, -bound, bound)

    def output_table(self) -> torch.Tensor:
        """L2-normalised item vectors; the padding row stays zero."""
        return l2_normalise((self.item if self.output is None else self.output).weight)

    def forward(self, ids, times, query_times=None) -> torch.Tensor:
        """(B, L) left-padded ids and their int64 times -> (B, L, d) unit vectors, zero at
        padded positions. Times need one unit across the batch; the buckets assume seconds."""
        real = ids > 0
        length = ids.shape[1]
        slot = (real.cumsum(1) - 1).clamp(min=0)
        x = self.item(ids) * self.item.embedding_dim**0.5 + self.position(slot)
        x = self.drop(x) * real[..., None]
        buckets = time_buckets(times if query_times is None else query_times, times)
        index = torch.arange(length, device=ids.device)
        distance = (index[:, None] - index[None, :]).clamp(min=0)
        allowed = causal_mask(real)
        for block in self.blocks:
            x = block(x, buckets, distance, allowed) * real[..., None]
        return l2_normalise(x.float())


class HSTUModel(NeuralModel):
    timed = True

    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        hp = resolve(cfg.params, SHARED_DEFAULTS | {"shared_output": True, "ce_chunk": 0})
        net = HSTU(
            train.n_items, max_len_of(cfg), hp["dim"], hp["blocks"], hp["heads"],
            hp["dropout"], hp["shared_output"],
        )  # fmt: skip
        super().__init__(cfg, train, device, net, hp)

    def init_net(self, net):
        net.reset_parameters()

    def make_batch(self, rows, generator):
        return batches.timed_batch(self.data, rows, self.max_len)

    def check_batch(self, batch):
        batches.check_timed_batch(batch, self.data)

    def loss(self, batch):
        labelled = batch.labels > 0
        h = self.net(batch.inputs, batch.times)[labelled]
        y = batch.labels[labelled]
        with torch.autocast(self.device.type, enabled=False):
            w = self.net.output_table()
            chunk = self.hparams["ce_chunk"]
            return losses.full_ce(h / TEMPERATURE, w, y, n_items=self.n_items, chunk=chunk)

    def scores(self, inputs, times):
        return self.net(inputs, times)[:, -1] @ self.net.output_table().T / TEMPERATURE


register_arm("hstu")(HSTUModel)
