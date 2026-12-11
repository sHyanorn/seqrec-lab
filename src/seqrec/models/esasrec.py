"""eSASRec backbone, arm A7 (docs/RQ5-NEW-ARMS.md; D088).

The network is the one its authors train: the SASRec backbone of RecTools 0.13.0
(rectools/models/nn/transformers/torch_backbone.py, `encode_sessions`) with the LiGR
layers of blondered/transformer_benchmark (transformer_layers/ligr.py, swiglu.py). A
block normalises before attention and before the feed-forward network, and adds each
result through a learned gate, a sigmoid of a linear map of the un-normalised stream.
The feed-forward network is SwiGLU without biases.

As in RecTools, item vectors enter without scaling, positions are counted back from the
most recent item, no normalisation follows the last block, and the attention mask is
causal and blocks padded keys while a padded query attends to itself. Inputs are
left-padded; padded positions are not zeroed, and no real position reads them.

The arm trains with full softmax cross-entropy on dot products. As in RecTools, dropout
applies to the item table itself, once per step, before the table is read for the inputs
and for the logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from seqrec.data.splits import TrainSplit
from seqrec.models import batches, losses
from seqrec.models.sasrec import Attention, attention_mask
from seqrec.models.trainer import SHARED_DEFAULTS, NeuralModel, resolve
from seqrec.runner.config import RunConfig
from seqrec.runner.run import max_len_of, register_arm


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.drop(F.silu(self.gate(x)) * self.value(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, ffn_mult: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.attn_gate = nn.Linear(dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn_mult * dim, dropout)
        self.ffn_gate = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        q = self.attn_norm(x)
        x = x + torch.sigmoid(self.attn_gate(x)) * self.drop(self.attn(q, q, allowed))
        return x + torch.sigmoid(self.ffn_gate(x)) * self.drop(self.ffn(self.ffn_norm(x)))


class ESASRec(nn.Module):
    def __init__(self, n_items, max_len, dim, blocks, heads, dropout, ffn_mult, shared_output):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.position = nn.Embedding(max_len, dim)
        self.output = None if shared_output else nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout, ffn_mult) for _ in range(blocks))

    def reset_parameters(self) -> None:
        """RecTools' initialisation: Xavier normal for every matrix, the three attention
        projections drawn as one 3d x d matrix. Vectors keep PyTorch's defaults: zeros for
        attention biases, uniform within 1/sqrt(d) for gate biases, (1, 0) for LayerNorm.
        The padding row, which no real position reads, is zero."""
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() < 2:
                    continue
                if name.endswith(("attn.query.weight", "attn.key_value.weight")):
                    nn.init.normal_(p, std=(2 / (4 * p.shape[1])) ** 0.5)
                else:
                    nn.init.xavier_normal_(p)
            for block in self.blocks:
                for linear in (block.attn.query, block.attn.key_value, block.attn.out):
                    nn.init.zeros_(linear.bias)
                for gate in (block.attn_gate, block.ffn_gate):
                    bound = gate.in_features**-0.5
                    nn.init.uniform_(gate.bias, -bound, bound)
                for norm in (block.attn_norm, block.ffn_norm):
                    norm.reset_parameters()
            self.item.weight[0].zero_()
            if self.output is not None:
                self.output.weight[0].zero_()

    def output_table(self) -> torch.Tensor:
        return (self.item if self.output is None else self.output).weight

    def tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Input and output item vectors for one step. RecTools applies dropout to the item
        table itself, so in training one dropped table serves both sides when they share
        it; with a separate output table each gets its own dropout."""
        inputs = self.drop(self.item.weight)
        return inputs, inputs if self.output is None else self.drop(self.output.weight)

    def forward(self, ids: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        """(B, L) left-padded ids -> (B, L, d); `table` is the input side of `tables()`,
        by default the item table without dropout."""
        table = self.item.weight if table is None else table
        x = self.drop(table[ids] + self.position.weight[-ids.shape[1] :])
        allowed = attention_mask(ids > 0)
        for block in self.blocks:
            x = block(x, allowed)
        return x


class ESASRecModel(NeuralModel):
    def __init__(self, cfg: RunConfig, train: TrainSplit, device: torch.device):
        defaults = SHARED_DEFAULTS | {"shared_output": True, "ffn_mult": 4, "ce_chunk": 0}
        hp = resolve(cfg.params, defaults)
        net = ESASRec(
            train.n_items, max_len_of(cfg), hp["dim"], hp["blocks"], hp["heads"],
            hp["dropout"], hp["ffn_mult"], hp["shared_output"],
        )  # fmt: skip
        super().__init__(cfg, train, device, net, hp)

    def init_net(self, net):
        net.reset_parameters()

    def make_batch(self, rows, generator):
        return batches.sasrec_batch(self.data, rows, self.max_len)

    def check_batch(self, batch):
        batches.check_sasrec_batch(batch, self.data)

    def loss(self, batch):
        labelled = batch.labels > 0
        inputs, outputs = self.net.tables()
        h = self.net(batch.inputs, inputs)[labelled]
        y = batch.labels[labelled]
        chunk = self.hparams["ce_chunk"]
        return losses.full_ce(h, outputs, y, n_items=self.n_items, chunk=chunk)

    def scores(self, inputs):
        return self.net(inputs)[:, -1] @ self.net.output_table().T


register_arm("esasrec")(ESASRecModel)
