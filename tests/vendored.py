"""Loads the authors' code that the new arms are checked against (tests/test_hstu.py,
tests/test_esasrec.py).

The files under tests/reference/ are kept verbatim, so what they import is supplied here.
Their package paths are entered in sys.modules, and the pieces the comparisons do not run
are small stand-ins: for HSTU the similarity interface, the last-position gather and the
initialiser; for eSASRec the base classes of RecTools' item network and similarity module.
The three fbgemm operators the HSTU code calls are defined with torch.library in plain
PyTorch and checked on hand-made cases in the tests. Nothing here is imported by the
package.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import warnings
from pathlib import Path

import torch

REFERENCE = Path(__file__).parent / "reference"
PACKAGE = "generative_recommenders.research"
SEQUENTIAL = f"{PACKAGE}.modeling.sequential"


def complete_cumsum(lengths: torch.Tensor) -> torch.Tensor:
    """(B,) lengths -> (B + 1,) offsets that start at 0."""
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])


def _lengths(offsets: list[torch.Tensor]) -> torch.Tensor:
    (off,) = offsets
    return off[1:] - off[:-1]


def jagged_to_padded_dense(
    values: torch.Tensor,
    offsets: list[torch.Tensor],
    max_lengths: list[int],
    padding_value: float = 0.0,
) -> torch.Tensor:
    """(sum of lengths, D) rows -> (B, n, D), each sequence first and padded on the right;
    a sequence longer than n keeps its first n rows."""
    (n,) = max_lengths
    lengths = _lengths(offsets)
    col = torch.arange(n, device=values.device)
    keep = col[None] < lengths[:, None]
    out = values.new_full((len(lengths), n, *values.shape[1:]), padding_value)
    out[keep] = values[(offsets[0][:-1, None] + col[None])[keep]]
    return out


def dense_to_jagged(dense: torch.Tensor, offsets: list[torch.Tensor], total_l: int | None = None):
    """(B, n, D) -> the first `length` rows of every sequence, concatenated, and the offsets."""
    keep = torch.arange(dense.shape[1], device=dense.device)[None] < _lengths(offsets)[:, None]
    return dense[keep], list(offsets)


_OPS = {
    "asynchronous_complete_cumsum(Tensor t_in) -> Tensor": complete_cumsum,
    "jagged_to_padded_dense(Tensor values, Tensor[] offsets, int[] max_lengths, "
    "float padding_value=0.0) -> Tensor": jagged_to_padded_dense,
    "dense_to_jagged(Tensor data, Tensor[] x_offsets, int? total_L=None) "
    "-> (Tensor, Tensor[])": dense_to_jagged,
}
_library = None


def _define_ops() -> None:
    """Defines the operators once, and only where fbgemm itself is not installed."""
    global _library
    if _library is not None or hasattr(torch.ops.fbgemm, "dense_to_jagged"):
        return
    _library = torch.library.Library("fbgemm", "DEF")
    for schema, fn in _OPS.items():
        _library.define(schema)
        _library.impl(schema.split("(")[0], fn, "CompositeImplicitAutograd")


def _module(name: str, **members) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(members)
    sys.modules[name] = module
    return module


def _load(name: str, file: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, REFERENCE / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    with warnings.catch_warnings():  # docstrings in the verbatim files hold "\s"
        warnings.simplefilter("ignore", SyntaxWarning)
        spec.loader.exec_module(module)
    return module


def _truncated_normal(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return torch.nn.init.trunc_normal_(x, mean, std, mean - 2 * std, mean + 2 * std)


class _SimilarityModule(torch.nn.Module):
    pass


class _Encoder(torch.nn.Module):
    def __init__(self, ndp_module):
        super().__init__()
        self._ndp_module = ndp_module


def _not_used(*args, **kwargs):
    raise NotImplementedError("the agreement tests do not take this path")


def load_hstu() -> types.SimpleNamespace:
    """generative-recommenders: `hstu`, `preprocessors`, `postprocessors`, `embeddings`."""
    if f"{SEQUENTIAL}.hstu" not in sys.modules:
        _define_ops()
        parts = PACKAGE.split(".") + ["modeling", "sequential"]
        for i in range(1, len(parts) + 1):
            _module(".".join(parts[:i]))
        _module(f"{PACKAGE}.rails")
        _module(f"{PACKAGE}.rails.similarities")
        _module(f"{PACKAGE}.rails.similarities.module", SimilarityModule=_SimilarityModule)
        _module(f"{PACKAGE}.modeling.initialization", truncated_normal=_truncated_normal)
        _module(
            f"{PACKAGE}.modeling.similarity_module",
            SequentialEncoderWithLearnedSimilarityModule=_Encoder,
        )
        _module(f"{SEQUENTIAL}.utils", get_current_embeddings=_not_used)
        for name in ("embedding_modules", "input_features_preprocessors", "output_postprocessors"):
            _load(f"{SEQUENTIAL}.{name}", f"gr_{name}.py")
        _load(f"{SEQUENTIAL}.hstu", "gr_hstu.py")
    return types.SimpleNamespace(
        hstu=sys.modules[f"{SEQUENTIAL}.hstu"],
        preprocessors=sys.modules[f"{SEQUENTIAL}.input_features_preprocessors"],
        postprocessors=sys.modules[f"{SEQUENTIAL}.output_postprocessors"],
        embeddings=sys.modules[f"{SEQUENTIAL}.embedding_modules"],
        similarity=_SimilarityModule,
    )


RECTOOLS = "rectools.models.nn"
BENCHMARK = "transformer_benchmark.transformer_layers"


def load_esasrec() -> types.SimpleNamespace:
    """RecTools 0.13.0 `blocks` and `backbone`; transformer_benchmark `ligr` and `swiglu`."""
    if f"{BENCHMARK}.ligr" not in sys.modules:
        for package in (f"{RECTOOLS}.transformers", BENCHMARK):
            parts = package.split(".")
            for i in range(1, len(parts) + 1):
                _module(".".join(parts[:i]))
        _module(f"{RECTOOLS}.item_net", ItemNetBase=torch.nn.Module)
        _module(f"{RECTOOLS}.transformers.similarity", SimilarityModuleBase=torch.nn.Module)
        _load(f"{RECTOOLS}.transformers.net_blocks", "rt_net_blocks.py")
        _load(f"{RECTOOLS}.transformers.torch_backbone", "rt_torch_backbone.py")
        _load(f"{BENCHMARK}.swiglu", "tb_swiglu.py")
        _load(f"{BENCHMARK}.ligr", "tb_ligr.py")
    return types.SimpleNamespace(
        blocks=sys.modules[f"{RECTOOLS}.transformers.net_blocks"],
        backbone=sys.modules[f"{RECTOOLS}.transformers.torch_backbone"],
        ligr=sys.modules[f"{BENCHMARK}.ligr"],
        swiglu=sys.modules[f"{BENCHMARK}.swiglu"],
    )
