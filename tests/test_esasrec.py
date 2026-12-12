"""eSASRec network against its authors' code (tests/reference/tb_*.py, rt_*.py; D088).

Our network and the reference get the same random weights and the same left-padded
rows, and their outputs agree within 1e-5 absolute in fp32 at every position, padded
ones included. The reference path is the one the published configuration takes:
RecTools' `encode_sessions` with the causal mask and the key padding mask, LiGR layers
with SwiGLU, inverse learnable positions.
"""

import pytest
import torch
import vendored

from seqrec.models import esasrec, sasrec

N_ITEMS, LENGTH = 40, 12
ROWS = (12, 11, 5, 1, 0)  # real items per row; the last row is all padding
SHAPES = [(16, 1, 4), (16, 2, 1), (32, 1, 2), (32, 2, 4)]  # dim, heads, FFN multiplier
ATOL = 1e-5


@pytest.fixture(scope="module")
def ref():
    return vendored.load_esasrec()


def randomise(module: torch.nn.Module) -> None:
    for p in module.parameters():  # LayerNorm defaults would hide a swapped norm
        torch.nn.init.normal_(p, std=0.3)


def left_padded(seed: int = 0, length: int = LENGTH) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(len(ROWS), length, dtype=torch.long)
    for row, n in enumerate(ROWS):
        n = min(n, length)
        if n:
            ids[row, -n:] = torch.randint(1, N_ITEMS + 1, (n,), generator=g)
    return ids


def copy_attention(ours: sasrec.Attention, mha: torch.nn.MultiheadAttention) -> None:
    mha.in_proj_weight.copy_(torch.cat([ours.query.weight, ours.key_value.weight]))
    mha.in_proj_bias.copy_(torch.cat([ours.query.bias, ours.key_value.bias]))
    mha.out_proj.load_state_dict(ours.out.state_dict())


def copy_block(ours: esasrec.Block, layer: torch.nn.Module) -> None:
    layer.layer_norm_1.load_state_dict(ours.attn_norm.state_dict())
    copy_attention(ours.attn, layer.multi_head_attn)
    layer.gating_linear_1.load_state_dict(ours.attn_gate.state_dict())
    layer.layer_norm_2.load_state_dict(ours.ffn_norm.state_dict())
    layer.feed_forward.ff_linear_1.weight.copy_(ours.ffn.gate.weight)
    layer.feed_forward.ff_linear_3.weight.copy_(ours.ffn.value.weight)
    layer.feed_forward.ff_linear_2.weight.copy_(ours.ffn.out.weight)
    layer.gating_linear_2.load_state_dict(ours.ffn_gate.state_dict())


def pair(ref, dim, heads, mult, blocks=2, max_len=LENGTH, seed=0):
    """Our network and the reference backbone with the same random weights."""
    torch.manual_seed(seed)
    ours = esasrec.ESASRec(N_ITEMS, max_len, dim, blocks, heads, 0.0, mult, True)
    randomise(ours)
    theirs = ref.backbone.TransformerTorchBackbone(
        n_heads=heads,
        dropout_rate=0.0,
        item_model=torch.nn.Identity(),
        pos_encoding_layer=ref.blocks.LearnableInversePositionalEncoding(True, max_len, dim),
        transformer_layers=ref.ligr.LiGRLayers(blocks, dim, heads, 0.0, mult),
        similarity_module=torch.nn.Identity(),
        use_causal_attn=True,
        use_key_padding_mask=True,
    )
    with torch.no_grad():
        # RecTools counts positions back from the most recent item
        theirs.pos_encoding_layer.pos_emb.weight.copy_(ours.position.weight.flip(0))
        layers = theirs.transformer_layers.transformer_blocks
        for block, layer in zip(ours.blocks, layers, strict=True):
            copy_block(block, layer)
    return ours.eval(), theirs.eval()


def test_swiglu_by_hand():
    ffn = esasrec.SwiGLU(2, 3, 0.0).eval()
    with torch.no_grad():
        ffn.gate.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        ffn.value.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, -1.0], [0.5, 0.5]]))
        ffn.out.weight.copy_(torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0]]))
        x = torch.tensor([1.0, -2.0])
        hidden = torch.nn.functional.silu(torch.tensor([1.0, -2.0, -1.0])) * torch.tensor(
            [2.0, 2.0, -0.5]
        )
        expected = torch.stack([hidden.sum(), hidden[0] - hidden[2]])
        torch.testing.assert_close(ffn(x), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("mult", [1, 2, 4])
def test_swiglu_matches_the_reference(ref, mult):
    torch.manual_seed(mult)
    dim = 16
    ours = esasrec.SwiGLU(dim, mult * dim, 0.0).eval()
    randomise(ours)
    theirs = ref.swiglu.SwigluFeedForward(dim, mult * dim, 0.0, bias=False).eval()
    x = torch.randn(3, 5, dim)
    with torch.no_grad():
        theirs.ff_linear_1.weight.copy_(ours.gate.weight)
        theirs.ff_linear_3.weight.copy_(ours.value.weight)
        theirs.ff_linear_2.weight.copy_(ours.out.weight)
        torch.testing.assert_close(ours(x), theirs(x), atol=ATOL, rtol=0)
        # the two branches are not interchangeable: SiLU is on the first only
        swapped = ours.out(torch.nn.functional.silu(ours.value(x)) * ours.gate(x))
        assert (swapped - theirs(x)).abs().max() > 0.01


@pytest.mark.parametrize("dim,heads,mult", SHAPES)
def test_block_matches_the_reference_layer(ref, dim, heads, mult):
    torch.manual_seed(dim + heads)
    ours = esasrec.Block(dim, heads, 0.0, mult).eval()
    randomise(ours)
    theirs = ref.ligr.LiGRLayer(dim, heads, 0.0, mult).eval()
    x = torch.randn(len(ROWS), LENGTH, dim)
    real = left_padded() > 0
    allowed = sasrec.attention_mask(real)
    blocked = torch.zeros(allowed.shape, dtype=x.dtype).masked_fill_(~allowed, float("-inf"))
    blocked = blocked.expand(-1, heads, -1, -1).reshape(-1, LENGTH, LENGTH)
    with torch.no_grad():
        copy_block(ours, theirs)
        torch.testing.assert_close(ours(x, allowed), theirs(x, blocked, None), atol=ATOL, rtol=0)


@pytest.mark.parametrize("dim,heads,mult", SHAPES)
def test_network_matches_the_reference_backbone(ref, dim, heads, mult):
    ours, theirs = pair(ref, dim, heads, mult)
    ids = left_padded()
    with torch.no_grad():
        got = ours(ids)
        expected = theirs.encode_sessions({"x": ids}, ours.item.weight)
    assert torch.isfinite(expected).all() and expected.abs().max() > 0.1
    torch.testing.assert_close(got, expected, atol=ATOL, rtol=0)


def test_shorter_window_matches_the_reference(ref):
    ours, theirs = pair(ref, 16, 2, 4, max_len=LENGTH + 5)
    ids = left_padded(seed=1)  # width 12 in a table of 17 positions
    with torch.no_grad():
        expected = theirs.encode_sessions({"x": ids}, ours.item.weight)
        torch.testing.assert_close(ours(ids), expected, atol=ATOL, rtol=0)


def test_agreement_needs_the_reference_conventions(ref):
    """Each convention the docstring names moves the outputs away from the reference."""
    ours, theirs = pair(ref, 16, 1, 4)
    ids = left_padded()
    table = ours.item.weight
    with torch.no_grad():
        expected = theirs.encode_sessions({"x": ids}, table)
        real = (ids > 0)[:3]  # rows with at least five items
        scaled = ours(ids, table * 16**0.5)
        assert (scaled - expected)[:3][real].abs().max() > 0.01  # SASRec's sqrt(d) scale
        ours.position.weight.copy_(ours.position.weight.flip(0))
        assert (ours(ids) - expected)[:3][real].abs().max() > 0.01  # positions counted forward


def test_outputs_are_causal():
    torch.manual_seed(0)
    model = esasrec.ESASRec(N_ITEMS, LENGTH, 16, 2, 2, 0.0, 4, True).eval()
    randomise(model)
    ids = left_padded()
    for t in (0, 5, 10):
        changed = ids.clone()
        changed[:, t + 1 :] = torch.randint(1, N_ITEMS + 1, changed[:, t + 1 :].shape)
        with torch.no_grad():
            before, after = model(ids), model(changed)
        torch.testing.assert_close(before[:, : t + 1], after[:, : t + 1], atol=1e-6, rtol=0)
        assert not torch.allclose(before[:, t + 1 :], after[:, t + 1 :])


def test_padded_positions_do_not_reach_real_ones():
    torch.manual_seed(0)
    model = esasrec.ESASRec(N_ITEMS, LENGTH, 16, 2, 2, 0.0, 4, True).eval()
    randomise(model)
    ids = left_padded()
    with torch.no_grad():
        out = model(ids)
        table = model.item.weight.clone()
        table[0] = torch.randn(16)  # whatever stands in the padding row
        other = model(ids, table)
    assert torch.isfinite(out).all()
    real = ids > 0
    torch.testing.assert_close(out[real], other[real], atol=1e-6, rtol=0)
    assert not torch.allclose(out[~real], other[~real])


def test_reset_parameters_follows_rectools_initialisation():
    torch.manual_seed(0)
    dim, n_items, max_len = 64, 5000, 200
    model = esasrec.ESASRec(n_items, max_len, dim, 2, 1, 0.1, 4, False)
    for p in model.parameters():  # whatever stood there before
        torch.nn.init.constant_(p, 7.0)
    model.reset_parameters()

    def xavier(rows, cols):
        return (2 / (rows + cols)) ** 0.5

    for table in (model.item, model.output):
        assert table.weight[0].abs().max() == 0
        assert table.weight[1:].std().item() == pytest.approx(xavier(n_items + 1, dim), rel=0.02)
    assert model.position.weight.std().item() == pytest.approx(xavier(max_len, dim), rel=0.03)
    for block in model.blocks:
        # nn.MultiheadAttention holds query, key and value as one (3d, d) matrix
        packed = torch.cat([block.attn.query.weight, block.attn.key_value.weight])
        assert packed.std().item() == pytest.approx(xavier(3 * dim, dim), rel=0.03)
        assert block.attn.out.weight.std().item() == pytest.approx(xavier(dim, dim), rel=0.05)
        for linear in (block.attn.query, block.attn.key_value, block.attn.out):
            assert linear.bias.abs().max() == 0
        for gate in (block.attn_gate, block.ffn_gate):
            assert gate.weight.std().item() == pytest.approx(xavier(dim, dim), rel=0.05)
            assert 0 < gate.bias.abs().max() <= dim**-0.5  # nn.Linear's default
        assert block.ffn.gate.weight.std().item() == pytest.approx(xavier(dim, 4 * dim), rel=0.03)
        assert block.ffn.out.weight.std().item() == pytest.approx(xavier(dim, 4 * dim), rel=0.03)
        for norm in (block.attn_norm, block.ffn_norm):
            assert torch.equal(norm.weight, torch.ones(dim)) and norm.bias.abs().max() == 0
            assert norm.eps == 1e-5


def test_reset_parameters_matches_the_reference_layers_in_distribution(ref):
    """The same rule applied to the reference modules gives the same spread per matrix."""
    torch.manual_seed(0)
    dim = 64
    ours = esasrec.Block(dim, 1, 0.0, 4)
    model = esasrec.ESASRec(10, 4, dim, 1, 1, 0.0, 4, True)
    model.blocks[0] = ours
    model.reset_parameters()
    theirs = ref.ligr.LiGRLayer(dim, 1, 0.0, 4)
    for p in theirs.parameters():  # rectools/models/nn/transformers/lightning.py
        if p.dim() > 1:
            torch.nn.init.xavier_normal_(p)
    packed = torch.cat([ours.attn.query.weight, ours.attn.key_value.weight])
    assert packed.std().item() == pytest.approx(
        theirs.multi_head_attn.in_proj_weight.std().item(), rel=0.05
    )
    assert theirs.multi_head_attn.in_proj_bias.abs().max() == 0
    assert theirs.multi_head_attn.out_proj.bias.abs().max() == 0


def test_item_table_dropout_is_shared_between_inputs_and_outputs():
    torch.manual_seed(0)
    shared = esasrec.ESASRec(N_ITEMS, LENGTH, 16, 1, 1, 0.5, 4, True)
    inputs, outputs = shared.train().tables()
    assert inputs is outputs
    assert (inputs == 0).float().mean() > 0.3  # dropout is on the table itself
    inputs, outputs = shared.eval().tables()
    assert inputs is outputs and torch.equal(inputs, shared.item.weight)

    separate = esasrec.ESASRec(N_ITEMS, LENGTH, 16, 1, 1, 0.5, 4, False)
    inputs, outputs = separate.eval().tables()
    assert torch.equal(inputs, separate.item.weight)
    assert torch.equal(outputs, separate.output.weight)
    inputs, outputs = separate.train().tables()
    for dropped, weight in ((inputs, separate.item.weight), (outputs, separate.output.weight)):
        zero = dropped == 0
        assert 0.3 < zero.float().mean() < 0.7  # each table has its own dropout
        assert torch.equal(dropped[~zero], (weight / 0.5)[~zero])
