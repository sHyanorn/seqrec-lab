import math

import hstu_reference
import pytest
import torch

from seqrec.models import hstu

LENGTH = 12
N_ITEMS = 40
TEN_YEARS = 10 * 365 * 86_400
ROWS = (12, 11, 5, 1)  # items per row: one full row, three padded ones


def sequences(seed: int = 0):
    """Per row: item ids, their times in seconds and the time of the next item. Half the
    gaps are 0 s; the others are log-uniform between 1 s and 10 years."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for n in ROWS:
        items = torch.randint(1, N_ITEMS + 1, (n,), generator=g)
        gaps = torch.exp(torch.rand(n, generator=g) * math.log(TEN_YEARS)).long()
        gaps[torch.randperm(n, generator=g)[: (n + 1) // 2]] = 0
        times = 1_000_000_000 + torch.cat([torch.zeros(1, dtype=torch.long), gaps.cumsum(0)])
        rows.append((items, times[:-1], times[-1]))
    return rows


def left_padded(rows):
    """Our layout: ids, key times and the authors' query times (the next item's time)."""
    ids = torch.zeros(len(rows), LENGTH, dtype=torch.long)
    times, query = ids.clone(), ids.clone()
    for b, (items, t, nxt) in enumerate(rows):
        n = len(items)
        ids[b, LENGTH - n :] = items
        times[b, LENGTH - n :] = t
        query[b, LENGTH - n :] = torch.cat([t[1:], nxt[None]])
        if n == LENGTH:  # the authors' code has no slot after a full row
            query[b, -1] = t[-1]
    return ids, times, query


def right_padded(rows):
    """The authors' layout: lengths, ids, and times with the next item's time appended."""
    lengths = torch.tensor([len(items) for items, _, _ in rows])
    ids = torch.zeros(len(rows), LENGTH, dtype=torch.long)
    times = ids.clone()
    for b, (items, t, nxt) in enumerate(rows):
        n = len(items)
        ids[b, :n] = items
        times[b, :n] = t
        if n < LENGTH:
            times[b, n] = nxt
    return lengths, ids, times


def pair(dim: int, heads: int, blocks: int = 2, seed: int = 0):
    """Our network and the authors', holding the same random weights."""
    ref = hstu_reference.load()
    torch.manual_seed(seed)
    ours = hstu.HSTU(N_ITEMS, LENGTH, dim, blocks, heads, 0.2, True)
    for p in ours.parameters():  # default-sized weights would hide a wrong scale
        torch.nn.init.normal_(p, std=0.3)
    theirs = ref.hstu.HSTU(
        max_sequence_len=LENGTH - 1,
        max_output_len=1,
        embedding_dim=dim,
        num_blocks=blocks,
        num_heads=heads,
        linear_dim=dim // heads,
        attention_dim=dim // heads,
        normalization="rel_bias",
        linear_config="uvqk",
        linear_activation="silu",
        linear_dropout_rate=0.2,
        attn_dropout_rate=0.0,
        embedding_module=ref.embeddings.LocalEmbeddingModule(N_ITEMS, dim),
        similarity_module=ref.similarity(),
        input_features_preproc_module=(
            ref.preprocessors.LearnablePositionalEmbeddingInputFeaturesPreprocessor(
                max_sequence_len=LENGTH, embedding_dim=dim, dropout_rate=0.2
            )
        ),
        output_postproc_module=ref.postprocessors.L2NormEmbeddingPostprocessor(dim, eps=1e-6),
        verbose=False,
    )
    with torch.no_grad():
        theirs._embedding_module._item_emb.weight.copy_(ours.item.weight)
        theirs._input_features_preproc._pos_emb.weight.copy_(ours.position.weight)
        for layer, block in zip(theirs._hstu._attention_layers, ours.blocks, strict=True):
            layer._uvqk.copy_(block.uvqk)
            layer._o.load_state_dict(block.out.state_dict())
            layer._rel_attn_bias._ts_w.copy_(block.time_bias)
            # Their table holds 2L - 1 offsets, entry L - 1 + j - i; future keys are masked.
            torch.nn.init.normal_(layer._rel_attn_bias._pos_w, std=0.3)
            layer._rel_attn_bias._pos_w[:LENGTH].copy_(block.position_bias.flip(0))
    return ours.eval(), theirs.eval()


def test_cumsum_operator():
    got = torch.ops.fbgemm.asynchronous_complete_cumsum(torch.tensor([2, 0, 3]))
    assert got.tolist() == [0, 2, 2, 5]


def test_jagged_operators_on_hand_made_rows():
    hstu_reference.load()
    values = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    offsets = torch.tensor([0, 2, 2, 5])  # rows of 2, 0 and 3 entries
    dense = torch.ops.fbgemm.jagged_to_padded_dense(
        values=values, offsets=[offsets], max_lengths=[4], padding_value=0.0
    )
    expected = torch.zeros(3, 4, 2)
    expected[0, :2] = values[:2]
    expected[2, :3] = values[2:]
    assert torch.equal(dense, expected)
    back, back_offsets = torch.ops.fbgemm.dense_to_jagged(dense, [offsets])
    assert torch.equal(back, values) and torch.equal(back_offsets[0], offsets)
    marked = dense.clone()
    marked[0, 2:] = 7.0  # entries beyond a row's length are dropped
    assert torch.equal(torch.ops.fbgemm.dense_to_jagged(marked, [offsets])[0], values)
    short = torch.ops.fbgemm.jagged_to_padded_dense(values, [offsets], [2], 9.0)
    assert short.tolist() == [[[1, 10], [2, 20]], [[9, 9], [9, 9]], [[3, 30], [4, 40]]]


@pytest.fixture(autouse=True)
def _reference_loaded():
    hstu_reference.load()


def test_time_buckets_by_hand():
    key = torch.zeros(1, 1, dtype=torch.long)
    gaps = [0, 1, 2, 3, 4, 60, 3600, 86_400, TEN_YEARS, 4 * 10**18, -86_400]
    got = [hstu.time_buckets(torch.tensor([[g]]), key).item() for g in gaps]
    # floor(ln(max(|gap|, 1)) / 0.301); the last bucket, 128, takes everything above it.
    assert got == [0, 0, 2, 3, 4, 13, 27, 37, 65, 128, 37]


def test_bias_matches_the_reference_module():
    ours, theirs = pair(dim=16, heads=1)
    module = theirs._hstu._attention_layers[0]._rel_attn_bias
    block = ours.blocks[0]
    g = torch.Generator().manual_seed(3)
    times = torch.randint(0, 2 * TEN_YEARS, (5, LENGTH + 1), generator=g).sort(1).values
    times[0, 4:8] = times[0, 4]  # equal times
    times[1, -2:] = times[1, 0] + 4 * 10**18  # a gap beyond the last bucket
    with torch.no_grad():
        # Given (B, L) times, the module reads the query time of position i at i + 1 and
        # repeats the last column, so the last position's query time is its own time.
        expected = module(times[:, :-1])
        query = torch.cat([times[:, 1:-1], times[:, -2:-1]], dim=1)
        buckets = hstu.time_buckets(query, times[:, :-1])
        index = torch.arange(LENGTH)
        distance = (index[:, None] - index[None, :]).clamp(min=0)
        got = block.time_bias[buckets] + block.position_bias[distance]
    lower = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
    assert buckets.max() == hstu.BUCKETS and buckets.min() == 0
    torch.testing.assert_close(got[:, lower], expected[:, lower], atol=0, rtol=0)


@pytest.mark.parametrize(("dim", "heads"), [(16, 1), (16, 2), (32, 1), (32, 2)])
def test_block_matches_the_reference(dim, heads):
    ours, theirs = pair(dim, heads)
    rows = sequences()
    ids, times, query = left_padded(rows)
    lengths, _, their_times = right_padded(rows)
    real = ids > 0
    torch.manual_seed(1)
    x = torch.randn(len(rows), LENGTH, dim) * real[..., None]
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    index = torch.arange(LENGTH)
    with torch.no_grad():
        got = ours.blocks[0](
            x,
            hstu.time_buckets(query, times),
            (index[:, None] - index[None, :]).clamp(min=0),
            hstu.causal_mask(real),
        )
        expected, _ = theirs._hstu._attention_layers[0](
            x=x[real],  # row by row, each row's items in order
            x_offsets=offsets,
            all_timestamps=their_times,
            invalid_attn_mask=torch.ones(LENGTH, LENGTH).tril(),
        )
    assert expected.shape == (sum(ROWS), dim)
    torch.testing.assert_close(got[real], expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize(("dim", "heads"), [(16, 1), (16, 2), (32, 1), (32, 2)])
def test_network_matches_the_reference(dim, heads):
    ours, theirs = pair(dim, heads)
    rows = sequences()
    ids, times, query = left_padded(rows)
    lengths, their_ids, their_times = right_padded(rows)
    with torch.no_grad():
        got = ours(ids, times, query_times=query)
        expected, _ = theirs.generate_user_embeddings(
            past_lengths=lengths,
            past_ids=their_ids,
            past_embeddings=theirs.get_item_embeddings(their_ids),
            past_payloads={"timestamps": their_times},
        )
    assert got.dtype == torch.float32
    for b, n in enumerate(ROWS):
        torch.testing.assert_close(got[b, LENGTH - n :], expected[b, :n], atol=1e-5, rtol=0)
        assert not got[b, : LENGTH - n].any() and not expected[b, n:].any()
    norms = got[ids > 0].norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)


def test_agreement_needs_the_same_times():
    """The comparison is sensitive to the time inputs: the position's own time as the
    query time, which the arm uses, gives other outputs than the next item's time."""
    ours, _ = pair(dim=16, heads=2)
    ids, times, query = left_padded(sequences())
    with torch.no_grad():
        own = ours(ids, times)
        torch.testing.assert_close(own, ours(ids, times, query_times=times), atol=0, rtol=0)
        assert (own - ours(ids, times, query_times=query)).abs().max() > 1e-3
        assert (own - ours(ids, times * 1000)).abs().max() > 1e-3  # the unit matters


def test_outputs_are_causal_in_items_and_times():
    ours, _ = pair(dim=16, heads=2)
    ids, times, _ = left_padded(sequences())
    with torch.no_grad():
        before = ours(ids, times)
        for t in (0, 5, 10):
            changed_ids, changed_times = ids.clone(), times.clone()
            changed_ids[0, t + 1 :] = (ids[0, t + 1 :] % N_ITEMS) + 1
            changed_times[0, t + 1 :] += 100 * TEN_YEARS  # moves every later gap's bucket
            for after in (ours(changed_ids, times), ours(ids, changed_times)):
                torch.testing.assert_close(before[:, : t + 1], after[:, : t + 1], atol=0, rtol=0)
                assert (before[0, t + 1 :] - after[0, t + 1 :]).abs().max() > 1e-4


def test_padded_positions_do_not_reach_the_outputs():
    ours, _ = pair(dim=16, heads=2)
    ids, times, _ = left_padded(sequences())
    pad = ids == 0
    other = torch.where(pad, 123_456_789, times)  # times stored at padded positions
    with torch.no_grad():
        base = ours(ids, times)
        torch.testing.assert_close(base, ours(ids, other), atol=0, rtol=0)
        assert not base[pad].any()


def test_reset_parameters_follows_the_authors_initialisation():
    torch.manual_seed(0)
    net = hstu.HSTU(5000, 200, 64, 2, 1, 0.2, False)
    net.reset_parameters()
    block = net.blocks[1]
    for table in (net.item, net.output):
        assert not table.weight[0].any()
        assert table.weight.abs().max() <= 2 * hstu.INIT_STD
        assert table.weight[1:].std().item() == pytest.approx(0.88 * hstu.INIT_STD, rel=0.03)
    assert net.position.weight.std().item() == pytest.approx(math.sqrt(2 / (200 + 64)), rel=0.05)
    assert block.uvqk.std().item() == pytest.approx(hstu.INIT_STD, rel=0.05)
    assert block.time_bias.std().item() == pytest.approx(hstu.INIT_STD, rel=0.25)
    assert block.position_bias.std().item() == pytest.approx(hstu.INIT_STD, rel=0.25)
    limit = math.sqrt(6 / (64 + 64))
    assert block.out.weight.abs().max() <= limit
    assert block.out.weight.std().item() == pytest.approx(limit / math.sqrt(3), rel=0.05)
    assert block.out.bias.abs().max() <= 1 / 8 and block.out.bias.any()
