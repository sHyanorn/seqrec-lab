"""Timestamps for a model that reads them (D088): the unit of each source, the times of a
row's positions, timed batches, and the evaluator, which shows a scorer the times of its
inputs and never the time of a target."""

import gzip
import zipfile
from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import random_frame
from test_batches import train_split

from seqrec.data import readers
from seqrec.data.invariants import InvariantError
from seqrec.data.preprocess import build_log
from seqrec.data.registry import DATASETS, to_seconds
from seqrec.data.splits import Sequences, position_times, shuffle_eval_inputs, shuffle_order
from seqrec.data.store import build_splits
from seqrec.eval.ranking import DeviceSplit, evaluate, input_times, model_inputs
from seqrec.models import batches

CPU = torch.device("cpu")
NOON = 1_483_617_600  # 2017-01-05 12:00:00 UTC, in seconds


# --- units ---------------------------------------------------------------------------------


def test_every_source_has_its_unit_and_converts_to_whole_seconds():
    units = {name: spec.time_unit for name, spec in DATASETS.items()}
    assert units == {
        "ml-1m": "s", "ml-20m": "s", "steam": "d", "video-games": "ms", "toys-and-games": "ms",
    }  # fmt: skip
    ts = np.array([0, 1, 1999, 17_171, NOON * 1000 + 999], dtype=np.int64)
    assert to_seconds(ts, "ml-1m").tolist() == ts.tolist()
    assert to_seconds(ts, "steam").tolist() == (ts * 86_400).tolist()
    assert to_seconds(ts, "video-games").tolist() == [0, 0, 1, 17, NOON]
    as_tensor = to_seconds(torch.from_numpy(ts), "toys-and-games")
    assert as_tensor.dtype == torch.int64 and as_tensor.tolist() == [0, 0, 1, 17, NOON]
    assert to_seconds(ts, "steam").dtype == np.int64


def _raw_file(tmp_path, name):
    """One interaction at noon on 2017-01-05 in the format of the dataset's source."""
    path = tmp_path / DATASETS[name].filename
    if name == "ml-1m":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("ml-1m/ratings.dat", f"1::7::4::{NOON}\n")
    elif name == "ml-20m":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("ml-20m/ratings.csv", f"userId,movieId,rating,timestamp\n1,7,4.0,{NOON}\n")
    elif name == "steam":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write("{u'username': u'a', u'product_id': u'7', u'date': u'2017-01-05'}\n")
    else:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(f"user_id,parent_asin,rating,timestamp\nU1,B7,5.0,{NOON * 1000 + 250}\n")
    return path


@pytest.mark.parametrize("name", DATASETS)
def test_a_readers_timestamp_becomes_the_second_it_was_written_at(tmp_path, name):
    """The unit in the registry is the unit the reader keeps. Steam states days, so its second
    is midnight; the others give the second itself."""
    df, _ = readers.READERS[name](_raw_file(tmp_path, name))
    expected = NOON - 43_200 if name == "steam" else NOON
    assert to_seconds(df["ts"].to_numpy(), name).tolist() == [expected]


# --- the times of positions ----------------------------------------------------------------


@pytest.fixture(scope="module")
def splits():
    return build_splits(build_log(random_frame()), "loo")[0]


def test_position_times_are_the_items_times_in_source_order(splits):
    for seqs in (splits.train.seqs, splits.validation.inputs):
        assert np.array_equal(position_times(seqs), seqs.ts)
    tied = Sequences(np.array([0, 3, 5]), np.array([4, 5, 6, 1, 2]), np.array([9, 9, 12, 3, 3]),
                     np.arange(5))  # fmt: skip
    assert position_times(tied).tolist() == [9, 9, 12, 3, 3]


def test_a_shuffle_moves_items_and_leaves_the_times_of_positions(splits):
    """D088: after either shuffle a row's items are permuted and so are their own times, but
    the times of the row's positions are the ordered ones, the same for every permutation."""
    shuffled = shuffle_order(splits, seed=3)
    for before, after in (
        (splits.train.seqs, shuffled.train.seqs),
        (splits.validation.inputs, shuffled.validation.inputs),
        (splits.validation.inputs,
         shuffle_eval_inputs(splits.validation, 5, len(splits.full.items)).inputs),
    ):  # fmt: skip
        assert not np.array_equal(after.items, before.items)
        assert not np.array_equal(after.ts, before.ts)  # an item's time moved with it
        assert np.array_equal(position_times(after), before.ts)
        assert np.array_equal(position_times(after), position_times(before))


# --- timed batches -------------------------------------------------------------------------


def timed_data(rows, times):
    train = train_split(rows, 10)
    return batches.TrainData(train, CPU, np.asarray(times, dtype=np.int64))


def test_timed_batch_carries_the_times_of_its_inputs():
    data = timed_data([[5, 6, 7, 8], [3, 9]], [10, 20, 20, 45, 7, 8])
    batch = batches.timed_batch(data, torch.tensor([0, 1]), length=4)
    assert batch.inputs.tolist() == [[0, 5, 6, 7], [0, 0, 0, 3]]
    assert batch.labels.tolist() == [[0, 6, 7, 8], [0, 0, 0, 9]]
    assert batch.times.tolist() == [[0, 10, 20, 20], [0, 0, 0, 7]]
    batches.check_timed_batch(batch, data)
    short = batches.timed_batch(data, torch.tensor([0]), length=2)
    assert short.times.tolist() == [[20, 20]]


def test_the_time_of_a_rows_last_label_is_never_read():
    """The last item of a window is predicted and never shown, and its time stays out."""
    rows = [[5, 6, 7, 8], [3, 9]]
    data = timed_data(rows, [10, 20, 20, 45, 7, 8])
    moved = timed_data(rows, [10, 20, 20, 99_999, 7, -5])
    for length in (4, 2):
        a = batches.timed_batch(data, torch.tensor([0, 1]), length)
        b = batches.timed_batch(moved, torch.tensor([0, 1]), length)
        assert torch.equal(a.times, b.times)


def test_timed_check_rejects_wrong_and_decreasing_times():
    data = timed_data([[5, 6, 7, 8], [3, 9]], [10, 20, 20, 45, 7, 8])
    good = batches.timed_batch(data, torch.tensor([0, 1]), length=4)
    with pytest.raises(InvariantError, match="times must be those of the input items"):
        batches.check_timed_batch(replace(good, times=good.times.roll(1, dims=1)), data)
    with pytest.raises(InvariantError, match="times must be those of the input items"):
        label_times = torch.tensor([[0, 20, 20, 45], [0, 0, 0, 8]])
        batches.check_timed_batch(replace(good, times=label_times), data)
    backwards = timed_data([[5, 6, 7, 8], [3, 9]], [10, 30, 20, 45, 7, 8])
    with pytest.raises(InvariantError, match="must not decrease"):
        batch = batches.timed_batch(backwards, torch.tensor([0, 1]), length=4)
        batches.check_timed_batch(batch, backwards)
    with pytest.raises(InvariantError):  # the checks of an untimed batch still apply
        batches.check_timed_batch(replace(good, labels=good.inputs), data)


def test_untimed_training_data_holds_no_times(splits):
    data = batches.TrainData(splits.train, CPU)
    assert data.times is None
    assert batches.sasrec_batch(data, data.rows[:4], 8).times is None


# --- the evaluator ---------------------------------------------------------------------------


class Spy:
    """A scorer that keeps what it is called with and scores every item alike."""

    def __init__(self, n_items):
        self.n_items, self.calls = n_items, []

    def __call__(self, *args):
        self.calls.append(args)
        return torch.zeros(len(args[0]), self.n_items + 1)


def test_an_untimed_scorer_gets_inputs_only_and_no_times_are_loaded(splits):
    spy = Spy(splits.n_items)
    evaluate(spy, splits.validation, 8)
    assert {len(args) for args in spy.calls} == {1}
    assert DeviceSplit.of(splits.validation, CPU).times is None


def test_a_timed_scorer_gets_the_times_of_its_inputs(splits):
    val = splits.validation
    spy = Spy(splits.n_items)
    evaluate(spy, val, 8, batch_size=7, timed=True)
    row = 0
    for inputs, times in spy.calls:
        assert times.shape == inputs.shape and times.dtype == torch.int64
        for ids, ts in zip(inputs.tolist(), times.tolist(), strict=True):
            a, b = val.inputs.indptr[row], val.inputs.indptr[row + 1]
            kept = min(b - a, 8)
            assert ids == [0] * (8 - kept) + val.inputs.items[b - kept : b].tolist()
            assert ts == [0] * (8 - kept) + val.inputs.ts[b - kept : b].tolist()
            row += 1
    assert row == len(val)


def test_a_targets_time_never_reaches_a_scorer(splits):
    """Runtime side of the isolation (the static side is in test_isolation.py): the device
    copy of a split holds no target time, and changing every target time changes no call."""
    val = splits.validation
    assert not np.isin(val.target_ts, val.inputs.ts).all()  # the test can tell them apart
    ds = DeviceSplit.of(val, CPU, timed=True)
    assert ds.times.tolist() == val.inputs.ts.tolist()
    assert set(vars(ds)) == {"indptr", "items", "targets", "times"}
    calls = []
    for target_ts in (val.target_ts, val.target_ts + 10**9, np.zeros_like(val.target_ts)):
        spy = Spy(splits.n_items)
        evaluate(spy, replace(val, target_ts=target_ts), 8, timed=True)
        calls.append(spy.calls)
    for other in calls[1:]:
        for mine, theirs in zip(calls[0], other, strict=True):
            assert all(torch.equal(x, y) for x, y in zip(mine, theirs, strict=True))


def test_a_shuffled_split_is_scored_with_the_times_of_its_positions(splits):
    val = splits.validation
    for shuffled in (
        shuffle_order(splits, seed=3).validation,
        shuffle_eval_inputs(val, 5, len(splits.full.items)),
    ):
        ds = DeviceSplit.of(shuffled, CPU, timed=True)
        assert ds.times.tolist() == val.inputs.ts.tolist()  # ordered, as before the shuffle
        assert ds.times.tolist() != shuffled.inputs.ts.tolist()
        length = int(val.inputs.lengths().max())
        ordered = DeviceSplit.of(val, CPU, timed=True)
        whole = (0, len(val), length)
        assert torch.equal(input_times(ds, *whole), input_times(ordered, *whole))
        assert not torch.equal(model_inputs(ds, *whole), model_inputs(ordered, *whole))
