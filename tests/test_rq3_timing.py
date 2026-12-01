"""RQ3 timing arithmetic (METHODS 9.2, 9.4) with a planted clock: every step advances a fake
device timeline by a planted duration, so window, block and step times have known answers."""

import itertools
import statistics

import pytest
import torch

from seqrec.rq3 import repeat, timing
from seqrec.rq3.timing import ProfiledEvent
from seqrec.rq3.workload import Workload


class PlantedClock:
    """A device timeline that moves only when a planted step runs."""

    def __init__(self):
        self.t = 0.0
        self.syncs = 0

    def mark(self) -> float:
        return self.t

    def seconds(self, start: float, end: float) -> float:
        return end - start

    def sync(self) -> None:
        self.syncs += 1


def stepper(clock: PlantedClock, durations):
    it = iter(durations)

    def step():
        clock.t += next(it)

    return step


def test_a_window_needs_sixty_seconds_and_2000_steps_and_ends_on_a_block():
    """Slow steps (50 ms): 2,000 steps take 100 s, so the step count ends the window. Fast
    steps (1 ms): the 60 s end it, one block after the blocks before reached 60 s."""
    slow = PlantedClock()
    w = timing.time_window(stepper(slow, itertools.repeat(0.05)), slow)
    assert (w.steps, w.seconds, len(w.block_seconds)) == (2_000, pytest.approx(100.0), 10)
    fast = PlantedClock()
    w = timing.time_window(stepper(fast, itertools.repeat(0.001)), fast)
    assert w.steps % 200 == 0 and w.steps >= 2_000
    assert 60.0 <= w.seconds <= 60.0 + 2 * 0.2
    assert w.block_seconds == pytest.approx([0.2] * (w.steps // 200))


def check_window_step_time():
    """The repeat's step time is the window's time over its steps (METHODS 9.4), not the
    median of its blocks: one block in ten is twice as slow."""
    clock = PlantedClock()
    durations = itertools.cycle([0.01] * 200 * 9 + [0.02] * 200)
    w = timing.time_window(stepper(clock, durations), clock, min_s=0.0, min_steps=2_000)
    assert w.steps == 2_000
    assert w.step_s == pytest.approx((9 * 2.0 + 4.0) / 2_000)
    assert sum(w.block_seconds) == pytest.approx(w.seconds)


def test_the_step_time_is_the_window_time_over_its_steps():
    check_window_step_time()


def check_warm_up_is_not_timed(monkeypatch):
    """repeat.measure on a real cell whose steps are planted: the first step and the 50 warm-up
    steps take 1 s each, later ones 2 ms. Only the fast steps may enter the window."""
    clock = PlantedClock()
    durations = itertools.chain([1.0] * (1 + repeat.WARMUP_STEPS), itertools.repeat(0.002))
    planted = stepper(clock, durations)
    monkeypatch.setattr(Workload, "step", lambda self: planted())
    monkeypatch.setattr(repeat, "WARMUP_S", 0.0)
    spec = {
        "cell": {"n_items": 30, "length": 8, "dim": 8, "precision": "fp32"},
        "measure": "window",
        "window": {"min_s": 1.0, "min_steps": 400},
    }
    result = repeat.measure(spec, torch.device("cpu"), clock=clock)
    assert result["status"] == "ok"
    assert result["step_s"] == pytest.approx(0.002)


def test_warm_up_steps_are_not_timed(monkeypatch):
    check_warm_up_is_not_timed(monkeypatch)


def test_a_short_measurement_times_each_step_and_a_cool_start_stops_at_25_seconds():
    clock = PlantedClock()
    times = timing.time_steps(stepper(clock, [0.001 * k for k in range(1, 201)]), clock, 200)
    assert times == pytest.approx([0.001 * k for k in range(1, 201)])
    assert statistics.median(times) == pytest.approx(0.1005)
    clock = PlantedClock()
    times = timing.time_steps(stepper(clock, itertools.repeat(0.3)), clock, 200, max_s=25.0)
    assert len(times) == 83 and sum(times) <= 25.0  # 83 x 0.3 = 24.9 s
    clock = PlantedClock()
    times = timing.time_steps(stepper(clock, itertools.repeat(0.01)), clock, 200, max_s=25.0)
    assert len(times) == 200  # 2 s: the step count ends it


def test_phases_run_from_one_tick_to_the_next():
    clock = PlantedClock()

    def phased(tick):
        for name, d in (("encoder", 0.003), ("scoring", 0.002), ("loss", 0.001)):
            clock.t += d
            tick(name)

    phases = timing.time_phases(phased, clock, steps=4)
    assert {k: v for k, v in phases.items()} == {
        "encoder": pytest.approx([0.003] * 4),
        "scoring": pytest.approx([0.002] * 4),
        "loss": pytest.approx([0.001] * 4),
    }


def _event(i, name, own, thread=1, seq=-1, fwd=-1, children=()):
    return ProfiledEvent(i, name, thread, seq, fwd, own, list(children))


def planted_profile() -> list[ProfiledEvent]:
    """Forward: attention range (SDPA op, seq 7, 3 s) beside a linear layer (seq 6, 5 s).
    Backward thread 2: the SDPA node (linked to seq 7 on thread 1, 4 s inside a child), the
    linear node (seq 6, 2 s) and a node with seq 7 from another thread (1 s)."""
    sdpa = _event(2, "aten::_scaled_dot_product_flash_attention", 3.0, seq=7)
    attn = _event(1, timing.ATTENTION_LABEL, 0.0, children=[sdpa])
    linear = _event(3, "aten::linear", 5.0, seq=6)
    bw_kernel = _event(5, "aten::_flash_attention_backward", 4.0, thread=2)
    bw = _event(4, timing.BACKWARD_NODE + "FlashBackward0", 0.0, thread=2, seq=7, fwd=1,
                children=[bw_kernel])  # fmt: skip
    bw_linear = _event(6, timing.BACKWARD_NODE + "AddmmBackward0", 2.0, thread=2, seq=6, fwd=1)
    other = _event(7, timing.BACKWARD_NODE + "Other", 1.0, thread=2, seq=7, fwd=9)
    return [attn, sdpa, linear, bw, bw_kernel, bw_linear, other]


def check_attention_attribution():
    assert timing.attention_time(planted_profile()) == (7.0, 15.0)


def test_attention_time_counts_the_forward_range_and_its_linked_backward_nodes():
    check_attention_attribution()


def test_the_cpu_profiler_links_attention_backward_nodes_to_the_forward_range():
    """On a real profile of a small SASRec step, the backward nodes add to the forward range."""
    from seqrec.rq3.workload import Cell

    torch.manual_seed(0)
    work = Workload(
        Cell(n_items=40, length=10, dim=16, precision="fp32", backend="math"), torch.device("cpu")
    )
    work.label_attention(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        work.step()
    events = timing.from_profiler(prof.events(), timing.cpu_self_seconds)
    both, total = timing.attention_time(events)
    forward_only = sum(
        e.own_s for r in events if r.name == timing.ATTENTION_LABEL for e in timing.subtree(r)
    )
    assert 0 < forward_only < both < total
    result = timing.profile_attention(work.step, 2, torch.device("cpu"))
    assert 0 < result["attention_share"] < 1


class FakeEvent:
    def __init__(self, i, name, own, children=()):
        self.id, self.name, self.thread, self.sequence_nr, self.fwd_thread = i, name, 1, -1, None
        self.own, self.cpu_children = own, list(children)


def test_profiler_events_with_one_id_stay_apart():
    """On CUDA a kernel's correlation id can equal an operator's id; neither may replace the
    other (review of 2026-12-01)."""
    op = FakeEvent(7, "aten::mm", 0.001)
    kernel = FakeEvent(7, "ampere_gemm", 0.0)
    attention = FakeEvent(1, timing.ATTENTION_LABEL, 0.0, [op])
    events = timing.from_profiler([attention, op, kernel], lambda fe: fe.own)
    assert timing.attention_time(events) == (0.001, 0.001)
