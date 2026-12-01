"""Timing of RQ3 measurements (METHODS 9.2, 9.4).

A clock marks points on the timeline that does the work: CUDA events on a GPU, the host clock
on a CPU, a planted clock in tests. Nothing here synchronises inside a timed loop, except to
read the end of a block that has already finished.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch

WINDOW_MIN_S = 60.0  # METHODS 9.4
WINDOW_MIN_STEPS = 2_000
BLOCK_STEPS = 200
SHORT_STEPS = 200  # METHODS 9.2, the measurement of cells outside the decision rules
ATTENTION_LABEL = "rq3.attention"
BACKWARD_NODE = "autograd::engine::evaluate_function: "


class CudaClock:
    """CUDA events on the current stream: the time the GPU took, launch gaps included."""

    def __init__(self, device: torch.device):
        self.device = device

    def mark(self) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def seconds(self, start: torch.cuda.Event, end: torch.cuda.Event) -> float:
        end.synchronize()
        return start.elapsed_time(end) / 1000

    def sync(self) -> None:
        torch.cuda.synchronize(self.device)


class HostClock:
    """On a CPU every operation has finished when it returns."""

    def mark(self) -> float:
        return time.perf_counter()

    def seconds(self, start: float, end: float) -> float:
        return end - start

    def sync(self) -> None:
        pass


def make_clock(device: torch.device):
    return CudaClock(device) if device.type == "cuda" else HostClock()


def warm_up(step: Callable[[], object], min_steps: int, min_s: float, now=time.perf_counter):
    """Untimed steps until both limits are reached; returns the number of steps."""
    start, steps = now(), 0
    while steps < min_steps or now() - start < min_s:
        step()
        steps += 1
    return steps


@dataclass
class Window:
    steps: int
    seconds: float  # first mark to last, on the clock
    block_seconds: list[float]
    wall_seconds: float  # host time between synchronisations before and after, for a check

    @property
    def step_s(self) -> float:
        """The repeat's step time: the window's time over its steps (METHODS 9.4)."""
        return self.seconds / self.steps


def time_window(
    step: Callable[[], object],
    clock,
    min_s: float = WINDOW_MIN_S,
    min_steps: int = WINDOW_MIN_STEPS,
    block: int = BLOCK_STEPS,
    wall=time.perf_counter,
) -> Window:
    """One window of consecutive steps cut into blocks; it ends at the first block boundary at
    which it holds at least `min_steps` steps and the blocks before the last took at least
    `min_s`. Reading the end of the previous block, not the current one, keeps the GPU busy."""
    clock.sync()
    wall_start = wall()
    marks = [clock.mark()]
    done_s = 0.0
    while True:
        for _ in range(block):
            step()
        marks.append(clock.mark())
        if len(marks) > 2:
            done_s = clock.seconds(marks[0], marks[-2])
        if (len(marks) - 1) * block >= min_steps and done_s >= min_s:
            break
    clock.sync()
    wall_s = wall() - wall_start
    blocks = [clock.seconds(a, b) for a, b in zip(marks, marks[1:], strict=False)]
    return Window(
        steps=(len(marks) - 1) * block,
        seconds=clock.seconds(marks[0], marks[-1]),
        block_seconds=blocks,
        wall_seconds=wall_s,
    )


def time_steps(
    step: Callable[[], object], clock, steps: int = SHORT_STEPS, max_s: float | None = None
) -> list[float]:
    """The time of each of `steps` consecutive steps. With `max_s` the measurement keeps only
    the steps that ended within `max_s` of its start (the cool-start limit of METHODS 9.2)."""
    marks = [clock.mark()]
    for _ in range(steps):
        step()
        marks.append(clock.mark())
        if max_s is not None and len(marks) > 2 and clock.seconds(marks[0], marks[-2]) >= max_s:
            break
    clock.sync()
    times = [clock.seconds(a, b) for a, b in zip(marks, marks[1:], strict=False)]
    if max_s is None:
        return times
    kept, total = [], 0.0
    for t in times:
        total += t
        if total > max_s:
            break
        kept.append(t)
    return kept


def time_phases(phased_step: Callable[[Callable[[str], None]], object], clock, steps: int):
    """Per-phase times of `steps` steps. The step calls `tick(name)` at the end of each phase;
    a phase runs from the previous tick, or the step's start, to its own."""
    rows: list[list[tuple[str, object]]] = []
    for _ in range(steps):
        marks: list[tuple[str, object]] = [("", clock.mark())]
        phased_step(lambda name, marks=marks: marks.append((name, clock.mark())))
        rows.append(marks)
    clock.sync()
    phases: dict[str, list[float]] = {}
    for marks in rows:
        for (_, a), (name, b) in zip(marks, marks[1:], strict=False):
            phases.setdefault(name, []).append(clock.seconds(a, b))
    return phases


@dataclass
class ProfiledEvent:
    """What the attribution needs from one profiler event."""

    id: int
    name: str
    thread: int
    sequence_nr: int
    fwd_thread: int
    own_s: float  # time of the work this event itself launched, its children's excluded
    children: list[ProfiledEvent] = field(default_factory=list)


def subtree(event: ProfiledEvent) -> Iterable[ProfiledEvent]:
    yield event
    for child in event.children:
        yield from subtree(child)


def attention_time(events: list[ProfiledEvent]) -> tuple[float, float]:
    """(attention time, total time) of a profiled stretch. Attention is the work launched
    inside the forward range labelled ATTENTION_LABEL and by the backward nodes that autograd
    links to the operations of that range by thread and sequence number."""
    forward = {e.id: e for root in events if root.name == ATTENTION_LABEL for e in subtree(root)}
    linked = {(e.thread, e.sequence_nr) for e in forward.values() if e.sequence_nr >= 0}
    backward = {
        e.id: e
        for root in events
        if root.name.startswith(BACKWARD_NODE) and (root.fwd_thread, root.sequence_nr) in linked
        for e in subtree(root)
    }
    attention = sum(e.own_s for e in (forward | backward).values())
    return attention, sum(e.own_s for e in events)


def from_profiler(function_events, own_s: Callable[[object], float]) -> list[ProfiledEvent]:
    """Flattens the profiler's events; `children` keeps the tree for `subtree`. Events are
    keyed by object, not by `id`: on CUDA, kernel and runtime events carry correlation ids
    that can equal an operator's."""
    made: dict[int, ProfiledEvent] = {}
    for fe in function_events:
        made[id(fe)] = ProfiledEvent(
            id=id(fe),
            name=fe.name,
            thread=fe.thread,
            sequence_nr=fe.sequence_nr,
            fwd_thread=fe.fwd_thread if fe.fwd_thread is not None else -1,
            own_s=own_s(fe),
        )
    for fe in function_events:
        made[id(fe)].children = [made[id(c)] for c in fe.cpu_children if id(c) in made]
    return list(made.values())


def kernel_seconds(fe) -> float:
    """GPU time of the kernels an event launched itself (the profiler's microseconds)."""
    return sum(k.duration for k in fe.kernels) / 1e6


def cpu_self_seconds(fe) -> float:
    return fe.self_cpu_time_total / 1e6


def profile_attention(step: Callable[[], object], steps: int, device: torch.device) -> dict:
    """Attention's share of the GPU time of `steps` steps (METHODS 9.2). On a CPU the share is
    of host time, which only tests read."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        for _ in range(steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    own = kernel_seconds if device.type == "cuda" else cpu_self_seconds
    attention, total = attention_time(from_profiler(prof.events(), own))
    return {
        "profiled_steps": steps,
        "attention_s_per_step": attention / steps,
        "kernel_s_per_step": total / steps,
        "attention_share": attention / total if total > 0 else None,
    }


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None
