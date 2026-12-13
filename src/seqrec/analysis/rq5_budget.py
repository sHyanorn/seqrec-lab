"""RQ5's cost: the estimate before any run and the re-projections (docs/RQ5-NEW-ARMS.md,
section 7).

A re-projection is made after the pilot, before each dataset's tuning batch and before each
dataset's final batch. It adds to the charges so far, C, what is left in GPU hours at
g = 0.9525 p USD per GPU hour (p the RTX 4090 Secure Cloud price over 0.89) and one month of
the 30 GB volume, V (two months in the worst case):

- a dataset not yet tuned: H = sum over the new arms of r B in the central case and 1.5 times
  the same sum with r' in the worst, B being A2's GPU hours on the dataset (tuning plus its
  leave-one-out final runs without shuffling) and r and r' the mean and the larger of the
  two timing sizes' ratios of the arm's epoch time to A2's in the pilot;
- a dataset tuned whose final runs have not started: n times the sum of the GPU hours of each
  arm's best trial, G, in the central case, and of e G in the worst, e = 1.5, or 2 for an arm
  whose limits are doubled;
- an allowance A: 0.5 GPU hours for each dataset whose test reads are still to come and 0.5
  more while the anchors have not run.

Central USD = C + g (counts + A) + V; worst USD = C + 1.1 g (worst counts + A) + 2V. When the
worst figure is above the cap, datasets whose final runs have not started are given up from
the end of the order until it is not.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from seqrec.analysis.budget import LISTED_PRICE, TIMING_SIZES, USD_PER_GPU_HOUR, epoch_time
from seqrec.data.registry import FIRST_VOLUME_EXPORTS, RQ5_ARMS, RQ5_SEEDS
from seqrec.runner.final_plan import DOUBLING_SHARE

ORDER = tuple(RQ5_SEEDS)  # MovieLens-1M, Video_Games, Steam (section 4)
COMPARATOR = "sasrec-ce"  # A2
VOLUME_GB = 30
FACTORS = {"low": 1.5, "central": 2.5, "worst": 4.0}  # the estimate before any run
ALLOWANCE = 0.5  # GPU hours per dataset whose test reads are to come, and for the anchors
WORST_EPOCHS = 1.5  # a ratio of epoch times says nothing of the number of epochs
LOSSES = 1.1  # failed runs and lost Pods


def comparator_hours(overview: list[dict]) -> dict[str, float]:
    """B per dataset: A2's GPU hours in its tuning batch (20 trials) and in its leave-one-out
    final runs without shuffling, as the first volume's overview.csv groups them."""
    out = {}
    for d in ORDER:
        found = [
            float(r["gpu_hours"]) for r in overview
            if r["arm"] == COMPARATOR and r["dataset"] == d
            and (r["batch"], r["split"], r["shuffle"]) in
            ((f"m3-tune-{d}", "loo", "none"), (f"m3-final-{d}", "loo", "none"))
        ]  # fmt: skip
        if len(found) != 2:
            raise ValueError(f"the overview has {len(found)} of A2's two batches on {d}")
        out[d] = sum(found)
    return out


def estimate(base: dict[str, float], datasets) -> dict[str, tuple[float, float]]:
    """GPU hours and USD of the estimate before any run (section 7) for `datasets`, without
    the volume: 2 f B summed over them, plus 1.0 GPU hour, and in the worst case 10% more."""
    total = sum(base[d] for d in datasets)
    out = {}
    for case, f in FACTORS.items():
        hours = 2 * f * total + 1.0
        hours *= LOSSES if case == "worst" else 1.0
        out[case] = (hours, hours * USD_PER_GPU_HOUR)
    return out


def pilot_ratios(pilot: list[dict], dataset: str) -> dict[str, tuple[float, float]]:
    """(r, r') of each new arm on `dataset` from the pilot's timing runs."""
    times = {
        (r["arm"], r["tag"]): epoch_time(r) for r in pilot
        if r["dataset"] == dataset and r["tag"] in TIMING_SIZES
        and r["status"] in ("trained", "tested")
    }  # fmt: skip
    need = [(a, s) for a in (*RQ5_ARMS, COMPARATOR) for s in TIMING_SIZES]
    if missing := [" ".join(k) for k in need if k not in times]:
        raise ValueError(f"the pilot lacks finished timing runs on {dataset}: {', '.join(missing)}")
    out = {}
    for arm in RQ5_ARMS:
        ratios = [times[arm, s] / times[COMPARATOR, s] for s in TIMING_SIZES]
        out[arm] = (sum(ratios) / len(ratios), max(ratios))
    return out


@dataclass(frozen=True)
class Inputs:
    """What a re-projection reads: the batch files of the volume in use, tuning_best.csv, the
    first volume's overview, and the charges and prices read just before."""

    batches: list[dict]  # rows of every batch file of the volume in use
    best: list[dict]  # rows of its tuning_best.csv
    overview: list[dict]  # the first volume's overview.csv
    charges: float  # C, USD, Pods and volume of this part so far
    price: float  # USD per hour, RTX 4090 Secure Cloud
    storage_price: float  # USD per GB and month
    cap: float  # USD
    given_up: tuple[str, ...] = ()  # datasets given up by earlier amendments


def _rows(inputs: Inputs, batch: str) -> list[dict]:
    return [r for r in inputs.batches if r["batch"] == batch]


def _stage(inputs: Inputs, dataset: str) -> str:
    """'untuned', 'tuned' (final runs not started), 'reading' (test reads to come) or 'done'."""
    final = _rows(inputs, f"rq5-final-{dataset}")
    if final:
        unread = [r for r in final if r["status"] == "trained" and not r["reads_final"]]
        return "reading" if unread else "done"
    return "tuned" if _rows(inputs, f"rq5-tune-{dataset}") else "untuned"


def _tuned_hours(inputs: Inputs, dataset: str) -> tuple[float, float]:
    """n sum G and n sum e G of a tuned dataset."""
    tuning = {r["run_id"]: r for r in _rows(inputs, f"rq5-tune-{dataset}")}
    central = worst = 0.0
    for arm in RQ5_ARMS:
        found = [
            r for r in inputs.best
            if (r["batch"], r["dataset"], r["arm"]) == (f"rq5-tune-{dataset}", dataset, arm)
        ]  # fmt: skip
        if len(found) != 1 or found[0]["best_run_id"] in ("", None):
            raise ValueError(f"{arm} on {dataset}: no best trial in rq5-tune-{dataset}")
        g = float(tuning[found[0]["best_run_id"]]["gpu_hours"])
        e = 2.0 if float(found[0]["truncated_share"]) > DOUBLING_SHARE else WORST_EPOCHS
        central += RQ5_SEEDS[dataset] * g
        worst += RQ5_SEEDS[dataset] * e * g
    return central, worst


def project(inputs: Inputs) -> dict:
    """The re-projection, with the datasets that the rule gives up."""
    if inputs.price <= 0 or inputs.storage_price < 0 or inputs.charges < 0:
        raise ValueError("prices must be positive and charges not negative")
    base = comparator_hours(inputs.overview)
    pilot = _rows(inputs, "rq5-pilot")
    anchors = _rows(inputs, "rq5-anchor")
    anchors_done = {r["arm"] for r in anchors if r["reads_anchor"]} >= set(RQ5_ARMS)
    g = USD_PER_GPU_HOUR * inputs.price / LISTED_PRICE
    volume = VOLUME_GB * inputs.storage_price
    stages = {d: _stage(inputs, d) for d in ORDER if d not in inputs.given_up}
    counts = {}
    for d, stage in stages.items():
        if stage == "untuned":
            ratios = pilot_ratios(pilot, d)
            counts[d] = (
                sum(r for r, _ in ratios.values()) * base[d],
                WORST_EPOCHS * sum(r_max for _, r_max in ratios.values()) * base[d],
            )
        elif stage == "tuned":
            counts[d] = _tuned_hours(inputs, d)
        else:
            counts[d] = (0.0, 0.0)

    def figures(kept: list[str]) -> tuple[float, float, float]:
        allowance = ALLOWANCE * sum(stages[d] != "done" for d in kept)
        allowance += 0.0 if anchors_done else ALLOWANCE
        central = sum(counts[d][0] for d in kept) + allowance
        worst = sum(counts[d][1] for d in kept) + allowance
        return (
            allowance,
            inputs.charges + g * central + volume,
            inputs.charges + LOSSES * g * worst + 2 * volume,
        )

    kept = list(stages)
    given_up = []
    allowance, central, worst = figures(kept)
    while worst > inputs.cap:
        open_ = [d for d in reversed(kept) if stages[d] in ("untuned", "tuned")]
        if not open_:
            break
        given_up.append(open_[0])
        kept.remove(open_[0])
        allowance, central, worst = figures(kept)
    return {
        "g": g, "volume": volume, "allowance": allowance, "anchors_done": anchors_done,
        "stages": stages, "counts": counts, "base": base,
        "central": central, "worst": worst, "kept": kept, "given_up": given_up,
        "within": worst <= inputs.cap,
    }  # fmt: skip


def read_inputs(
    runs_dir: Path, charges: float, price: float, storage_price: float, cap: float,
    given_up: tuple[str, ...] = (), overview: Path | None = None,
) -> Inputs:  # fmt: skip
    """The batch files of RQ5 in `runs_dir` (results/runs), with every column, and its
    tuning_best.csv."""
    batches = []
    for path in sorted(runs_dir.glob("rq5-*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                batches.append(r | {k: int(r[k] or 0) for k in ("reads_final", "reads_anchor")})
    best = []
    if (runs_dir / "tuning_best.csv").exists():
        with (runs_dir / "tuning_best.csv").open(encoding="utf-8", newline="") as f:
            best = list(csv.DictReader(f))
    overview = overview or Path(FIRST_VOLUME_EXPORTS) / "overview.csv"
    with overview.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return Inputs(batches, best, rows, charges, price, storage_price, cap, tuple(given_up))


def report(inputs: Inputs) -> str:
    """The re-projection as text."""
    p = project(inputs)
    lines = [
        f"charges so far {inputs.charges:.4f} USD; price {inputs.price} USD per hour, "
        f"g {p['g']:.4f} USD per GPU hour; volume {p['volume']:.2f} USD per month",
        f"given up before: {', '.join(inputs.given_up) or 'none'}; "
        f"anchors {'read' if p['anchors_done'] else 'to come'}",
    ]
    for d, (central, worst) in p["counts"].items():
        lines.append(f"{d}: {p['stages'][d]}, {central:.3f} GPU hours, worst {worst:.3f}")
    lines += [
        f"allowance {p['allowance']:.1f} GPU hours",
        f"central {p['central']:.4f} USD, worst {p['worst']:.4f} USD, cap {inputs.cap} USD",
        f"given up by the rule now: {', '.join(p['given_up']) or 'none'}; "
        f"kept: {', '.join(p['kept']) or 'none'}",
    ]
    if not p["within"]:
        lines.append("worst case above the cap with nothing left to give up")
    return "\n".join(lines)
