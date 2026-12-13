"""RQ5's estimate and re-projections (docs/RQ5-NEW-ARMS.md, section 7)."""

import csv
import json
from pathlib import Path

import pytest

from seqrec.analysis import rq5_budget
from seqrec.analysis.rq5_budget import Inputs, comparator_hours, estimate, project
from seqrec.cli import main as cli_main
from seqrec.data.registry import FIRST_VOLUME_EXPORTS

REPO = Path(__file__).resolve().parents[1]
G = 0.9525  # USD per GPU hour at the listed price of 0.89


def overview() -> list[dict]:
    with (REPO / FIRST_VOLUME_EXPORTS / "overview.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_the_comparators_hours_are_those_of_section_7():
    base = comparator_hours(overview())
    assert base == pytest.approx({"ml-1m": 0.710, "video-games": 1.676, "steam": 7.418})


def test_the_estimate_before_any_run_is_the_table_of_section_7():
    base = comparator_hours(overview())
    both = estimate(base, ("ml-1m", "video-games"))
    assert [round(h, 1) for h, _ in both.values()] == [8.2, 12.9, 22.1]
    assert [round(usd, 1) for _, usd in both.values()] == [7.8, 12.3, 21.0]
    # The worst case of the first row, 22.0968 GPU hours and 21.0472 USD; the cap of 25.25
    # USD is this plus two months of the volume, rounded to the cent (D089).
    assert both["worst"] == pytest.approx((22.0968, 21.0472), abs=5e-5)
    assert round(both["worst"][1] + 2 * rq5_budget.VOLUME_GB * 0.07, 2) == 25.25
    steam = estimate(base, ("steam",))
    assert [round(h, 1) for h, _ in steam.values()] == [23.3, 38.1, 66.4]
    assert [round(usd, 1) for _, usd in steam.values()] == [22.1, 36.3, 63.2]


def timing(dataset, arm, tag, seconds, batch="rq5-pilot") -> dict:
    """A finished pilot run whose epoch time is `seconds`: 0.8 of it training, 0.2
    validation, and no checkpoint time."""
    return {
        "batch": batch, "dataset": dataset, "arm": arm, "tag": tag, "status": "trained",
        "run_id": f"{arm}-{dataset}-loo-s0-{tag}", "epochs": 3, "checkpoint_s": 0.0,
        "epoch_train_s_median": 0.8 * seconds, "epoch_eval_s_median": 0.2 * seconds,
        "gpu_hours": 0.001, "reads_final": 0, "reads_anchor": 0,
    }  # fmt: skip


# Epoch seconds at (time-small, time-large): A6's ratios to A2 are 2 and 1.5, A7's 1.5 and 2,
# so r = 1.75 and r' = 2 for both arms on every dataset.
SECONDS = {"sasrec-ce": (1.0, 2.0), "hstu": (2.0, 3.0), "esasrec": (1.5, 4.0)}


def pilot(datasets=("ml-1m", "video-games", "steam")) -> list[dict]:
    return [
        timing(d, arm, tag, s)
        for d in datasets
        for arm, sizes in SECONDS.items()
        for tag, s in zip(("time-small", "time-large"), sizes, strict=True)
    ]


def inputs(batches, cap=25.25, best=(), **more) -> Inputs:
    fields = {"charges": 1.0, "price": 0.89, "storage_price": 0.07, "given_up": ("steam",)}
    fields |= more
    return Inputs(list(batches), list(best), overview(), cap=cap, **fields)


def test_after_the_pilot_each_dataset_counts_its_ratios_times_a2s_hours():
    p = project(inputs(pilot(), cap=100.0))
    assert p["counts"]["ml-1m"] == pytest.approx((3.5 * 0.710, 1.5 * 4.0 * 0.710))
    assert p["counts"]["video-games"] == pytest.approx((3.5 * 1.676, 1.5 * 4.0 * 1.676))
    assert "steam" not in p["counts"]  # given up before
    allowance = 0.5 + 0.5 + 0.5  # two datasets' test reads and the anchors
    assert (p["g"], p["volume"], p["allowance"]) == pytest.approx((G, 2.10, allowance))
    central = 1.0 + G * (3.5 * (0.710 + 1.676) + allowance) + 2.10
    worst = 1.0 + 1.1 * G * (6.0 * (0.710 + 1.676) + allowance) + 2 * 2.10
    assert (p["central"], p["worst"]) == pytest.approx((central, worst))
    assert (p["given_up"], p["kept"]) == ([], ["ml-1m", "video-games"])


def test_the_rule_gives_up_datasets_from_the_end_of_the_order():
    """With 5 USD charged so far, at the cap of 25.25 USD these ratios give up Video_Games
    (worst about 25.77 USD) and keep MovieLens-1M; with Steam not given up before, Steam goes
    first."""
    p = project(inputs(pilot(), charges=5.0))
    assert (p["given_up"], p["kept"], p["within"]) == (["video-games"], ["ml-1m"], True)
    worst = 5.0 + 1.1 * G * (6.0 * 0.710 + 0.5 + 0.5) + 2 * 2.10
    assert p["worst"] == pytest.approx(worst)
    p = project(inputs(pilot(), charges=5.0, given_up=()))
    assert (p["given_up"], p["kept"]) == (["steam", "video-games"], ["ml-1m"])
    p = project(inputs(pilot(), charges=5.0, given_up=(), cap=60.0))
    assert (p["given_up"], p["kept"]) == (["steam"], ["ml-1m", "video-games"])


def tuning_batch(dataset, hours: dict) -> tuple[list[dict], list[dict]]:
    """A tuning batch whose best trials took `hours` GPU hours, with the shares of truncated
    trials given beside them, and its tuning_best rows."""
    rows, best = [], []
    for arm, (g, share) in hours.items():
        run = timing(dataset, arm, "t03", 1.0, batch=f"rq5-tune-{dataset}") | {"gpu_hours": g}
        rows.append(run)
        best.append({
            "batch": f"rq5-tune-{dataset}", "dataset": dataset, "arm": arm,
            "best_run_id": run["run_id"], "truncated_share": share,
            "best_params": json.dumps({"dim": 64}),
        })  # fmt: skip
    return rows, best


def test_a_tuned_dataset_counts_its_best_trials_for_every_seed():
    """n = 10 on MovieLens-1M; A7's share of 0.25 doubles its limits, so e = 2, and A6's
    share of 0.2 does not, so e = 1.5. The anchors have run."""
    rows, best = tuning_batch("ml-1m", {"hstu": (0.03, "0.2"), "esasrec": (0.02, "0.25")})
    anchors = [
        timing("ml-1m", arm, "", 1.0, batch="rq5-anchor") | {"reads_anchor": 1}
        for arm in ("hstu", "esasrec")
    ]
    p = project(inputs(pilot() + rows + anchors, best=best, cap=100.0))
    assert p["stages"] == {"ml-1m": "tuned", "video-games": "untuned"}
    assert p["counts"]["ml-1m"] == pytest.approx((10 * 0.05, 10 * (1.5 * 0.03 + 2 * 0.02)))
    assert p["allowance"] == pytest.approx(1.0) and p["anchors_done"]


def test_a_dataset_whose_final_runs_have_started_is_never_given_up():
    """Its runs are paid for, and only its test reads' allowance is left."""
    final = [
        timing("ml-1m", arm, "", 1.0, batch="rq5-final-ml-1m") | {"seed": s}
        for arm in ("hstu", "esasrec")
        for s in range(1, 11)
    ]
    p = project(inputs(pilot() + final, cap=1.0))
    assert p["stages"]["ml-1m"] == "reading" and p["counts"]["ml-1m"] == (0.0, 0.0)
    assert (p["given_up"], p["kept"], p["within"]) == (["video-games"], ["ml-1m"], False)
    read = [r | {"status": "tested", "reads_final": 1} for r in final]
    p = project(inputs(pilot() + read, cap=100.0))
    assert p["stages"]["ml-1m"] == "done"
    assert p["allowance"] == pytest.approx(0.5 + 0.5)  # Video_Games' reads and the anchors


def test_the_price_read_scales_the_cost_of_a_gpu_hour():
    p = project(inputs(pilot(), price=0.89 * 1.2, cap=100.0))
    assert p["g"] == pytest.approx(G * 1.2)


def test_a_pilot_without_a_finished_timing_run_stops_the_projection():
    rows = [r for r in pilot() if (r["dataset"], r["arm"], r["tag"]) != (
        "video-games", "sasrec-ce", "time-large")]  # fmt: skip
    with pytest.raises(ValueError, match="lacks finished timing runs on video-games"):
        project(inputs(rows))


def test_the_command_prints_the_projection_and_fails_when_nothing_is_left_to_give_up(
    tmp_path, capsys
):
    """The command reads the batch files the export writes, typed as `read_batch_files`
    gives them, and exits 1 when the worst case stays above the cap."""
    runs = tmp_path / "runs"
    runs.mkdir()
    fields = (REPO / FIRST_VOLUME_EXPORTS / "m2-pilot.csv").open().readline().strip().split(",")
    with (runs / "rq5-pilot.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        for r in pilot(("ml-1m", "video-games")):
            writer.writerow(
                {k: v for k, v in r.items() if k in fields}
                | {"split": "loo", "seed": 0, "phase": "tune", "shuffle": "none", "failures": 0,
                   "reads_completed": 0, "params": "{}"}
            )  # fmt: skip
    common = ["rq5-project", "--runs-dir", str(runs), "--charges", "5.0", "--price", "0.89",
              "--storage-price", "0.07", "--given-up", "steam"]  # fmt: skip
    assert cli_main([*common, "--cap", "25.25"]) == 0
    out = capsys.readouterr().out
    assert "given up by the rule now: video-games; kept: ml-1m" in out
    assert cli_main([*common, "--cap", "5"]) == 1
    assert "nothing left to give up" in capsys.readouterr().out


def test_the_order_is_that_of_section_4():
    assert rq5_budget.ORDER == ("ml-1m", "video-games", "steam")
