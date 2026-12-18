"""RQ4's large catalogue, Toys_and_Games (D085, docs/RQ4-LARGE.md): its data, plan, runs and
test reads, and that its runs stay out of the RQ1 and RQ2 analysis."""

import csv
import gzip
import json
from pathlib import Path

import pytest
from conftest import random_frame

import seqrec.models  # noqa: F401  registers the arms
from seqrec.analysis import bootstrap, confirm
from seqrec.cli import main as cli_main
from seqrec.data import prepare as prepare_mod
from seqrec.data.preprocess import build_log
from seqrec.data.registry import CORE_DATASETS, DATASETS, EXTENSION_ARMS
from seqrec.data.store import load_splits, log_path
from seqrec.eval import test_access
from seqrec.runner import batch as batch_mod
from seqrec.runner.batch import SeedCountRefused
from seqrec.runner.config import RunConfig, default_limits, load_plan
from seqrec.runner.final_plan import final_plan
from seqrec.runner.run import run_dir_of

TOYS = "toys-and-games"
TUNE, FINAL = f"rq4-tune-{TOYS}", f"rq4-final-{TOYS}"
QUIET = {"log": lambda _: None}
REPO = Path(__file__).resolve().parents[1]
FIRST_VOLUME = REPO / "results" / "volume-g2f1edjgjj"


def best(shares=None):
    """Rows of tuning_best.csv for the four studies of the extension."""
    rows = []
    for i, arm in enumerate(EXTENSION_ARMS):
        params = {
            "lr": 0.001, "dim": 64, "blocks": 1, "heads": 1, "dropout": 0.1 + i / 100,
            "weight_decay": 0.0, "shared_output": True,
        }  # fmt: skip
        if arm in ("sasrec-ss", "gsasrec"):
            params["negatives"] = 64
        if arm == "gsasrec":
            params["t"] = 0.75
        rows.append(
            {
                "batch": TUNE, "dataset": TOYS, "arm": arm, "trials": 10,
                "truncated_share": (shares or {}).get(arm, 0.0),
                "best_run_id": f"{arm}-{TOYS}-loo-s0-t03",
                "best_params": json.dumps(params, sort_keys=True),
            }
        )  # fmt: skip
    return rows


def write_plan(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# --- data ---------------------------------------------------------------------------------


def test_the_extension_is_prepared_only_when_named(monkeypatch):
    called = []
    monkeypatch.setattr(prepare_mod, "prepare", lambda names, *a: called.append(names))
    assert cli_main(["data", "prepare"]) == 0
    assert called == [list(CORE_DATASETS)] and TOYS not in CORE_DATASETS
    assert cli_main(["data", "prepare", "--datasets", TOYS]) == 0
    assert called[-1] == [TOYS]


def test_the_extension_is_prepared_without_a_temporal_split(tmp_path, monkeypatch):
    """D085: leave-one-out only; its sizes are compared with the official 5-core table."""
    raw = tmp_path / "data" / "raw" / TOYS / DATASETS[TOYS].filename
    raw.parent.mkdir(parents=True)
    rows = [(u, (u + j) % 10, 1_000_000 + 3600 * (u + j)) for u in range(1, 13) for j in range(8)]
    with gzip.open(raw, "wt", encoding="utf-8") as f:
        f.write("user_id,parent_asin,rating,timestamp\n")
        f.writelines(f"U{u},B{i},5.0,{t * 1000}\n" for u, i, t in rows)

    def offline(spec, raw_dir, log):
        return {"dataset": spec.name, "url": spec.url, "file": spec.filename, "bytes": 1,
                "sha256": "test"}  # fmt: skip

    monkeypatch.setattr(prepare_mod, "download", offline)
    results = tmp_path / "results"
    prepare_mod.prepare([TOYS], tmp_path / "data", results, **QUIET)
    with (results / "stats.csv").open(encoding="utf-8") as f:
        assert [(r["dataset"], r["split"]) for r in csv.DictReader(f)] == [
            (TOYS, "log"), (TOYS, "loo")
        ]  # fmt: skip
    with (results / "published_comparison.csv").open(encoding="utf-8") as f:
        published = {r["quantity"]: r["published"] for r in csv.DictReader(f)}
    assert published == {"users": "432300", "items": "162000", "interactions": "3900000"}


# --- runs and plans -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"split": "gts"},
        {"shuffle": "train_eval"},
        {"arm": "bert4rec"},
        {"arm": "transition"},
        {"phase": "anchor"},
    ],
    ids=lambda c: "-".join(map(str, c.values())),
)
def test_a_run_outside_the_registration_is_refused(change):
    base = {"batch": FINAL, "dataset": TOYS, "split": "loo", "arm": "gsasrec", "seed": 1,
            "phase": "final"}  # fmt: skip
    for arm in EXTENSION_ARMS:
        for phase in ("tune", "final"):
            RunConfig(**base | {"arm": arm, "phase": phase})
    with pytest.raises(ValueError, match="RQ4's large catalogue"):
        RunConfig(**base | change)


def test_the_final_plan_is_a1_to_a4_with_seeds_1_to_5_in_seed_rounds(tmp_path):
    rows = best(shares={"sasrec-ss": 0.3})
    plan = load_plan(write_plan(tmp_path / f"{FINAL}.toml", final_plan(rows, TOYS, TUNE, 5, FINAL)))
    keys = [(r.arm, r.split, r.shuffle, r.seed) for r in plan.runs]
    expected = {(a, "loo", "none", s) for a in EXTENSION_ARMS for s in range(1, 6)}
    assert len(keys) == 20 and set(keys) == expected
    assert {(r.batch, r.dataset, r.phase, r.tag) for r in plan.runs} == {(FINAL, TOYS, "final", "")}
    rounds = [plan.runs[i : i + 4] for i in range(0, 20, 4)]
    assert [{r.seed for r in rnd} for rnd in rounds] == [{s} for s in range(1, 6)]
    assert len({tuple(r.arm for r in rnd) for rnd in rounds}) > 1  # not one fixed order
    for r in plan.runs:
        study = next(row for row in rows if row["arm"] == r.arm)
        assert r.params == json.loads(study["best_params"])
        epochs, patience = default_limits(r.arm)
        doubled = r.arm == "sasrec-ss"
        assert (r.max_epochs, r.patience) == (epochs * (1 + doubled), patience * (1 + doubled))


@pytest.mark.parametrize("seeds", [6, 10])
def test_the_final_plan_has_five_fixed_seeds(seeds):
    with pytest.raises(ValueError, match="fixed seeds 1 to 5"):
        final_plan(best(), TOYS, TUNE, seeds, FINAL)


def test_the_tuning_and_pilot_plans_follow_the_registration():
    """docs/RQ4-LARGE.md 3.1 and 3.2: 10 trials for each of A1 to A4 with the arm's limits;
    the pilot repeats the M2 pilot's Video_Games timing runs of A1 to A4 on Toys_and_Games."""
    from dataclasses import replace

    from seqrec.runner.tune import load_tuning_plan

    plans = REPO / "configs" / "plans"
    batch, warmup_s, studies = load_tuning_plan(plans / f"{TUNE}.toml")
    assert (batch, warmup_s) == (TUNE, 180)
    assert [s.arm for s in studies] == list(EXTENSION_ARMS)
    assert {(s.dataset, s.trials, s.sampler_seed) for s in studies} == {(TOYS, 10, 0)}
    for s in studies:
        cfg = s.config(0, {})
        assert (cfg.max_epochs, cfg.patience) == default_limits(s.arm)
        assert (cfg.start_limit, cfg.guard_hours, cfg.max_len) == (300, 8.0, None)
    pilot = load_plan(plans / f"rq4-pilot-{TOYS}.toml")
    m2 = load_plan(plans / "m2-pilot.toml").runs
    timing = [r for r in m2 if r.dataset == "video-games" and r.arm in EXTENSION_ARMS
              and r.tag.startswith("time-")]  # fmt: skip
    assert len(timing) == 8
    assert pilot.runs == [replace(r, batch=pilot.batch, dataset=TOYS) for r in timing]


# --- the check before a test read ---------------------------------------------------------


def _trained(runs: Path, plan: Path) -> None:
    for cfg in load_plan(plan).runs:
        run_dir = run_dir_of(cfg, runs)
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = {"status": "trained", "validation": {"ndcg@10": 0.1}}
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


@pytest.fixture
def toys_volume(tmp_path, monkeypatch):
    data = tmp_path / "data"
    build_log(random_frame()).save(log_path(data, TOYS))
    load_splits.cache_clear()
    tested = []
    monkeypatch.setattr(batch_mod, "_test", lambda cfg, *args: tested.append(cfg.run_id) or True)
    committed = tmp_path / "committed"
    committed.mkdir()
    yield tmp_path / "runs", data, committed, tested
    load_splits.cache_clear()


def _final_text(seeds: dict[str, list[int]]) -> str:
    text = f'batch = "{FINAL}"\n[defaults]\ndataset = "{TOYS}"\nsplit = "loo"\nphase = "final"\n'
    return text + "".join(f'[[runs]]\narm = "{a}"\nseeds = {s}\n' for a, s in seeds.items())


FIVE = dict.fromkeys(EXTENSION_ARMS, [1, 2, 3, 4, 5])


def test_a_final_plan_with_seeds_1_to_5_is_read_without_a_seed_record(toys_volume):
    runs, data, committed, tested = toys_volume
    plan = write_plan(runs.parent / "plan.toml", _final_text(FIVE))
    _trained(runs, plan)
    assert batch_mod.test_batch(plan, runs, data, None, committed=committed, **QUIET) == []
    assert len(tested) == 20


def test_a_plan_with_a_mostpop_run_is_refused_before_any_training_or_read(toys_volume):
    """MostPop passes the run configuration only as the start rule's reference (D035)."""
    runs, data, committed, tested = toys_volume
    plan = write_plan(runs.parent / "plan.toml", _final_text(FIVE | {"mostpop": [0]}))
    with pytest.raises(ValueError, match="A1 to A4 only"):
        batch_mod.run_batch(plan, runs, data, None, **QUIET)
    with pytest.raises(ValueError, match="A1 to A4 only"):
        batch_mod.test_batch(plan, runs, data, None, committed=committed, **QUIET)
    assert tested == [] and not runs.exists()


@pytest.mark.parametrize("seeds", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6]])
def test_a_final_plan_with_other_seeds_is_refused_before_any_read(toys_volume, seeds):
    runs, data, committed, tested = toys_volume
    plan = write_plan(runs.parent / "plan.toml", _final_text(FIVE | {"gsasrec": seeds}))
    _trained(runs, plan)
    with pytest.raises(SeedCountRefused, match="fixed seeds 1 to 5"):
        batch_mod.test_batch(plan, runs, data, None, committed=committed, **QUIET)
    assert tested == []


# --- end to end on CPU, and the analysis ---------------------------------------------------


@pytest.fixture(scope="module")
def trained_and_read(tmp_path_factory):
    """Final plan, training, one test read per run and export, through the CLI, with the
    real arms at one epoch on a small log saved as Toys_and_Games."""
    root = tmp_path_factory.mktemp("toys")
    data, runs, committed, out = (root / n for n in ("data", "runs", "committed", "out"))
    committed.mkdir()
    build_log(random_frame()).save(log_path(data, TOYS))
    load_splits.cache_clear()
    rows = root / "tuning_best.csv"
    with rows.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(best()[0]))
        writer.writeheader()
        writer.writerows(best())
    plan = root / f"{FINAL}.toml"
    args = ["final-plan", str(rows), "--tuning-batch", TUNE, "--dataset", TOYS, "--seeds", "5"]
    assert cli_main([*args, "--out", str(plan)]) == 0
    text = plan.read_text(encoding="utf-8")
    plan.write_text(text.replace('phase = "final"\n', 'phase = "final"\nmax_epochs = 1\n', 1),
                    encoding="utf-8")  # fmt: skip
    common = [str(plan), "--runs-dir", str(runs), "--data-dir", str(data), "--device", "cpu"]
    assert cli_main(["run", *common]) == 0
    assert cli_main(["test", *common, "--earlier-exports", "--committed", str(committed)]) == 0
    assert cli_main(["export", "--runs-dir", str(runs), "--out-dir", str(out),
                     "--earlier-exports"]) == 0  # fmt: skip
    load_splits.cache_clear()
    return runs, out


def test_the_extension_passes_plan_run_test_read_and_export_on_cpu(trained_and_read):
    runs, out = trained_and_read
    with (out / f"{FINAL}.csv").open(encoding="utf-8", newline="") as f:
        exported = list(csv.DictReader(f))
    assert len(exported) == 20
    assert {(r["dataset"], r["split"], r["shuffle"], r["status"]) for r in exported} == {
        (TOYS, "loo", "none", "tested")
    }
    assert sorted((r["arm"], int(r["seed"])) for r in exported) == sorted(
        (a, s) for a in EXTENSION_ARMS for s in range(1, 6)
    )
    for run_dir in (runs / FINAL).iterdir():
        assert test_access.count_reads(run_dir / "test_access.jsonl") == {
            "final": 1, "anchor": 0, "completed": 1,
        }  # fmt: skip


def test_the_analysis_and_the_bootstrap_refuse_its_runs(trained_and_read, tmp_path):
    """D085: the extension enters no RQ1 or RQ2 family, nor the clock median that flags a run
    (METHODS 8), so a batch file of it stops `seqrec analyze` even beside the M3 files."""
    runs, out = trained_and_read
    m3 = [FIRST_VOLUME / f"m3-{p}-{d}.csv"
          for d in ("ml-1m", "video-games", "steam") for p in ("tune", "final")]  # fmt: skip
    with pytest.raises(ValueError, match="RQ4's large catalogue"):
        confirm.report([*m3, out / f"{FINAL}.csv"], tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="RQ4's large catalogue"):
        bootstrap.read_runs(runs / FINAL)


# --- the re-projection after the pilot (docs/RQ4-LARGE.md section 7) ----------------------


def _pilot(path: Path, small: float, large: float, drop: str = "") -> Path:
    """Toys_and_Games timing runs whose epoch parts are those of Video_Games' M2 pilot runs
    times `small` or `large`."""
    with (FIRST_VOLUME / "m2-pilot.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "video-games"
                and r["arm"] in EXTENSION_ARMS and r["tag"].startswith("time-")]  # fmt: skip
    out = []
    for r in rows:
        k = small if r["tag"] == "time-small" else large
        for column in ("epoch_train_s_median", "epoch_eval_s_median", "checkpoint_s"):
            r[column] = repr(float(r[column]) * k)
        if f"{r['arm']} {r['tag']}" != drop:
            out.append(r | {"dataset": TOYS})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return path


def test_the_pilot_re_projection_follows_the_registered_rule(tmp_path, capsys):
    """Video_Games' GPU hours per arm (`overview.csv`) at 10 trials and 5 seeds sum to
    3.455 + 1.665833 = 5.120833 h. With every epoch 2 times Video_Games' at the small size and
    3 times at the large one: central 2.5 * 5.120833 + 2.3, worst (1.5 * 3 * 5.120833 + 2.3)
    * 1.1; 0.9525 USD per GPU hour at the listed price, and one or two months of the 30 GB
    volume, 2.10 USD a month at the 0.07 USD per GB of section 7."""
    pilot = _pilot(tmp_path / "pilot.csv", 2.0, 3.0)
    args = ["extension-budget", str(pilot), "--storage-price", "0.07", "--cap", "93.73"]
    assert cli_main([*args, "--price", "0.89"]) == 0
    lines = capsys.readouterr().out.splitlines()
    central, worst = 2.5 * 5.120833 + 2.3, (4.5 * 5.120833 + 2.3) * 1.1
    assert lines[0] == f"central: {central:.1f} GPU hours, {central * 0.9525 + 2.10:.2f} USD"
    assert lines[1] == f"worst: {worst:.1f} GPU hours, {worst * 0.9525 + 4.20:.2f} USD"
    assert lines[2] == "cap 93.73 USD: within"
    doubled = cli_main([*args, "--price", "1.78"])
    assert doubled == 0 and f"{worst * 0.9525 * 2 + 4.20:.2f} USD" in capsys.readouterr().out


def test_the_volume_is_counted_at_the_storage_price_read_just_before(tmp_path, capsys):
    """D085 amendment of 2026-12-18: EU-RO-1 bills network volumes at 0.09 USD per GB and
    month, so 30 GB count 2.70 USD centrally and 5.40 in the worst case."""
    pilot = _pilot(tmp_path / "pilot.csv", 2.0, 3.0)
    args = ["extension-budget", str(pilot), "--price", "0.89", "--cap", "93.73"]
    assert cli_main([*args, "--storage-price", "0.09"]) == 0
    lines = capsys.readouterr().out.splitlines()
    central, worst = 2.5 * 5.120833 + 2.3, (4.5 * 5.120833 + 2.3) * 1.1
    assert lines[0] == f"central: {central:.1f} GPU hours, {central * 0.9525 + 2.70:.2f} USD"
    assert lines[1] == f"worst: {worst:.1f} GPU hours, {worst * 0.9525 + 5.40:.2f} USD"
    with pytest.raises(ValueError, match="must be positive"):
        cli_main([*args, "--storage-price", "0"])


def test_the_cap_in_force_is_the_owners_22_20_usd_and_never_above_the_registered_cap(
    tmp_path, capsys
):
    """D085 amendment of 2026-12-18: the re-projection stops the part above 22.20 USD unless
    a higher cap is given, and no cap above the registered 93.73 USD is accepted."""
    base = ["--price", "0.89", "--storage-price", "0.09"]
    slow = _pilot(tmp_path / "slow.csv", 2.0, 3.0)  # worst 31.95 USD
    assert cli_main(["extension-budget", str(slow), *base]) == 1
    assert capsys.readouterr().out.splitlines()[2] == "cap 22.20 USD: EXCEEDED, stop"
    fast = _pilot(tmp_path / "fast.csv", 1.0, 1.0)  # worst (1.5 * 5.120833 + 2.3) * 1.1 h
    assert cli_main(["extension-budget", str(fast), *base]) == 0
    worst = (1.5 * 5.120833 + 2.3) * 1.1 * 0.9525 + 5.40
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"worst: {(1.5 * 5.120833 + 2.3) * 1.1:.1f} GPU hours, {worst:.2f} USD",
        "cap 22.20 USD: within",
    ]
    for cap in ("93.74", "0"):
        with pytest.raises(ValueError, match="cap"):
            cli_main(["extension-budget", str(slow), *base, "--cap", cap])


def test_the_re_projection_stops_above_the_cap_or_without_a_pilot_run(tmp_path, capsys):
    base = ["--price", "0.89", "--storage-price", "0.09", "--cap", "93.73"]
    slow = _pilot(tmp_path / "p.csv", 5, 20)
    assert cli_main(["extension-budget", str(slow), *base]) == 1
    assert "EXCEEDED, stop" in capsys.readouterr().out
    lacking = _pilot(tmp_path / "q.csv", 2, 3, drop="gsasrec time-large")
    with pytest.raises(ValueError, match="lacks finished runs: gsasrec time-large"):
        cli_main(["extension-budget", str(lacking), *base])
    with pytest.raises(ValueError, match="must be positive"):
        cli_main(["extension-budget", str(slow), "--price", "0", *base[2:]])


def test_a_tuning_plan_with_another_arm_is_refused_when_loaded(tmp_path):
    """A study the registration does not allow fails before any trial or warm-up."""
    from seqrec.runner.tune import load_tuning_plan

    text = (REPO / "configs" / "plans" / f"{TUNE}.toml").read_text(encoding="utf-8")
    plan = write_plan(tmp_path / "t.toml", text + '\n[[studies]]\narm = "bert4rec"\n')
    with pytest.raises(ValueError, match="RQ4's large catalogue"):
        load_tuning_plan(plan)
