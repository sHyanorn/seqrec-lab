"""RQ3 sessions (METHODS 9.2, 9.4) with planted processes and NVML samples, plus the session
files of configs/rq3 against the rule that writes them."""

import json
import threading
import time
from pathlib import Path

import pytest

from seqrec.rq3 import grid, session
from seqrec.rq3.session import HARDWARE, SW_THERMAL, Session, SessionError, judge
from seqrec.rq3.workload import BACKENDS, Cell

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "rq3"
SMALL = 'model = "sasrec"\nn_items = 30\nlength = 8\ndim = 8\nprecision = "fp32"\n'


def write_config(tmp_path, regime="steady", rounds=5, conditions=(("c1", "a"), ("c1", "b"))):
    measure = "cool" if regime == "cool" else "window"
    text = f'[session]\nname = "t"\nregime = "{regime}"\nseed = 5\nrounds = {rounds}\n'
    for comparison, name in conditions:
        text += f'\n[[condition]]\ncomparison = "{comparison}"\nname = "{name}"\n'
        text += f'measure = "{measure}"\n{SMALL}'
    path = tmp_path / "session.toml"
    path.write_text(text, encoding="utf-8")
    return session.load_config(path)


class FakeSampler:
    def __init__(self, path, temps=None):
        self.path, self.temps = path, temps

    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        return {"temp_c": self.temps() if self.temps else 40.0}


class FakeRunner:
    """Each repeat takes 1 s of a fake clock and leaves 9 NVML samples in its window: 2,000
    MHz and no event, unless a sample is planted for its id."""

    def __init__(self, out: Path, planted=None, start=0.0, crash_after=None):
        self.out, self.planted, self.t = out, planted or {}, start
        self.crash_after, self.ids = crash_after, []

    def __call__(self, spec):
        if spec.get("kind") == "load":
            self.ids.append("load")
            return {"status": "ok"}
        if (
            self.crash_after is not None
            and len(self.ids) - self.ids.count("load") == self.crash_after
        ):
            raise RuntimeError("planted crash")
        self.ids.append(spec["id"])
        start, self.t = self.t, self.t + 1.0
        sample = {"sm_mhz": 2000, "reasons": 0, "temp_c": 60} | self.planted.get(spec["id"], {})
        with (self.out / "nvml.jsonl").open("a", encoding="utf-8") as f:
            for k in range(1, 10):
                f.write(json.dumps({"t": start + k / 10} | sample) + "\n")
        value = 0.01 + 0.001 * int(spec["id"].split("/r")[1][0]) + (spec["id"].endswith("a2")) * 0.1
        return {"status": "ok", "t_start": start, "t_end": start + 1.0, "step_s": value, "key": "k"}


def run(config, out, runner, pod="pod-1", **kw):
    return Session(
        config, out, runner=runner, sampler_factory=FakeSampler,
        machine_info=lambda: {"pod": pod}, **kw,
    ).run()  # fmt: skip


def csv_rows(path):
    import csv

    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_rounds_hold_each_condition_once_in_an_order_drawn_per_round(tmp_path):
    config = write_config(tmp_path, conditions=[("c1", x) for x in "abcd"] + [("c2", "e")])
    plan = session.draw_plan(config)
    assert [p["comparison"] for p in plan] == ["c1"] * 20 + ["c2"] * 5
    rounds = [
        [p["condition"] for p in plan if p["comparison"] == "c1" and p["round"] == r]
        for r in range(1, 6)
    ]
    assert all(sorted(r) == list("abcd") for r in rounds)
    assert len({tuple(r) for r in rounds}) > 1
    assert session.draw_plan(config) == plan  # the seed fixes the draw


def check_exclusion_rule():
    """A hardware event in one sample, or a median SM clock more than 5% from the session's,
    excludes a repeat; software thermal slowdown only in the cool-start regime."""

    def samples(sm=2000.0, reasons=0, n=5):
        return [{"t": k, "sm_mhz": sm, "reasons": reasons} for k in range(n)]

    assert judge(samples(), 2000.0, cool=False) == []
    assert judge(samples(2000 * 1.049), 2000.0, cool=False) == []
    assert judge(samples(2000 * 0.951), 2000.0, cool=False) == []
    assert judge(samples(2000 * 1.051), 2000.0, cool=False) == ["clock"]
    assert judge(samples(2000 * 0.949), 2000.0, cool=False) == ["clock"]
    for label, bit in HARDWARE.items():
        one = samples() + [{"t": 9, "sm_mhz": 2000, "reasons": bit}]
        assert judge(one, 2000.0, cool=False) == [label]
    assert judge(samples(reasons=SW_THERMAL), 2000.0, cool=False) == []
    assert judge(samples(reasons=SW_THERMAL), 2000.0, cool=True) == ["sw_thermal"]
    assert judge([], 2000.0, cool=False) == ["no samples"]


def test_the_exclusion_rule_of_methods_9_2():
    check_exclusion_rule()


def test_excluded_repeats_are_rerun_once_after_the_last_round(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    planted = {
        "c1/a/r2/a1": {"reasons": HARDWARE["hw_slowdown"]},
        "c1/b/r4/a1": {"sm_mhz": 2150},  # 7.5% above the session's median
    }
    runner = FakeRunner(out, planted)
    run(config, out, runner)
    assert runner.ids[0] == "load" and len(runner.ids) == 1 + 10 + 2
    assert set(runner.ids[-2:]) == {"c1/a/r2/a2", "c1/b/r4/a2"}
    conds = {r["condition"]: r for r in csv_rows(out / "conditions.csv")}
    assert conds["a"]["status"] == conds["b"]["status"] == "ok"
    a = [float(x) for x in conds["a"]["step_s"].split()]
    assert a == pytest.approx([0.011, 0.112, 0.013, 0.014, 0.015])  # round 2 from its rerun
    repeats = {r["id"]: r for r in csv_rows(out / "repeats.csv")}
    assert (
        repeats["c1/a/r2/a1"]["excluded"] == "hw_slowdown"
        and repeats["c1/a/r2/a1"]["counts"] == "False"
    )
    assert repeats["c1/b/r4/a1"]["excluded"] == "clock"
    assert repeats["c1/a/r2/a2"]["counts"] == "True"
    assert sum(r["counts"] == "True" for r in repeats.values()) == 10


def test_a_rerun_excluded_again_leaves_the_condition_not_tested(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    brake = {"reasons": HARDWARE["hw_power_brake"]}
    run(config, out, FakeRunner(out, {"c1/a/r3/a1": brake, "c1/a/r3/a2": brake}))
    conds = {r["condition"]: r for r in csv_rows(out / "conditions.csv")}
    assert (conds["a"]["status"], conds["a"]["step_s"]) == ("not tested", "")
    assert conds["b"]["status"] == "ok"


def test_the_regime_median_comes_from_first_attempts_only(tmp_path):
    results = [
        {"id": "x", "attempt": 1, "status": "ok", "t_start": 0, "t_end": 1},
        {"id": "y", "attempt": 1, "status": "ok", "t_start": 2, "t_end": 3},
        {"id": "z", "attempt": 2, "status": "ok", "t_start": 4, "t_end": 5},
    ]
    samples = [{"t": 0.5, "sm_mhz": 2000}, {"t": 2.5, "sm_mhz": 2100}, {"t": 4.5, "sm_mhz": 9000}]
    assert session.regime_median(results, samples) == 2050


def test_a_stopped_session_resumes_without_repeating_or_losing_a_repeat(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    first = FakeRunner(out, {"c1/b/r1/a1": {"reasons": HARDWARE["hw_thermal"]}}, crash_after=4)
    with pytest.raises(RuntimeError, match="planted crash"):
        run(config, out, first)
    second = FakeRunner(out, start=100.0)
    run(config, out, second)
    ids = [json.loads(line)["id"] for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(ids) == len(set(ids)) == 11
    assert first.ids[0] == second.ids[0] == "load"  # every job starts with the steady load
    assert second.ids[-1] == "c1/b/r1/a2"
    info = json.loads((out / "session.json").read_text())
    assert len(info["jobs"]) == 2


def test_a_session_refuses_another_pod_or_a_changed_file(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    run(config, out, FakeRunner(out))
    with pytest.raises(SessionError, match="two Pods"):
        run(config, out, FakeRunner(out, start=50.0), pod="pod-2")
    changed = dict(config, sha256="other")
    with pytest.raises(SessionError, match="changed"):
        run(changed, out, FakeRunner(out, start=60.0))


def test_an_unsupported_condition_is_not_run_again(tmp_path):
    config = write_config(tmp_path)
    out = tmp_path / "out"
    runner = FakeRunner(out)
    real_call = runner.__call__

    def call(spec):
        if spec.get("id", "").startswith("c1/b/"):
            runner.ids.append(spec["id"])
            return {"status": "unsupported", "error": "planted"}
        return real_call(spec)

    run(config, out, call)
    assert sum(i.startswith("c1/b/") for i in runner.ids) == 1
    conds = {r["condition"]: r["status"] for r in csv_rows(out / "conditions.csv")}
    assert conds == {"a": "ok", "b": "unsupported"}


class Script:
    """A fake clock and a temperature that follows it."""

    def __init__(self, temp_at):
        self.t, self.temp_at = 0.0, temp_at

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_the_idle_temperature_is_a_stable_minute_and_repeats_wait_for_it(tmp_path):
    script = Script(lambda t: 43.0 if t < 30 and int(t) % 2 else 40.0 + (t % 3) / 10)
    config = write_config(tmp_path, regime="cool")
    s = Session(config, tmp_path, now=script.now, sleep=script.sleep)
    sampler = FakeSampler(None, temps=lambda: script.temp_at(script.t))
    idle = s._idle(sampler)
    assert script.t >= 89 and idle == pytest.approx(40.1)
    script.t, script.temp_at = 0.0, lambda t: max(45.0, 60.0 - t)
    s._wait_cool(sampler, 40.0)
    assert script.t == pytest.approx(15.0)
    script.t, script.temp_at = 0.0, lambda t: 60.0
    with pytest.raises(SessionError, match="did not cool"):
        s._wait_cool(sampler, 40.0)


class LiveSampler(FakeSampler):
    """Writes planted samples at 10 Hz on the real monotonic clock."""

    def start(self):
        self.stop_event = threading.Event()

        def loop():
            with Path(self.path).open("a", encoding="utf-8") as f:
                while not self.stop_event.is_set():
                    f.write(
                        json.dumps({"t": time.monotonic(), "sm_mhz": 2000, "reasons": 0}) + "\n"
                    )
                    f.flush()
                    time.sleep(0.1)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()


@pytest.mark.slow
def test_a_session_runs_its_repeats_as_processes(tmp_path, monkeypatch):
    """The real path: one process per repeat on the CPU, its result read back."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = write_config(tmp_path, rounds=1, conditions=[("c", "a")])
    config["condition"][0]["measure"] = "short"
    out = tmp_path / "out"
    Session(config, out, sampler_factory=LiveSampler, machine_info=lambda: {"pod": ""}).run()
    repeats = csv_rows(out / "repeats.csv")
    assert [r["counts"] for r in repeats] == ["True"]
    assert all(int(r["samples"]) > 0 and float(r["step_s"]) > 0 for r in repeats)


def test_the_committed_session_files_are_the_rule_and_load():
    assert grid.write(CONFIGS, check=True) == []
    for name in grid.FILES:
        session.load_config(CONFIGS / name)


def test_the_grid_holds_every_level_of_methods_9_1_and_says_why():
    config = session.load_config(CONFIGS / "grid.toml")
    cells = [
        Cell.from_dict({k: v for k, v in c.items() if k not in session.CONDITION_KEYS})
        for c in config["condition"]
    ]
    seen = {
        "model": {c.model for c in cells},
        "n_items": {c.n_items for c in cells},
        "length": {c.length for c in cells},
        "dim": {c.dim for c in cells},
        "backend": {c.backend for c in cells},
        "mask": {c.mask for c in cells},
        "precision": {c.precision for c in cells},
        "compile": {c.compile for c in cells},
    }
    assert seen == {
        "model": {"sasrec", "bert4rec"},
        "n_items": set(grid.SIZES),
        "length": set(grid.LENGTHS),
        "dim": {64, 128},
        "backend": {"default", *BACKENDS},
        "mask": {"none", "padding"},
        "precision": {"fp32", "tf32", "bf16"},
        "compile": {False, True},
    }
    assert any("inference" in c["extras"] for c in config["condition"])
    assert all(c["reason"] for c in config["condition"]) and len(cells) == 116
    assert all(
        c.loss
        == ("chunked" if c.model == "sasrec" and c.n_items * c.length > 18_345 * 800 else "plain")
        or c.model == "bert4rec"
        for c in cells
    )


def test_the_decision_session_holds_the_comparisons_of_methods_9_3():
    config = session.load_config(CONFIGS / "h3.toml")
    comps = session.comparisons(config)
    assert len(comps) == 15 and config["session"]["rounds"] == 5
    assert "window_min_s" not in config["session"]
    h3a = {k: v for k, v in comps.items() if k.startswith("H3a")}
    shapes = {(c["n_items"], c["length"], c["dim"]) for v in h3a.values() for c in v}
    assert shapes == {(n, ln, d) for n in (3416, 25600) for ln in (50, 100, 200) for d in (64, 128)}
    assert len(h3a) == 12
    for conds in h3a.values():
        assert [c["name"] for c in conds] == ["efficient", "flash", "cudnn"]
        assert {(c["mask"], c["precision"], c["loss"], c["dim"] in (64, 128)) for c in conds} == {
            ("none", "bf16", "plain", True)
        }
    full = {
        c["n_items"]: c
        for k, v in comps.items()
        if k.startswith("H3b")
        for c in v
        if c["name"] == "full"
    }
    assert full[25_600]["loss"] == "plain" and full[100_000]["loss"] == "chunked"
    assert all(
        c["mask"] == "padding" and c["backend"] == "default" and c["length"] == 200
        for v in comps.values()
        for c in v
        if not c["comparison"].startswith("H3a")
    )
    assert [c["precision"] for c in comps["H3c"]] == ["fp32", "bf16"]
    assert all(
        c["measure"] == "window" and not c.get("fallback") for v in comps.values() for c in v
    )


def test_the_proof_check_names_each_problem(tmp_path):
    def result(rid, condition, **kw):
        return {"id": rid, "condition": condition, "status": "ok", "t_start": 0, "t_end": 1} | kw

    good_window = {"seconds": 10.05, "wall_seconds": 10.0}
    rows = [
        result("w-ok", "flash", window=good_window),
        result("w-bad", "efficient", window={"seconds": 10.2, "wall_seconds": 10.0}),
        result("big", "plain too large", loss_run="plain"),
        result("att", "math padding", attention={"attention_share": 0.0}),
        result("late", "bert4rec", t_start=5, t_end=6),
        {"id": "u", "condition": "cudnn", "status": "unsupported"},
    ]
    for r in rows:
        session.append_jsonl(tmp_path / "results.jsonl", r)
    session.append_jsonl(tmp_path / "nvml.jsonl", {"t": 0.5, "sm_mhz": 2000})
    problems = session.proof_problems(tmp_path)
    assert problems == [
        "w-bad: CUDA events and host clock differ by 2.00%",
        "big: plain cross-entropy did not fall back to chunked",
        "att: attention share 0.0",
        "late: no NVML sample",
    ]


def test_the_proof_check_reads_the_pushed_compressed_samples(tmp_path):
    import gzip

    measured = {"id": "a", "condition": "c", "status": "ok", "t_start": 0, "t_end": 1}
    session.append_jsonl(tmp_path / "results.jsonl", measured)
    line = json.dumps({"t": 0.5, "sm_mhz": 2000}).encode() + bytes([10])
    (tmp_path / "nvml.jsonl.gz").write_bytes(gzip.compress(line))
    assert session.proof_problems(tmp_path) == []
