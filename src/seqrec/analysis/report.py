"""Generated parts of the README and docs/REPORT.md, and the data and figures of the report
(D082).

A generated block is every line between `<!-- BEGIN generated:<name> -->` and
`<!-- END generated:<name> -->`. `seqrec report` rewrites each block, and each figure's data file
in results/report/, from the committed CSVs, then renders each figure as SVG from its data
file. `seqrec report --check` writes nothing, prints a diff for every block or data file that
differs and exits with status 1 (modelled on cog's --check, cogapp 3.6.1, MIT). CI runs the
check; it compares the figure data as text, line endings normalised, and renders the figures
without comparing them.
"""

from __future__ import annotations

import csv
import difflib
import io
import json
import math
import re
from collections.abc import Callable
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from seqrec.analysis import families
from seqrec.data.registry import FIRST_VOLUME_EXPORTS
from seqrec.data.stats import _check_aggregate as check_aggregate
from seqrec.runner.final_plan import H2A_ARMS, H2A_SEEDS

DOCUMENTS = ("README.md", "docs/REPORT.md", "docs/RESULTS.md")
FIGURES_DIR = Path("results/report")
STUDIED = ("ml-1m", "video-games", "steam")  # the order of the README's columns
DATASET_NAMES = {"ml-1m": "MovieLens-1M", "video-games": "Video_Games", "steam": "Steam"}
ARM_NAMES = {
    "sasrec-bce": "SASRec-BCE", "sasrec-ce": "SASRec-CE", "sasrec-ss": "SASRec-SS",
    "gsasrec": "gSASRec", "bert4rec": "BERT4Rec", "mostpop": "MostPop",
    "transition": "Transition",
}  # fmt: skip
NUMBER_WORDS = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
NEURAL = (families.A1, families.A2, families.A3, families.A4, families.A5)
FLOORS = ("mostpop", "transition")
QUALITY_FAMILIES = ("F1", "F1-NI", "F1-ME", "F5", "F2", "F4")
RQ4_ARMS = (families.A1, families.A2, families.A3, families.A4)
RQ4_TABLES = ("checks", "points", "intervals", "readings", "latency_summary")  # rq4.TABLES
INDEX_NAMES = {"flat": "IndexFlatIP", "hnsw": "HNSW", "ivf": "IVF-Flat"}
PARAM_NAMES = {"hnsw": "efSearch", "ivf": "nprobe"}
BLOCK = re.compile(
    r"^<!-- BEGIN generated:(?P<name>[a-z0-9-]+) -->\n(?P<body>.*?)"
    r"^<!-- END generated:(?P=name) -->$",
    re.M | re.S,
)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def relative(log_difference: str | float) -> str:
    """A difference in mean log NDCG@10 as a relative difference, e.g. +34.3%."""
    return f"{100 * math.expm1(float(log_difference)):+.1f}%"


def interval(row: dict) -> str:
    return f"{relative(row['estimate'])} ({relative(row['low'])} to {relative(row['high'])})"


def p_value(p: str) -> str:
    value = float(p)
    return f"{value:.1e}" if value < 0.001 else f"{value:.3g}"


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table as the hand-written ones in this repository: `| | A |` for an empty
    cell and `|---|---|` under the header."""

    def line(cells: list[str]) -> str:
        return "|" + "|".join(f" {c} " if c else " " for c in cells) + "|\n"

    return line(header) + "|" + "|".join("---" for _ in header) + "|\n" + "".join(map(line, rows))


def arm(name: str) -> str:
    """An arm's display name; `C1-<arm>` is that arm on shuffled order (D017)."""
    if name.startswith("C1-"):
        return "C1 " + ARM_NAMES[name.removeprefix("C1-")]
    return ARM_NAMES[name]


class Results:
    """The committed CSVs that the blocks and figures read, under a repository root."""

    def __init__(self, root: Path):
        self.root = root
        analysis = root / "results" / "analysis"
        self.tests = read(analysis / "tests.csv")
        self.conclusions = {(c["question"], c["dataset"]): c["result"]
                            for c in read(analysis / "conclusions.csv")}  # fmt: skip
        self.times = read(analysis / "times.csv")
        self.arms = read(analysis / "arms.csv")
        runs = root / FIRST_VOLUME_EXPORTS
        self.overview = read(runs / "overview.csv")
        self.batches = {d: read(runs / f"m3-final-{d}.csv") for d in STUDIED}
        self.published = root / "results" / "data" / "published_quality.csv"
        self.stats = read(root / "results" / "data" / "stats.csv")
        rq4 = root / "results" / "rq4"
        self.rq4 = {name: read(rq4 / f"{name}.csv") for name in RQ4_TABLES}
        self.rq4_machine = json.loads((rq4 / "latency_machine.json").read_text(encoding="utf-8"))
        post_hoc = rq4 / "post-hoc"
        self.rq4_diag, self.rq4_indep = (
            [x for name in names for x in json.loads((post_hoc / name).read_text(encoding="utf-8"))]
            for names in (("diag.json", "diag2.json"), ("indep1.json", "indep2.json"))
        )

    def test(self, variant: str, family: str, dataset: str, a: str, b: str) -> dict:
        found = [t for t in self.tests if (t["variant"], t["family"], t["dataset"], t["a"], t["b"])
                 == (variant, family, dataset, a, b)]  # fmt: skip
        if len(found) != 1:
            raise ValueError(f"tests.csv holds {len(found)} rows of {variant} {family} {dataset} "
                             f"{a} vs {b}, not one")  # fmt: skip
        return found[0]


def h2a_cell(r: Results, dataset: str) -> str:
    """H2a's result, with the runs of the other arms that never reach the target when it is
    supported: all of one arm's runs, or a count over the three arms."""
    result = r.conclusions["H2a", dataset]
    if result != "supported":
        return result
    others = [t for t in r.times if t["dataset"] == dataset and t["arm"] != families.A2]
    censored = [t for t in others if math.isinf(float(t["time_to_target_s"]))]
    if not censored:
        return result
    arms = {t["arm"] for t in censored}
    if len(arms) == 1 and len(censored) == sum(t["arm"] in arms for t in others):
        (only,) = arms
        return (f"{result}; the {NUMBER_WORDS[len(censored)]} {ARM_NAMES[only]} runs never "
                "reach the target")  # fmt: skip
    return (f"{result}, resting on censored runs: {len(censored)} of the {len(others)} runs of "
            "the other arms never reach the target")  # fmt: skip


def loo_runs(r: Results, dataset: str, a: str) -> list[dict]:
    """An arm's final runs on leave-one-out with the order kept."""
    return [x for x in r.batches[dataset]
            if (x["split"], x["shuffle"], x["arm"]) == ("loo", "none", a)]  # fmt: skip


def answer(r: Results) -> str:
    """The README's answer to its first question, in plain words: the arm with the highest mean
    on every dataset, and how far below it the others end. A difference with a directional test
    is stated only if the test rejects on all three datasets."""
    A1, A2, A3, _, A5 = NEURAL
    mean = {(x["dataset"], x["arm"]): float(x["test_ndcg@10_mean"]) for x in r.arms
            if (x["split"], x["shuffle"]) == ("loo", "none")}  # fmt: skip
    for d in STUDIED:
        if max(NEURAL, key=lambda a: mean[d, a]) != A2:
            raise ValueError(f"SASRec-CE has not the highest mean on {d}")
        for b in (A1, A5):
            t = r.test("primary", "F1", d, A2, b)
            if (t["status"], float(t["estimate"]) > 0) != ("rejected", True):
                raise ValueError(f"SASRec-CE is not above {b} on {d}")

    def size(family: str, a: str, b: str) -> str:
        found = [abs(math.expm1(float(r.test("primary", family, d, a, b)["estimate"])))
                 for d in STUDIED]  # fmt: skip
        return f"{100 * min(found):.1f}% to {100 * max(found):.1f}%"

    return (
        "**Train SASRec with full cross-entropy.** With the same tuning budget for every model "
        "it scored highest on all three datasets. It beats BCE with one negative, SASRec's "
        f"original loss, by {size('F1', A2, A1)} in NDCG@10, and it scores {size('F1', A2, A5)} "
        f"above BERT4Rec. Sampled softmax ends {size('F2', A3, A2)} below it and needs less "
        "memory, so it is the one to try when the catalogue is too large for full "
        "cross-entropy.\n"
    )


def start_here(r: Results) -> str:
    """Where to start, per dataset in the order of its catalogue's size: its size after
    preprocessing, the settings its tuning selected for the two losses, and what a final run
    with them took."""
    stats = {(x["dataset"], x["split"]): x for x in r.stats}
    datasets = sorted(STUDIED, key=lambda d: int(stats[d, "loo"]["items"]))

    def count(d: str, what: str) -> str:
        return f"{int(stats[d, 'loo'][what]):,}"

    def repeats(d: str) -> str:
        log = stats[d, "log"]
        read = int(log["rows_read"]) - int(log["rows_skipped"])
        return f"{(read - int(log['interactions'])) / int(log['rows_read']):.1%}"

    def settings(d: str, a: str) -> str:
        (text,) = {x["params"] for x in loo_runs(r, d, a)}
        p = json.loads(text)
        if not p["shared_output"]:
            raise ValueError(f"{a} on {d}: the README says that the output embeddings are shared")
        parts = [f"lr {p['lr']:.2g}", f"dim {p['dim']}", f"{p['blocks']} blocks",
                 f"{p['heads']} head{'s' * (p['heads'] > 1)}",
                 f"dropout {p['dropout']:.2f}"]  # fmt: skip
        if p["weight_decay"]:
            parts.append(f"weight decay {p['weight_decay']:g}")
        if "negatives" in p:
            parts.append(f"{p['negatives']:,} negatives")
        return ", ".join(parts)

    def cost(d: str, a: str) -> str:
        runs = loo_runs(r, d, a)
        minutes = span([60 * float(x["gpu_hours"]) for x in runs], ".1f")
        return f"{minutes} min, {max(float(x['torch_allocated_gib_max']) for x in runs):.1f} GiB"

    rows = [["Users, items", *(f"{count(d, 'users')}, {count(d, 'items')}" for d in datasets)],
            ["Interactions", *(count(d, "interactions") for d in datasets)],
            ["Repeats removed from the file", *map(repeats, datasets)]]  # fmt: skip
    for name, a in (("Full cross-entropy", families.A2), ("Sampled softmax", families.A3)):
        rows += [[name, *(settings(d, a) for d in datasets)],
                 ["Time, GPU memory", *(cost(d, a) for d in datasets)]]  # fmt: skip
    return table(["", *(DATASET_NAMES[d] for d in datasets)], rows)


def results_table(r: Results) -> str:
    """The README's results table."""

    def runs(d: str) -> str:
        batch = r.batches[d]
        seeds = {int(x["runs"]) for x in r.overview if x["batch"] == f"m3-final-{d}"
                 and (x["split"], x["shuffle"]) == ("loo", "none")
                 and x["arm"] in NEURAL}  # fmt: skip
        if len(seeds) != 1:
            raise ValueError(f"{d}: the neural arms have {sorted(seeds)} leave-one-out runs")
        hours = sum(float(x["gpu_hours"]) for x in batch)
        return (f"{len(batch)} in the batch, {hours:.2f} GPU hours; {NUMBER_WORDS[seeds.pop()]} "
                "seeds per neural arm in leave-one-out")  # fmt: skip

    def diff(a: str, b: str) -> list[str]:
        return [interval(r.test("primary", "F1", d, a, b)) for d in STUDIED]

    def result(question: str) -> list[str]:
        return [r.conclusions.get((question, d), "not registered") for d in STUDIED]

    def h2b_equivalence(d: str) -> str:
        ss, gbce = (r.conclusions["H2b " + k, d] for k in ("sampled softmax", "gBCE"))
        return ss if ss == gbce else f"sampled softmax {ss}, gBCE {gbce}"

    A1, A2, A4, A5 = families.A1, families.A2, families.A4, families.A5
    rows = [
        ["Final runs", *map(runs, STUDIED)],
        ["SASRec-CE over SASRec-BCE", *diff(A2, A1)],
        ["SASRec-CE over BERT4Rec", *diff(A2, A5)],
        ["gSASRec against SASRec-CE", *diff(A4, A2)],
        ["H1a: SASRec-CE is not below BERT4Rec by more than the SESOI", *result("H1a")],
        ["H1b: SASRec-CE, gSASRec and BERT4Rec are each above SASRec-BCE by more than the "
         "SESOI", *result("H1b")],
        ["H2a: SASRec-CE reaches the target sooner than SASRec-BCE, SASRec-SS and gSASRec, on "
         "seeds 1 to 5 trained on one Pod", *(h2a_cell(r, d) for d in STUDIED)],
        ["H2b: sampled softmax and gBCE are equivalent to full cross-entropy within the SESOI",
         *map(h2b_equivalence, STUDIED)],
        ["H2b: BCE with one negative is worse than full cross-entropy by more than the SESOI",
         *result("H2b BCE")],
    ]  # fmt: skip
    return table(["", *(DATASET_NAMES[d] for d in STUDIED)], rows)


def tests_table(r: Results, dataset: str) -> str:
    """The quality comparisons of the primary analysis of one dataset, in tests.csv order."""
    rows = [
        [t["family"], t["test"], arm(t["a"]), arm(t["b"]), f"{t['n_a']}, {t['n_b']}",
         interval(t), p_value(t["p"]), t["status"]]
        for t in r.tests
        if t["variant"] == "primary" and t["dataset"] == dataset
        and t["family"] in QUALITY_FAMILIES
    ]  # fmt: skip
    header = ["Family", "Test", "A", "B", "n", "A − B, relative (95% interval)", "p", "Status"]
    return table(header, rows)


def conclusions_table(r: Results) -> str:
    questions = sorted({q for q, _ in r.conclusions}, key=lambda q: (q[0] == "G", q))
    rows = [[q, *(r.conclusions.get((q, d), "not registered") for d in STUDIED)]
            for q in questions]  # fmt: skip
    return table(["", *(DATASET_NAMES[d] for d in STUDIED)], rows)


HYPOTHESES = {  # question of conclusions.csv: its row in RESULTS
    "H1a": "H1a: SASRec-CE not below BERT4Rec by more than the SESOI",
    "H1b": "H1b: SASRec-CE, gSASRec, BERT4Rec each above SASRec-BCE by more than the SESOI",
    "H2a": "H2a: SASRec-CE reaches the target before SASRec-BCE, SASRec-SS and gSASRec",
    "H2b sampled softmax": "H2b: sampled softmax equivalent to full cross-entropy within the SESOI",
    "H2b gBCE": "H2b: gBCE equivalent to full cross-entropy within the SESOI",
    "H2b BCE": "H2b: BCE with one negative worse than full cross-entropy by more than the SESOI",
    "shuffle control sasrec-ce": "F4: shuffled order drops SASRec-CE by more than the SESOI",
    "shuffle control bert4rec": "F4: shuffled order drops BERT4Rec by more than the SESOI",
    "G1": "G1: BERT4Rec above SASRec-BCE",
    "G2": "G2: gSASRec above BERT4Rec",
    "G3": "G3: SASRec-CE above BERT4Rec",
}


def hypotheses_table(r: Results) -> str:
    """RESULTS' table of verdicts: every question of conclusions.csv, spelled out."""
    if missing := {q for q, _ in r.conclusions} - set(HYPOTHESES):
        raise ValueError(f"conclusions.csv holds questions without a row: {sorted(missing)}")
    rows = [[text, *(r.conclusions.get((q, d), "not registered") for d in STUDIED)]
            for q, text in HYPOTHESES.items()]  # fmt: skip
    return table(["Hypothesis", *(DATASET_NAMES[d] for d in STUDIED)], rows)


def runs_table(r: Results) -> str:
    """Every M3 run, grouped as overview.csv groups them (METHODS 7.7)."""
    rows = [
        [x["batch"], x["split"], x["shuffle"], arm(x["arm"]), x["runs"],
         x["unfinished_or_failed"], x["pruned"], x["truncated"], x["gpu_hours"]]
        for x in r.overview if x["batch"].startswith("m3-")
    ]  # fmt: skip
    header = ["Batch", "Split", "Order", "Arm", "Runs", "Unfinished or failed", "Pruned",
              "Truncated", "GPU hours"]  # fmt: skip
    return table(header, rows)


def published_table(r: Results) -> str:
    """The published full-ranking NDCG@10 values next to ours (D082)."""
    rows = [
        [DATASET_NAMES[p["dataset"]], ARM_NAMES[p["arm"]], p["model"], p["published"],
         f"{float(p['ours']):.4f}", p["role"], f"{p['source']} {p['version']}, {p['table']}",
         p["split"], p["history_masking"], p["items"], p["training_negatives"], p["seeds"]]
        for p in read(r.published)
    ]  # fmt: skip
    header = ["Dataset", "Arm", "Model as printed", "Published", "Ours", "Role", "Source",
              "Split", "History masking", "Items", "Training negatives", "Seeds"]  # fmt: skip
    return table(header, rows)


def arms_table(r: Results) -> str:
    """Test NDCG@10 per arm on leave-one-out with the order kept: mean over seeds, with the
    standard deviation in brackets when an arm has more than one run."""

    def cell(a: str, d: str) -> str:
        (x,) = [x for x in r.arms if (x["dataset"], x["split"], x["shuffle"], x["arm"])
                == (d, "loo", "none", a)]  # fmt: skip
        mean = f"{float(x['test_ndcg@10_mean']):.4f}"
        sd = x["test_ndcg@10_sd"]
        return f"{mean} ({float(sd):.4f})" if sd else mean

    rows = [[ARM_NAMES[a], *(cell(a, d) for d in STUDIED)] for a in (*NEURAL, *FLOORS)]
    return table(["Arm", *(DATASET_NAMES[d] for d in STUDIED)], rows)


def seconds(value: str) -> str:
    return "censored" if math.isinf(float(value)) else f"{float(value):.1f}"


def times_table(r: Results) -> str:
    """H2a's tests (family F6, primary): runs reaching the target and median times."""
    targets = {t["dataset"]: float(t["target_ndcg@10"]) for t in r.times}

    def reached(d: str, a: str) -> str:
        mine = [t for t in r.times if (t["dataset"], t["arm"]) == (d, a)]
        hits = sum(not math.isinf(float(t["time_to_target_s"])) for t in mine)
        return f"{hits} of {len(mine)}"

    rows = [
        [f"{DATASET_NAMES[t['dataset']]} ({targets[t['dataset']]:.4f})", arm(t["a"]), arm(t["b"]),
         f"{reached(t['dataset'], t['a'])}, {reached(t['dataset'], t['b'])}",
         seconds(t["median_a"]), seconds(t["median_b"]), p_value(t["p"]), t["status"]]
        for d in STUDIED
        for t in r.tests if (t["variant"], t["family"], t["dataset"]) == ("primary", "F6", d)
    ]  # fmt: skip
    header = ["Dataset (target)", "A", "B", "Runs reaching the target, A and B",
              "Median A (s)", "Median B (s)", "p", "Status"]  # fmt: skip
    return table(header, rows)


def robustness_table(r: Results, dataset: str) -> str:
    """Each F1 and F2 comparison of the primary analysis beside its temporal-split and HR@10
    repeats and its bootstrap interval (METHODS 7.6)."""
    path = r.root / "results" / "analysis" / f"bootstrap-m3-final-{dataset}.csv"
    boot = {(b["family"], b["a"], b["b"]): b for b in read(path)}

    def cell(variant: str, t: dict) -> str:
        x = r.test(variant, t["family"], dataset, t["a"], t["b"])
        return f"{relative(x['estimate'])}, {x['status']}"

    rows = []
    for t in r.tests:
        if (t["variant"], t["dataset"]) != ("primary", dataset) or t["family"] not in ("F1", "F2"):
            continue
        b = boot[t["family"], t["a"], t["b"]]
        rows.append([t["family"], arm(t["a"]), arm(t["b"]), cell("primary", t),
                     cell("temporal split", t), cell("HR@10", t),
                     f"{relative(b['low'])} to {relative(b['high'])}"])  # fmt: skip
    header = ["Family", "A", "B", "Primary", "Temporal split", "HR@10",
              "Bootstrap, 95% interval"]  # fmt: skip
    return table(header, rows)


def in_order(rows: list[dict]) -> list[dict]:
    """Rows in the order of the report's columns, MovieLens-1M, Video_Games, Steam; the RQ4
    tables follow `families.STUDIED`."""
    return sorted(rows, key=lambda x: STUDIED.index(x["dataset"]))


def signed(value: float) -> str:
    """Four decimals with a sign; a nonzero value that rounds to zero keeps its sign, so
    -1.9e-05 is -0.0000, and zero is +0.0000."""
    return f"{value + 0.0:+.4f}"


def mean_sd(mean: str, sd: str, with_sign: bool = False) -> str:
    text = signed(float(mean)) if with_sign else f"{float(mean):.4f}"
    return f"{text} ({float(sd):.4f})" if sd else text


def rq4_primary_table(r: Results) -> str:
    """Per dataset and arm at the primary points: recall@10 and the NDCG change, mean over
    runs with the standard deviation in brackets, and the exact validation NDCG@10."""
    at = {(p["dataset"], p["index"], p["arm"]): p for p in r.rq4["points"]
          if p["primary"] == "True"}  # fmt: skip
    rows = []
    for d in STUDIED:
        for a in RQ4_ARMS:
            hnsw, ivf = at[d, "hnsw", a], at[d, "ivf", a]
            rows.append([
                DATASET_NAMES[d], ARM_NAMES[a], hnsw["dim"], hnsw["runs"],
                mean_sd(hnsw["recall@10_mean"], hnsw["recall@10_sd"]),
                mean_sd(ivf["recall@10_mean"], ivf["recall@10_sd"]),
                mean_sd(hnsw["delta_ndcg@10_mean"], hnsw["delta_ndcg@10_sd"], with_sign=True),
                mean_sd(ivf["delta_ndcg@10_mean"], ivf["delta_ndcg@10_sd"], with_sign=True),
                f"{float(hnsw['exact_ndcg@10_mean']):.4f}",
            ])  # fmt: skip
    header = ["Dataset", "Arm", "d", "Runs", "Recall@10, HNSW", "Recall@10, IVF-Flat",
              "ΔNDCG@10, HNSW", "ΔNDCG@10, IVF-Flat", "Exact validation NDCG@10"]  # fmt: skip
    return table(header, rows)


def rq4_readings_table(r: Results) -> str:
    """The reading of the hypothesis per dataset and index, with how its six intervals lie."""
    rows = []
    for x in in_order(r.rq4["readings"]):
        mine = [i for i in r.rq4["intervals"]
                if (i["dataset"], i["index"]) == (x["dataset"], x["index"])]  # fmt: skip
        count = {k: sum(i["position"] == k for i in mine)
                 for k in ("above", "below", "within", "crosses", "no interval")}  # fmt: skip
        rows.append([
            DATASET_NAMES[x["dataset"]], INDEX_NAMES[x["index"]],
            f"{PARAM_NAMES[x['index']]} {x['param']}", x["runs"].replace(" ", ", "),
            str(count["above"] + count["below"]), str(count["within"]), str(count["crosses"]),
            str(count["no interval"]), x["reading"], x["left_out"] or "none",
        ])  # fmt: skip
    header = ["Dataset", "Index", "Point", "Runs per arm", "Beyond ±0.02", "Within ±0.02",
              "Crossing ±0.02", "No interval", "Reading", "Runs left out"]  # fmt: skip
    return table(header, rows)


def rq4_intervals_table(r: Results) -> str:
    """Each pair's difference in mean recall@10 with its Welch 95% interval."""
    rows = []
    for i in in_order(r.rq4["intervals"]):
        diff = (f"{signed(float(i['difference']))} ({signed(float(i['low']))} to "
                f"{signed(float(i['high']))})" if i["low"] else "no interval")  # fmt: skip
        rows.append([DATASET_NAMES[i["dataset"]], INDEX_NAMES[i["index"]], ARM_NAMES[i["arm_a"]],
                     ARM_NAMES[i["arm_b"]], f"{i['n_a']}, {i['n_b']}", diff,
                     i["position"]])  # fmt: skip
    header = ["Dataset", "Index", "A", "B", "n", "A − B, recall@10 (95% interval)",
              "Against ±0.02"]  # fmt: skip
    return table(header, rows)


def rq4_grid_table(r: Results) -> str:
    """At every search point of HNSW and IVF-Flat: the lowest and highest arm mean of recall@10
    and of the NDCG change, and the largest share of short lists in any run."""
    groups: dict[tuple, list[dict]] = {}
    for p in in_order(r.rq4["points"]):
        if p["index"] != "flat":
            groups.setdefault((p["dataset"], p["index"], int(p["param"])), []).append(p)
    rows = []
    for (d, kind, param), mine in groups.items():
        recall = [float(p["recall@10_mean"]) for p in mine]
        delta = [float(p["delta_ndcg@10_mean"]) for p in mine]
        primary = " (primary)" if mine[0]["primary"] == "True" else ""
        rows.append([
            DATASET_NAMES[d], INDEX_NAMES[kind], f"{PARAM_NAMES[kind]} {param}{primary}",
            f"{min(recall):.4f} to {max(recall):.4f}",
            f"{signed(min(delta))} to {signed(max(delta))}",
            f"{max(float(p['short_list_share_max']) for p in mine):.4f}",
        ])  # fmt: skip
    header = ["Dataset", "Index", "Point", "Recall@10, arm means", "ΔNDCG@10, arm means",
              "Short lists, largest share"]  # fmt: skip
    return table(header, rows)


def rq4_latency_table(r: Results) -> str:
    """Latency per dataset and index at its primary point: the median over the runs, with the
    lowest and highest run in brackets, and the largest spread over rounds."""

    def cell(x: dict, m: str, digits: int) -> str:
        med, lo, hi = (float(x[f"{m}_{k}"]) for k in ("median", "min", "max"))
        return f"{med:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"

    rows = []
    for x in in_order(r.rq4["latency_summary"]):
        point = f"{PARAM_NAMES[x['index']]} {x['param']}" if x["index"] != "flat" else "exact"
        dims = x["dim_min"] if x["dim_min"] == x["dim_max"] else f"{x['dim_min']} to {x['dim_max']}"
        rows.append([
            DATASET_NAMES[x["dataset"]], INDEX_NAMES[x["index"]], point, dims, x["runs"],
            cell(x, "single_median_us", 1), cell(x, "single_p95_us", 1),
            cell(x, "batch_median_ms", 2), f"{100 * float(x['largest_spread']):.0f}%",
        ])  # fmt: skip
    header = ["Dataset", "Index", "Point", "d", "Runs", "Single query, median (µs)",
              "Single query, 95th percentile (µs)", "Batch of 256, median (ms)",
              "Largest spread"]  # fmt: skip
    return table(header, rows)


def small(value: str) -> str:
    """Two significant figures rounded up, since every caller states an upper bound."""
    v = Decimal(value)
    if v == 0:
        return "0"
    return f"{float(v.quantize(Decimal(1).scaleb(v.adjusted() - 1), ROUND_CEILING)):.1e}"


def listing(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def rq4_checks(r: Results) -> str:
    """The checks of D084 over the runs that count, and the runs left out."""
    checks = in_order(r.rq4["checks"])
    left = sorted({run for x in r.rq4["readings"] for run in x["left_out"].split()})

    def validation(c: dict) -> str:
        v = small(c["largest_validation_difference"])
        return f"{'' if v == '0' else 'at most '}{v} on {DATASET_NAMES[c['dataset']]}"

    flat = max(float(c["largest_flat_ndcg_difference"]) for c in checks)
    recall = min(float(c["flat_recall@10_min"]) for c in checks)
    gap = max(float(c["largest_score_gap"]) for c in checks)
    n = sum(int(c["runs"]) for c in checks)
    out = (
        f"{n} runs count. Each checkpoint hashes to its training record, the data and split "
        "fingerprints match, and validation NDCG@10 recomputed on CPU differs from the record by "
        f"{listing([validation(c) for c in checks])} (`results/rq4/reproduction.csv`). On every "
        f"run IndexFlatIP's NDCG@10 lies within {small(str(flat))} of the exact value and its "
        f"recall@10 is at least {recall:.6f}. On the first 1,024 validation users of every run "
        f"(D084), the query vectors give the model's own scores within {small(str(gap))} of the "
        "largest absolute score, as a share of it."
    )
    return out + (f" Left out: {' '.join(left)}." if left else " No run is left out.") + "\n"


def primary_param(r: Results, kind: str) -> int:
    """The primary efSearch, or for IVF-Flat the one nprobe if all datasets share it."""
    (param,) = {int(x["param"]) for x in r.rq4["readings"] if x["index"] == kind}
    return param


def rq4_summary(r: Results) -> str:
    """RQ4's results in brief, as the report opens them."""
    at = [p for p in r.rq4["points"] if p["primary"] == "True"]

    def recall(kind: str) -> str:
        """The lowest and highest arm mean, each with its arm and dataset."""
        mine = sorted(
            (p for p in at if p["index"] == kind), key=lambda p: float(p["recall@10_mean"])
        )
        lo, hi = (f"{float(p['recall@10_mean']):.3f} ({ARM_NAMES[p['arm']]} on "
                  f"{DATASET_NAMES[p['dataset']]})" for p in (mine[0], mine[-1]))  # fmt: skip
        return f"{lo} to {hi}"

    def delta(kind: str) -> str:
        values = [float(p["delta_ndcg@10_mean"]) for p in at if p["index"] == kind]
        return f"{signed(min(values))} to {signed(max(values))}"

    groups: dict[str, list[tuple[str, str]]] = {}
    for kind in ("hnsw", "ivf"):
        for reading in ("holds", "does not hold", "not decided"):
            found = [DATASET_NAMES[x["dataset"]] for x in in_order(r.rq4["readings"])
                     if (x["index"], x["reading"]) == (kind, reading)]  # fmt: skip
            if found:
                where = "all three datasets" if len(found) == 3 else listing(found)
                groups.setdefault(reading, []).append((INDEX_NAMES[kind], where))

    def places(found: list[tuple[str, str]]) -> str:
        if len({where for _, where in found}) == 1:
            return f"{listing([index for index, _ in found])} on {found[0][1]}"
        return listing([f"{index} on {where}" for index, where in found])

    readings = "; ".join(
        f"{'it ' if i else ''}{'is ' if reading == 'not decided' else ''}{reading} for "
        f"{places(found)}"
        for i, (reading, found) in enumerate(groups.items())
    )
    n = sum(int(c["runs"]) for c in r.rq4["checks"])
    return (
        f"On the item vectors of the {n} leave-one-out final runs of the four SASRec-backbone "
        f"arms, HNSW at efSearch {primary_param(r, 'hnsw')} finds {recall('hnsw')} of the exact "
        f"top 10 (recall@10, arm means), and IVF-Flat at its primary nprobe {recall('ivf')}. "
        f"Validation NDCG@10 changes by {delta('hnsw')} with HNSW and {delta('ivf')} with "
        "IVF-Flat. The exploratory hypothesis that recall@10 differs across objectives by more "
        f"than 0.02 {readings}, each reading on its own."
    )


def rq4_readme(r: Results) -> str:
    """RQ4's registered findings in brief, for the README, and the post hoc check of the
    lowest HNSW recall (D090)."""

    def primary(kind: str) -> list[dict]:
        return [p for p in r.rq4["points"] if p["primary"] == "True" and p["index"] == kind]

    def recall(kind: str) -> str:
        values = [float(p["recall@10_mean"]) for p in primary(kind)]
        return f"{min(values):.3f} to {max(values):.3f}"

    readings = [x["reading"] for x in r.rq4["readings"]]
    holds = readings.count("holds")
    count = "all" if holds == len(readings) else f"{holds} of the"
    n = sum(int(c["runs"]) for c in r.rq4["checks"])
    low = min(primary("hnsw"), key=lambda p: float(p["recall@10_mean"]))
    ef = primary_param(r, "hnsw")
    post_hoc = [x[f"hnsw{ef}_l2_reduction"] for x in r.rq4_indep
                if (x["arm"], x["dataset"]) == (low["arm"], low["dataset"])]  # fmt: skip
    return (
        f"**RQ4, exploratory**: approximate search on the item vectors of the {n} leave-one-out "
        "final runs of the SASRec-backbone arms. Mean recall@10 at the primary points is "
        f"{recall('hnsw')} with HNSW and {recall('ivf')} with IVF-Flat. The hypothesis that it "
        f"differs across objectives by more than 0.02 holds in {count} "
        f"{NUMBER_WORDS[len(readings)]} readings, between tuned configurations. The lowest is "
        f"{ARM_NAMES[low['arm']]}'s on {DATASET_NAMES[low['dataset']]}; in a [post hoc check]"
        f"(docs/REPORT.md#post-hoc-check-of-gsasrecs-recall), its {NUMBER_WORDS[len(post_hoc)]} "
        f"runs there reach {span(post_hoc, '.3f')} after the standard reduction to "
        "nearest-neighbour search.\n"
    )


TEMPORAL_FOCUS = "steam"  # where the README's leave-one-out results reverse published gaps


def temporal_readme(r: Results) -> str:
    """The temporal split beside the README's leave-one-out results (METHODS 7.4, D090): the
    comparisons with BERT4Rec where those results reverse published gaps and each dataset's
    share of test targets outside the vocabulary."""
    d = TEMPORAL_FOCUS
    ce, g = (r.test("temporal split", "F1", d, a, families.A5) for a in (families.A2, families.A4))
    oov = {x["dataset"]: float(x["test_oov_target_share"]) for x in r.stats if x["split"] == "gts"}
    shares = [f"{100 * oov[x]:.1f}%" for x in STUDIED]
    shares[0] += " of the test targets"
    above = [ARM_NAMES[t["a"]] for t in (ce, g) if t["status"] == "rejected"]
    verdict = (
        f"{listing(above)} {'is' if len(above) == 1 else 'are'} above BERT4Rec"
        if above
        else "neither is separated from BERT4Rec"
    )  # the directional tests' status
    return (
        "On the temporal split, a secondary analysis, SASRec-CE and gSASRec against BERT4Rec on "
        f"{DATASET_NAMES[d]} are {interval(ce)} and {interval(g)}, so {verdict}. On that split, "
        f"{listing([f'{s} on {DATASET_NAMES[x]}' for s, x in zip(shares, STUDIED, strict=True)])} "
        "are outside the vocabulary of the training period and count as misses "
        "([report](docs/REPORT.md#7-robustness)).\n"
    )


def split_run(run_id: str) -> tuple[str, str]:
    """(arm, dataset) of an RQ4 run id such as sasrec-ce-video-games-loo-s1."""
    stem = run_id.rsplit("-loo-", 1)[0]
    for a in RQ4_ARMS:
        if stem.startswith(a + "-"):
            return a, stem.removeprefix(a + "-")
    raise ValueError(f"{run_id}: not a run of an RQ4 arm")


def span(values: list[float], fmt: str) -> str:
    lo, hi = f"{min(values):{fmt}}", f"{max(values):{fmt}}"
    return lo if lo == hi else f"{lo} to {hi}"


POST_HOC_FOCUS = ("video-games", "steam")  # where gSASRec's HNSW recall was asked about
POST_HOC_IVF = "steam"  # where its IVF-Flat recall was asked about


def rq4_post_hoc(r: Results) -> str:
    """One paragraph, marked post hoc, from the files of results/rq4/post-hoc (README there)."""
    indep, diag = r.rq4_indep, r.rq4_diag
    a4, ef = families.A4, primary_param(r, "hnsw")
    nprobe = {x["dataset"]: int(x["param"]) for x in r.rq4["readings"] if x["index"] == "ivf"}
    seeds: dict[tuple[str, str], list[int]] = {}
    for x in indep:
        seeds.setdefault((x["arm"], x["dataset"]), []).append(int(x["run"].rsplit("-s", 1)[1]))
    if set(seeds) != {(a, d) for a in RQ4_ARMS for d in STUDIED}:
        raise ValueError("the independent check should cover every arm on every dataset")
    common = sorted(set.intersection(*map(set, seeds.values())))
    scope = f"seed {listing([str(s) for s in common])} of each arm on each dataset" + "".join(
        f" and seeds {min(s)} to {max(s)} of {ARM_NAMES[a]} on {DATASET_NAMES[d]}"
        for (a, d), s in seeds.items() if sorted(s) != common
    )  # fmt: skip
    (queries,) = {x["queries"] for x in [*indep, *diag]}
    if not all(x["ckpt_equals_saved_flat"] and not x["ckpt_shifted_equals_saved_flat"]
               for x in indep):  # fmt: skip
        raise ValueError("a checkpoint's item table differs from its saved IndexFlatIP")
    same_keys = [k for k in indep[0] if k.endswith("_same_rows")]
    efs = [k.removeprefix("hnsw").removesuffix("_same_rows") for k in same_keys
           if k.startswith("hnsw")]  # fmt: skip
    same = min(x[k] for x in indep for k in x if k.endswith("_same_rows"))
    same_text = "every query" if same == 1 else f"{100 * same:.1f}% of the queries"

    def gsasrec(key: Callable[[dict], float], fmt: str) -> str:
        def one(d: str) -> str:
            values = [key(x) for x in indep if (x["arm"], x["dataset"]) == (a4, d)]
            return f"{span(values, fmt)} on {DATASET_NAMES[d]}"

        return listing([one(d) for d in POST_HOC_FOCUS])

    def others(key: Callable[[dict], float], fmt: str, datasets=POST_HOC_FOCUS) -> str:
        return span([key(x) for x in indep if x["arm"] != a4 and x["dataset"] in datasets], fmt)

    graph = {split_run(x["run"]): x["ip_graph"] for x in diag}
    degree = [f"{graph[a4, d]['in_degree_top10_mean']:.1f} on {DATASET_NAMES[d]}"
              for d in POST_HOC_FOCUS]  # fmt: skip
    degree[0] = degree[0].replace(" on ", " in-links in the HNSW graph on ", 1)
    degree_all = listing([f"{graph[a4, d]['in_degree_all_mean']:.1f}" for d in POST_HOC_FOCUS])
    p = nprobe[POST_HOC_IVF]

    def ivf(x: dict) -> float:
        return x[f"ivf{p}_l2_reduction"]

    ivf_g = span([ivf(x) for x in indep if (x["arm"], x["dataset"]) == (a4, POST_HOC_IVF)], ".3f")
    return (
        "Made after the results above were seen, this check decides nothing. It covers "
        f"{scope}, with the {queries:,} validation query vectors of the latency measure per run "
        f"(`results/rq4/post-hoc/`). On all {len(indep)} checkpoints, rows 1 to N of the output "
        "table equal the vectors of the saved IndexFlatIP bit for bit, and HNSW and IVF-Flat "
        f"indexes rebuilt from them as D084 builds them return the saved indexes' 10 items for "
        f"{same_text} at efSearch {listing(efs)} and at the primary nprobe. With the items added "
        f"in shuffled order, HNSW at efSearch {ef} still finds "
        f"{gsasrec(lambda x: x[f'hnsw{ef}_permuted'], '.3f')} of gSASRec's exact top 10. On "
        f"{listing([DATASET_NAMES[d] for d in POST_HOC_FOCUS])}, gSASRec's item vectors share a "
        "large common component: the norm of their mean is "
        f"{gsasrec(lambda x: x['mean_dir_ratio'], '.2f')} of the mean item norm, against "
        f"{others(lambda x: x['mean_dir_ratio'], '.2f')} for the other arms, and the queries "
        f"point away from it (mean cosine {gsasrec(lambda x: x['cos_q_mean'], '.2f')}, against "
        f"{others(lambda x: x['cos_q_mean'], '.2f')} for the other arms). For seed 1, an item of "
        f"gSASRec's exact top 10 has on average {listing(degree)}, against {degree_all} for all "
        "items. After the standard reduction of inner-product search to nearest-neighbour "
        "search, which adds one coordinate so that every item has the same norm, HNSW at "
        f"efSearch {ef} finds {gsasrec(lambda x: x[f'hnsw{ef}_l2_reduction'], '.3f')} of "
        f"gSASRec's exact top 10, against {others(lambda x: x[f'hnsw{ef}_l2_reduction'], '.3f')} "
        f"for the other arms, and IVF-Flat at nprobe {p} on {DATASET_NAMES[POST_HOC_IVF]} finds "
        f"{ivf_g}, against {others(ivf, '.3f', (POST_HOC_IVF,))}.\n"
    )


def rq4_machine(r: Results) -> str:
    m = r.rq4_machine
    return (
        f"Machine: {m['cpu']}, {m['cpus']} CPUs, under WSL2; faiss {m['faiss']} "
        f"({m['faiss_compile_options'].strip()}), numpy {m['numpy']}; single queries on "
        f"{m['single_threads']} thread, batches on {m['batch_threads']} threads; measured from "
        f"{m['started_utc']} to {m['finished_utc']}.\n"
    )


def blocks(r: Results) -> dict[str, Callable[[], str]]:
    out = {
        "answer": lambda: answer(r),
        "start-here": lambda: start_here(r),
        "results-table": lambda: results_table(r),
        "conclusions": lambda: conclusions_table(r),
        "hypotheses": lambda: hypotheses_table(r),
        "runs": lambda: runs_table(r),
        "published": lambda: published_table(r),
        "arms": lambda: arms_table(r),
        "times": lambda: times_table(r),
        "rq4-readme": lambda: rq4_readme(r),
        "temporal-readme": lambda: temporal_readme(r),
        "rq4-summary": lambda: rq4_summary(r) + "\n",
        "rq4-checks": lambda: rq4_checks(r),
        "rq4-machine": lambda: rq4_machine(r),
        "rq4-post-hoc": lambda: rq4_post_hoc(r),
        "rq4-primary": lambda: rq4_primary_table(r),
        "rq4-readings": lambda: rq4_readings_table(r),
        "rq4-intervals": lambda: rq4_intervals_table(r),
        "rq4-grid": lambda: rq4_grid_table(r),
        "rq4-latency": lambda: rq4_latency_table(r),
    }
    for d in STUDIED:
        out[f"tests-{d}"] = lambda d=d: tests_table(r, d)
        out[f"robustness-{d}"] = lambda d=d: robustness_table(r, d)
    return out


def figure_data(r: Results) -> dict[str, list[dict]]:
    """Per figure, the rows it is drawn from. Values are copied as the committed files print
    them, so the data do not depend on the platform's math library; the figures take the
    exponential."""
    differences = []
    for t in r.tests:
        if t["variant"] == "primary" and t["family"] in ("F1", "F2"):
            key = (t["dataset"], t["a"], t["b"])
            if key in {(x["dataset"], x["a"], x["b"]) for x in differences}:
                continue  # gSASRec against SASRec-CE is in both families
            differences.append({
                "dataset": t["dataset"], "a": t["a"], "b": t["b"], "family": t["family"],
                "estimate": t["estimate"], "low": t["low"], "high": t["high"],
                "status": t["status"],
            })  # fmt: skip
    targets = {t["dataset"]: float(t["target_ndcg@10"]) for t in r.times}
    curves, seeds = [], []
    for d in STUDIED:
        for x in r.batches[d]:
            if (x["split"], x["shuffle"], x["tag"], x["status"]) != ("loo", "none", "", "tested"):
                continue
            seeds.append({"dataset": d, "arm": x["arm"], "seed": int(x["seed"]),
                          "test_ndcg@10": x["test_ndcg@10"]})  # fmt: skip
            if x["arm"] in H2A_ARMS and int(x["seed"]) in H2A_SEEDS:
                for train_s, ndcg in json.loads(x["validation_records"]):
                    curves.append({"dataset": d, "arm": x["arm"], "seed": int(x["seed"]),
                                   "train_s": train_s, "validation_ndcg@10": ndcg,
                                   "target_ndcg@10": targets[d]})  # fmt: skip
    seeds.sort(key=lambda s: (STUDIED.index(s["dataset"]), s["arm"], s["seed"]))
    curves.sort(key=lambda c: (STUDIED.index(c["dataset"]), c["arm"], c["seed"], c["train_s"]))
    recall = [{k: p[k] for k in ("dataset", "index", "param", "primary", "arm", "dim", "runs",
                                 "recall@10_mean", "recall@10_sd")}
              for p in r.rq4["points"] if p["index"] != "flat"]  # fmt: skip
    recall.sort(key=lambda p: (STUDIED.index(p["dataset"]), p["index"],
                               RQ4_ARMS.index(p["arm"]), int(p["param"])))  # fmt: skip
    return {"differences": differences, "validation_curves": curves, "ndcg_per_seed": seeds,
            "rq4_recall": recall}  # fmt: skip


def csv_text(rows: list[dict], name: str) -> str:
    """The text `write_csv` writes for these rows, after the same aggregate check."""
    columns = list(rows[0])
    check_aggregate(name, columns, len(rows))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def fill(text: str, generated: dict[str, Callable[[], str]], where: str) -> str:
    """The document with every generated block rewritten. An unknown name, or a BEGIN marker
    without its END, is an error."""
    begins = re.findall(r"^<!-- BEGIN generated:([a-z0-9-]+) -->$", text, re.M)
    found = [m["name"] for m in BLOCK.finditer(text)]
    if begins != found:
        raise ValueError(f"{where}: BEGIN markers {begins} do not each close: {found}")
    for name in found:
        if name not in generated:
            raise ValueError(f"{where}: no generator for block {name!r}")
    return BLOCK.sub(
        lambda m: (
            f"{m.group(0).splitlines()[0]}\n{generated[m['name']]()}"
            f"<!-- END generated:{m['name']} -->"
        ),
        text,
    )


# A verdict in prose: of a hypothesis, a published gap or a registered test. Outside the
# generated blocks of the README and the report, each must lie in a sentence that
# `verdict_sentences` builds, or in one of UNBOUND.
VERDICT = re.compile(
    r"\b(?:confirmed|reverse[sd]?|reversals?|(?:un|not )?supported|inconclusive|reject(?:s|ed)?|"
    r"shown equivalent|H\d[ab]? holds|by more than the SESOI|target sooner)\b"
)
UNBOUND = (
    "count as not rejected",  # tests that were not run (D068, D070)
    "without it H1b on MovieLens-1M would be supported and G1 confirmed",  # not a result (D053)
)
# RESULTS sets a verdict in bold in its bullets, a section per dataset.
BOLD_VERDICT = re.compile(r"\*\*[^*\n]*(?:supported|confirmed|reversed|inconclusive)[^*\n]*\*\*")


def verdict_sentences(r: Results) -> dict[str, list[str]]:
    """Per document, the sentences outside the generated blocks that name a verdict, with the
    verdict taken from conclusions.csv and the status of a test from tests.csv. RESULTS'
    sentences come under its name and a dataset's, as they stand in that dataset's section."""
    A1, A2, A3, A4, A5 = NEURAL
    ml, vg, st = STUDIED

    def one(values: list[str]) -> str:
        """What several results share; a sentence that says it of all needs them equal."""
        if len(set(values)) != 1:
            raise ValueError(f"a sentence gives one verdict for results that differ: {values}")
        return values[0]

    def result(question: str, *datasets: str) -> str:
        return one([r.conclusions[question, d] for d in datasets])

    def status(family: str, d: str, *pairs: tuple[str, str]) -> str:
        return one([r.test("primary", family, d, a, b)["status"] for a, b in pairs])

    def where(question: str, verdict: str) -> str:
        return listing([DATASET_NAMES[d] for d in STUDIED
                        if r.conclusions.get((question, d)) == verdict])  # fmt: skip

    def shows(verdict: str, yes: str, no: str) -> str:
        return yes if verdict in ("supported", "rejected") else no

    over = [(A4, A5), (A2, A5)]  # G2 and G3, against BERT4Rec
    steam_gaps, ml_gaps = (one([result(g, d) for g in ("G2", "G3")]) for d in (st, ml))
    reverse = "reverse" if steam_gaps == "reversed" else f"are {steam_gaps}"
    directional, tost = status("F1", st, *over), status("F5", st, *over)
    reject = shows(directional, "reject", "do not reject")
    each = one([status("F1", d, (A2, A1), (A2, A5), (A4, A2)) for d in STUDIED])
    bce = shows(result("H2b BCE", *STUDIED), "worse", "not shown worse")
    same = one([result(f"H2b {k}", *STUDIED) for k in ("sampled softmax", "gBCE")])
    me, late = status("F1-ME", ml, (A5, A1)), r.test("primary", "F6", vg, A2, A3)
    controls = one([result("shuffle control sasrec-ce", *STUDIED),
                    result("shuffle control bert4rec", ml)])  # fmt: skip
    report = [
        f"each of these directional tests {shows(each, 'rejects', 'does not reject')} on all "
        "three datasets",
        f"BCE with one negative is {bce} than full cross-entropy by more than the SESOI on all "
        "three; sampled softmax and gBCE are shown equivalent to it on "
        f"{shows(same, 'all three', 'none')}",
        f"On Steam, both published gaps over BERT4Rec {reverse}.",
        f"both directional tests {reject} and "
        f"{shows(tost, 'both equivalence tests do', 'neither equivalence test does')}",
        f"On MovieLens-1M the published gaps of SASRec-CE and gSASRec over BERT4Rec are {ml_gaps}",
        f"H1b is {result('H1b', ml)} there because the minimum-effect test of BERT4Rec against "
        f"SASRec-BCE is {me}",
        "SASRec-CE reaches the validation target sooner** than SASRec-BCE, sampled softmax and "
        f"gSASRec on {where('H2a', 'supported')} (H2a)",
        f"On {where('H2a', 'not supported')} the test against sampled softmax is {late['status']}",
        f"H1b holds on {where('H1b', 'supported')}. On {where('H1b', 'not supported')} its "
        f"minimum-effect test of BERT4Rec against SASRec-BCE is {me}",
        f"both directional tests {reject}, so both gaps are {steam_gaps}. Their F5 equivalence "
        f'tests are {tost}, so neither is classed "{steam_gaps} below SESOI"',
        f"BCE with one negative is {bce} than full cross-entropy by more than the SESOI on all "
        "three datasets (F1-ME). Sampled softmax and gBCE are "
        f"{shows(same, 'shown', 'not shown')} equivalent to full cross-entropy on "
        f"{shows(same, 'all', 'any')} (F2)",
        f"the test is {late['status']} (p = {float(late['p']):.2f}), so H2a is "
        f"{result('H2a', vg)} there",
        f"{shows(controls, 'lowers', 'is not shown to lower')} SASRec-CE by more than the SESOI "
        "on every dataset and BERT4Rec on MovieLens-1M",
    ]
    readme = [
        f"On Steam, both published gaps over BERT4Rec {reverse}.",
        "its equivalence test " + shows(status("F5", st, (A4, A5)), "rejects", "does not reject"),
        f"On MovieLens-1M the published gaps of SASRec-CE and gSASRec over BERT4Rec are {ml_gaps}",
        f"That of BERT4Rec over SASRec-BCE is {result('G1', ml)} there and {result('G1', st)} on "
        "Steam",
    ]
    if steam_gaps == "reversed":  # sentences that take the reversal as given
        report += ["the G2 reversal comes from the BERT4Rec arm",
                   "the G3 reversal comes mostly from SASRec-CE",
                   "both Steam reversals would change sign"]  # fmt: skip
        readme += ["The Steam reversal of [5]'s order"]
    out = {"README.md": readme, "docs/REPORT.md": report}
    for d in STUDIED:
        found = [f"- **{q}: {r.conclusions[q, d]}.**" for q in ("H1a", "H1b", "H2a")
                 if (q, d) in r.conclusions]  # fmt: skip
        found.append(f"- **H2b: sampled softmax and gBCE {same}, BCE {result('H2b BCE', d)}.**")
        control = [ARM_NAMES[a] for a in (A2, A5) if (f"shuffle control {a}", d) in r.conclusions]
        found.append(f"**{controls}** for {' and for '.join(control)}")
        out[f"docs/RESULTS.md {d}"] = found
    out[f"docs/RESULTS.md {ml}"] += [f"G2 and G3 are **{ml_gaps}**; G1 is **{result('G1', ml)}**"]
    out[f"docs/RESULTS.md {st}"] += [
        f"G1 is **{result('G1', st)}**. G2 and G3 are **{steam_gaps}**"
    ]
    out["docs/RESULTS.md"] = [
        f"SASRec-CE ahead of BERT4Rec, is {result('G3', ml)} on MovieLens-1M",
        f"the directional test {shows(directional, 'rejects', 'does not reject')}, so G3 is "
        f"{steam_gaps} there, and so is G2",
        f"H1a is {result('H1a', ml)} on its one dataset, MovieLens-1M",
    ]
    return out


def verdict_errors(root: Path, r: Results) -> tuple[list[str], int]:
    """Where the documents' prose gives a verdict that the committed results do not, and the
    number of sentences compared (D102)."""
    errors, compared = [], 0
    sections = {v: k for k, v in DATASET_NAMES.items()}
    for key, sentences in verdict_sentences(r).items():
        name, _, dataset = key.partition(" ")
        if not (root / name).exists():
            continue
        text = BLOCK.sub("", (root / name).read_text(encoding="utf-8"))
        if dataset:
            text = {sections[s.splitlines()[0]]: s for s in re.split(r"^## ", text, flags=re.M)
                    if s.splitlines() and s.splitlines()[0] in sections}[dataset]  # fmt: skip
        errors += [f"{key}: the committed results give '{s}', which it does not say"
                   for s in sentences if s not in text]  # fmt: skip
        compared += len(sentences)
        pattern = BOLD_VERDICT if dataset else VERDICT
        if name == "docs/RESULTS.md" and not dataset:
            continue
        for s in (*sentences, *UNBOUND):
            text = text.replace(s, "")
        for m in pattern.finditer(text):
            begin, end = text.rfind("\n", 0, m.start()) + 1, m.end() + 30
            context = text[max(begin, m.start() - 60) : end].splitlines()[0]
            errors.append(f"{key}: '{context}' names a verdict that no committed result gives")
    return errors, compared


# On a Mac `analyze` changes about the last of 16 significant digits of some values (D003).
RELATIVE_TOLERANCE = 1e-12


def same_numbers(current: str, text: str) -> bool:
    """Whether two CSV texts differ only in numbers within RELATIVE_TOLERANCE of each other,
    taken as absolute where either number is zero."""
    a, b = current.splitlines(), text.splitlines()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        cells = x.split(","), y.split(",")
        if len(cells[0]) != len(cells[1]):
            return False
        for u, v in zip(*cells, strict=True):
            if u == v:
                continue
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                return False
            scale = max(abs(fu), abs(fv)) if fu and fv else 1.0
            if not abs(fu - fv) <= RELATIVE_TOLERANCE * scale:
                return False
    return True


def run(root: Path, check: bool, log=print) -> list[str]:
    """Rewrite or, with `check`, compare every generated block and figure data file; return
    a unified diff per file that differs, and an error per sentence of the prose that gives a
    verdict other than the committed results'. A figure data file whose numbers are within
    RELATIVE_TOLERANCE of the generated ones counts as the same and is not rewritten. Without
    `check` the figures are rendered too; with it, `log` says what agreed."""
    if not check:
        import matplotlib  # noqa: F401  (in the dev group; fail before anything is written)
    r = Results(root)
    generated = blocks(r)
    expected, filled = {}, 0
    for name in DOCUMENTS:
        path = root / name
        if path.exists():
            text = path.read_text(encoding="utf-8")
            expected[path] = fill(text, generated, name)
            filled += len(BLOCK.findall(text))
    data = figure_data(r)
    for name, rows in data.items():
        expected[root / FIGURES_DIR / f"{name}.csv"] = csv_text(rows, f"{name}.csv")
    diffs = []
    for path, text in expected.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current == text or (path.suffix == ".csv" and same_numbers(current, text)):
            continue
        if check:
            rel = path.relative_to(root).as_posix()
            diffs.append("".join(difflib.unified_diff(
                current.splitlines(keepends=True), text.splitlines(keepends=True),
                f"{rel} (committed)", f"{rel} (generated)",
            )))  # fmt: skip
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    if not check:
        render(root / FIGURES_DIR, root / FIGURES_DIR)
    errors, compared = verdict_errors(root, r)
    if check and not diffs and not errors:
        log(f"[report] {filled} generated blocks and {compared} sentences that name a verdict in "
            f"{listing(list(DOCUMENTS))}, and {len(data)} figure data files, agree with the "
            "committed results; the other numbers of the prose are checked by "
            "tests/test_report.py")  # fmt: skip
    return diffs + errors


SESOI = 0.02  # METHODS 7.2, as a relative difference


FORMATS = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}  # format: metadata


def render(data_dir: Path, out_dir: Path, fmt: str = "svg") -> list[Path]:
    """Draw each figure from its data file as SVG (the committed figures) or PDF. The files
    carry no date; the SVGs a fixed hash salt and their text as text, the PDFs their text in an
    embedded font, both in the bundled DejaVu Sans."""
    if fmt not in FORMATS:
        raise ValueError(f"figure format {fmt!r}: expected one of {sorted(FORMATS)}")
    import matplotlib

    matplotlib.use(fmt)
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "seqrec-lab", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "font.size": 9})  # fmt: skip
    written = []

    def save(fig, name: str) -> None:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path, format=fmt, metadata=FORMATS[fmt], bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    rows = read(data_dir / "differences.csv")
    fig, axes = plt.subplots(1, len(STUDIED), figsize=(10, 3.2), sharey=True)
    labels = list(dict.fromkeys((r["a"], r["b"]) for r in rows))  # tests.csv order
    for ax, d in zip(axes, STUDIED, strict=True):
        for y, (a, b) in enumerate(labels):
            found = [x for x in rows if (x["dataset"], x["a"], x["b"]) == (d, a, b)]
            if not found:
                continue
            x = found[0]
            mid, lo, hi = (100 * math.expm1(float(x[k])) for k in ("estimate", "low", "high"))
            ax.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], fmt="o", color="black",
                        markersize=3, capsize=2)  # fmt: skip
        ax.axvspan(-100 * SESOI, 100 * SESOI, color="0.85")
        ax.axvline(0, color="0.4", linewidth=0.6)
        ax.set_title(DATASET_NAMES[d])
        ax.set_xlabel("A − B, relative difference (%)")
    axes[0].set_yticks(range(len(labels)), [f"{ARM_NAMES[a]} − {ARM_NAMES[b]}" for a, b in labels])
    axes[0].invert_yaxis()
    save(fig, "differences")

    rows = read(data_dir / "validation_curves.csv")
    fig, axes = plt.subplots(1, len(STUDIED), figsize=(10, 3.2))
    colours = dict(zip(H2A_ARMS, ("C0", "C1", "C2", "C3"), strict=True))
    for ax, d in zip(axes, STUDIED, strict=True):
        mine = [x for x in rows if x["dataset"] == d]
        for a, s in sorted({(x["arm"], x["seed"]) for x in mine}):
            run_rows = [x for x in mine if (x["arm"], x["seed"]) == (a, s)]
            ax.step([float(x["train_s"]) for x in run_rows],
                    [float(x["validation_ndcg@10"]) for x in run_rows], where="post",
                    color=colours[a], linewidth=0.8,
                    label=ARM_NAMES[a] if s == "1" else None)  # fmt: skip
        ax.axhline(float(mine[0]["target_ndcg@10"]), color="black", linestyle="--", linewidth=0.7)
        ax.set_xscale("log")
        ax.set_title(DATASET_NAMES[d])
        ax.set_xlabel("training time (s)")
    axes[0].set_ylabel("best validation NDCG@10 so far")
    axes[0].legend(frameon=False)
    save(fig, "validation_curves")

    rows = read(data_dir / "ndcg_per_seed.csv")
    fig, axes = plt.subplots(1, len(STUDIED), figsize=(10, 3.2))
    order = [*NEURAL, *FLOORS]
    for ax, d in zip(axes, STUDIED, strict=True):
        mine = [x for x in rows if x["dataset"] == d]
        arms = [a for a in order if any(x["arm"] == a for x in mine)]
        for i, a in enumerate(arms):
            values = [float(x["test_ndcg@10"]) for x in mine if x["arm"] == a]
            ax.plot([i] * len(values), values, "o", color="black", markersize=3, alpha=0.6)
        ax.set_xticks(range(len(arms)), [ARM_NAMES[a] for a in arms], rotation=45, ha="right")
        ax.set_title(DATASET_NAMES[d])
    axes[0].set_ylabel("test NDCG@10, one point per seed")
    save(fig, "ndcg_per_seed")

    rows = read(data_dir / "rq4_recall.csv")
    kinds = ("hnsw", "ivf")
    fig, axes = plt.subplots(len(kinds), len(STUDIED), figsize=(10, 5.6), sharey=True)
    colours = dict(zip(RQ4_ARMS, ("C0", "C1", "C2", "C3"), strict=True))
    for row, kind in zip(axes, kinds, strict=True):
        for ax, d in zip(row, STUDIED, strict=True):
            mine = [x for x in rows if (x["dataset"], x["index"]) == (d, kind)]
            for a in RQ4_ARMS:
                points = [x for x in mine if x["arm"] == a]
                ax.plot([int(x["param"]) for x in points],
                        [float(x["recall@10_mean"]) for x in points], "o-", color=colours[a],
                        markersize=3, linewidth=0.8,
                        label=f"{ARM_NAMES[a]} (d {points[0]['dim']})")  # fmt: skip
            (primary,) = {int(x["param"]) for x in mine if x["primary"] == "True"}
            ax.axvline(primary, color="black", linestyle=":", linewidth=0.7)
            ax.set_xscale("log", base=2)
            ticks = sorted({v for v in (int(x["param"]) for x in mine) if v & (v - 1) == 0})
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.minorticks_off()
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(PARAM_NAMES[kind])
            ax.set_title(f"{DATASET_NAMES[d]}, {INDEX_NAMES[kind]}")
        row[0].set_ylabel("recall@10, mean over runs")
    for ax in axes[-1]:  # IVF-Flat nears 1 at its largest nprobe, which leaves the corner free
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "rq4_recall")
    return written
