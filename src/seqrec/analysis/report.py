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
from pathlib import Path

from seqrec.analysis import families
from seqrec.data.stats import _check_aggregate as check_aggregate
from seqrec.runner.final_plan import H2A_ARMS, H2A_SEEDS

DOCUMENTS = ("README.md", "docs/REPORT.md")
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
        self.overview = read(root / "results" / "runs" / "overview.csv")
        self.batches = {d: read(root / "results" / "runs" / f"m3-final-{d}.csv") for d in STUDIED}
        self.published = root / "results" / "data" / "published_quality.csv"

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


def blocks(r: Results) -> dict[str, Callable[[], str]]:
    out = {
        "results-table": lambda: results_table(r),
        "conclusions": lambda: conclusions_table(r),
        "runs": lambda: runs_table(r),
        "published": lambda: published_table(r),
        "arms": lambda: arms_table(r),
        "times": lambda: times_table(r),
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
    return {"differences": differences, "validation_curves": curves, "ndcg_per_seed": seeds}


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


def run(root: Path, check: bool) -> list[str]:
    """Rewrite or, with `check`, compare every generated block and figure data file; return
    a unified diff per file that differs. Without `check` the figures are rendered too."""
    if not check:
        import matplotlib  # noqa: F401  (in the dev group; fail before anything is written)
    r = Results(root)
    generated = blocks(r)
    expected = {}
    for name in DOCUMENTS:
        path = root / name
        if path.exists():
            expected[path] = fill(path.read_text(encoding="utf-8"), generated, name)
    data = figure_data(r)
    for name, rows in data.items():
        expected[root / FIGURES_DIR / f"{name}.csv"] = csv_text(rows, f"{name}.csv")
    diffs = []
    for path, text in expected.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current == text:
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
    return diffs


SESOI = 0.02  # METHODS 7.2, as a relative difference


def render(data_dir: Path, out_dir: Path) -> list[Path]:
    """Draw each figure as SVG from its data file. The files carry no date and a fixed hash
    salt, and keep their text as text in the bundled DejaVu Sans."""
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "seqrec-lab", "svg.fonttype": "none",
                         "font.family": "DejaVu Sans", "font.size": 9})  # fmt: skip
    written = []

    def save(fig, name: str) -> None:
        path = out_dir / f"{name}.svg"
        fig.savefig(path, format="svg", metadata={"Date": None}, bbox_inches="tight")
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
    return written
