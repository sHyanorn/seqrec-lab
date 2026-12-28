"""`seqrec report`: generated blocks, figure data and figures (D082)."""

import functools
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from seqrec.analysis import budget, families, report
from seqrec.cli import main as cli_main
from seqrec.runner.config import SIMPLE

REPO = Path(__file__).resolve().parents[1]
# SHA-256 of the README's results table as approved at 550a72f, written by hand before the
# table was generated: the generator must give it byte for byte.
APPROVED_TABLE = "17a162e1af7d711066a7d9ea4817501706174c53003379ba2f12d68adaa4de6d"


@pytest.fixture
def copy(tmp_path):
    """The files `seqrec report` reads and writes, copied from the repository."""
    for name in TYPED:
        if (REPO / name).exists():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, tmp_path / name)
    for name in ("analysis", "volume-g2f1edjgjj", "volume-9wcg0a9w2z", "runs", "data", "report",
                 "rq4"):  # fmt: skip
        shutil.copytree(REPO / "results" / name, tmp_path / "results" / name)
    return tmp_path


def test_the_committed_blocks_and_figure_data_follow_from_the_committed_results(capsys):
    assert cli_main(["report", "--check", "--root", str(REPO)]) == 0, capsys.readouterr().err


def test_the_readme_table_is_the_approved_one():
    table = report.results_table(report.Results(REPO))
    assert hashlib.sha256(table.encode()).hexdigest() == APPROVED_TABLE


TYPED = (*report.DOCUMENTS, "docs/RERUN.md")
PERCENT = r"[+\-−]?\d+(?:\.\d+)?%"
GROUP = re.compile(rf"{PERCENT} \({PERCENT} to {PERCENT}\)")
# Outside the generated blocks of the README and the report, every such number must lie in a
# sentence that `typed_errors` builds from the committed results.
DECIMAL = re.compile(r"(?<![\d.])\d+\.\d{4}(?!\d)")
ABOVE_OR_BELOW = re.compile(r"\d+(?:\.\d+)?% (?:above|below)")
# A duration, which in all three documents must lie in such a sentence too; code is left out.
DURATION = re.compile(r"(?<![\d.])\d+(?:\.\d+)? (?:s|min|minutes)\b")
CODE = re.compile(r"^```.*?^```", re.M | re.S)
# A count "N of M" and a ratio "X times" or "ratio of X", which in all three documents must lie
# in such a sentence too. 0.95 times SASRec-CE's best is the registered target (METHODS 9.4).
WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
COUNT = re.compile(
    rf"(?<![\d.])(?<!to )\b(?:\d+|{WORDS}) of (?:its |the |their )?(?:\d+|{WORDS})\b(?![\d.])", re.I
)
RATIO = re.compile(r"(?<![\d.])(?<!METHODS )(?!0\.95 )\d+\.\d+ times\b|ratios? of \d")
# A download size, which in the README must lie in such a sentence too, code included.
SIZE = re.compile(r"(?<![\d.])\d+(?:\.\d+)? [MG]B\b")
# The sizes of the environments without torch and with `--extra cpu`, measured when they were
# written in the README (D099, D105); no results file holds them.
MEASURED = "(509 MB, 93 of them ONNX and its runtime, against 1.3 GB with `--extra cpu`)"
# One run of `seqrec compare` on a shop's file (D105).
TIMED = "took 22.5 minutes with full cross-entropy, 43.9 with sampled softmax and 29.0 with BCE"
# recserve's comparison of 2026-12-24, whose result is in recserve's docs/BENCHMARKS.md.
SERVED = (
    "0.955 times the right new items on a gift shop (95% interval 0.912 to 0.998), 0.895 times "
    "on a cosmetics shop (0.856 to 0.935) and 1.031 times on an electronics shop (0.931 to 1.151)"
)
# A reader's second training of the gift shop's networks (D127).
RETRAINED = "and the gift shop's best network to 0.0300 in place of 0.0282."
# [3]'s own result, quoted in section 1 of the report; no results file holds it.
QUOTED = "its own implementation reproduces it on 3 of 4 datasets"
# Every "p = X" of the three documents outside the generated blocks, in order: the words its
# sentence must hold before it, which name the comparison, and the rows of `tests.csv` it gives,
# (variant, family, dataset, A, B). "p = 1" is the value of a test that is not run (D070) and
# has no row.
P_VALUE = re.compile(
    r"p ([=<]) (?:(\d+/\d+) = )?([\d.]+(?:e[+-]\d+)?)(?: and ([\d.]+(?:e[+-]\d+)?))?"
)
A1, A2, A3, A4, A5 = families.A1, families.A2, families.A3, families.A4, families.A5
P_ROWS = {
    "README.md": [],
    "docs/RERUN.md": [],
    "docs/REPORT.md": [
        (("Video_Games", "against sampled softmax"), [("primary", "F6", "video-games", A2, A3)]),
        (
            ("MovieLens-1M", "minimum-effect test of BERT4Rec against SASRec-BCE"),
            [("primary", "F1-ME", "ml-1m", A5, A1)],
        ),
        (("Video_Games", "sampled-softmax"), [("primary", "F6", "video-games", A2, A3)]),
    ],
    "docs/RESULTS.md": [
        (("Video_Games (SASRec-SS",), [("primary", "F6", "video-games", A2, A3)]),
        (("BERT4Rec against SASRec-BCE",), [("primary", "F1", "ml-1m", A5, A1)]),
        (
            ("non-inferiority test of SASRec-CE against BERT4Rec",),
            [("primary", "F1-NI", "ml-1m", A2, A5)],
        ),
        (("minimum-effect", "BERT4Rec's"), [("primary", "F1-ME", "ml-1m", A5, A1)]),
        (("G1", "equivalence test (F5"), [("primary", "F5", "ml-1m", A5, A1)]),
        (
            ("SASRec-CE against SASRec-BCE, SASRec-SS and gSASRec",),
            [("primary", "F6", "ml-1m", A2, b) for b in (A1, A3, A4)],
        ),
        (("gSASRec against BERT4Rec",), [("HR@10", "F1", "ml-1m", A4, A5)]),
        (
            ("SASRec-CE against SASRec-BCE and against gSASRec",),
            [("primary", "F6", "video-games", A2, b) for b in (A1, A4)],
        ),
        (("against SASRec-SS",), [("primary", "F6", "video-games", A2, A3)]),
        (
            ("F1 comparison of gSASRec with SASRec-CE",),
            [("temporal split", "F1", "video-games", A4, A2)],
        ),
        (("G2 and G3", "directional tests"), [("primary", "F1", "steam", A4, A5)]),
        (("G2 and G3", "directional tests"), [("primary", "F1", "steam", A2, A5)]),
        (
            ("SASRec-CE against SASRec-BCE, SASRec-SS and gSASRec",),
            [("primary", "F6", "steam", A2, b) for b in (A1, A3, A4)],
        ),
        (("In F1, gSASRec against SASRec-CE",), [("HR@10", "F1", "steam", A4, A2)]),
        (("against BERT4Rec",), [("HR@10", "F1", "steam", A4, A5)]),
    ],
}


def typed_p(typed: str, p: float, bound: str = "=") -> bool:
    """Whether a typed p-value is `p` to the digits it shows, as 0.21, 0.0040 or 2.8e-04, with
    p's first nonzero digit among them; after "p <", whether it is above `p`."""
    if bound == "<":
        return p < float(typed)
    if "e" in typed:
        return typed == f"{p:.1e}"
    decimals = len(typed.partition(".")[2])
    return decimals >= -math.floor(math.log10(p)) and typed == f"{p:.{decimals}f}"


@functools.cache
def slow_tests() -> int:
    """The number of tests that `pytest -m slow` collects."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "slow", "-p",
         "no:cacheprovider"], cwd=REPO, capture_output=True, text=True, check=True,
    )  # fmt: skip
    (n,) = re.findall(r"^(\d+)/\d+ tests collected", out.stdout, re.M)
    return int(n)


def download(size: int) -> str:
    """A download's size in bytes as the README gives it: 5.9 MB, 115 MB or 1.33 GB."""
    if size >= 1e9:
        return f"{size / 1e9:.2f} GB"
    return f"{size / 1e6:.0f} MB" if size >= 1e7 else f"{size / 1e6:.1f} MB"


def results_table_errors(root: Path, r: report.Results) -> list[str]:
    """Each row of RESULTS' tables of comparisons, of bootstrap intervals and of Holm steps
    against the committed result it gives (D095): its test, n, interval, p at the digits shown
    and status, and in the Holm table its step, threshold and outcome in the registered and in
    the shrunk family. Each cell of the quality tables must be that of `arms.csv`, with a row
    for every row of it; the power table must give each dataset's pooled σ and seeds from its
    seed record and the power and labels of `tests.csv`; and each batch's runs, GPU hours and
    tuning runs must be those of its batch files."""
    arms = {v: k for k, v in report.ARM_NAMES.items()}
    arms |= {f"shuffled {v}": f"C1-{k}" for k, v in report.ARM_NAMES.items()}
    datasets = {v: k for k, v in report.DATASET_NAMES.items()}
    volume = root / report.FIRST_VOLUME_EXPORTS
    quality = {(x["dataset"], x["split"], x["shuffle"], x["arm"]): x for x in r.arms
               if x["dataset"] in report.STUDIED}  # fmt: skip
    splits = {"Leave-one-out:": ("loo", "none"), "Temporal split (secondary):": ("gts", "none")}
    shown, batches, split = [], set(), None

    def power(variant: str, d: str, test: str) -> str:
        (p,) = {float(t["power"]) for t in r.tests if (t["variant"], t["dataset"], t["test"])
                == (variant, d, test)}  # fmt: skip
        return f"{p:.3f}"

    def labelled(d: str) -> str:
        found = [(v, test) for v in ("primary", "temporal split")
                 for test in ("directional", "equivalence")
                 if any(t["underpowered"] == "True" for t in r.tests
                        if (t["variant"], t["dataset"], t["test"]) == (v, d, test))]  # fmt: skip
        if len(found) == 4:
            return "every directional and equivalence comparison"
        named = {"primary": "leave-one-out", "temporal split": "temporal-split"}
        return ", ".join(f"{named[v]} {test} comparisons" for v, test in found) or "none"

    def holm(variant: str, family: str, p: float, size: int) -> str:
        ps = sorted(
            float(t["p"]) for t in r.tests if (t["variant"], t["family"]) == (variant, family)
        )
        k = ps.index(p) + 1
        stopped = any(ps[j] > 0.05 / (size - j) for j in range(k - 1))
        threshold = 0.05 / (size - k + 1)
        outcome = "fails" if p > threshold else "after the stop" if stopped else "passes"
        return f"{k}, {threshold:.3g}, {outcome}"

    errors, dataset, section = [], None, ""
    lines = (root / "docs" / "RESULTS.md").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if line.startswith("## "):
            dataset, section, split = datasets.get(line[3:]), line[3:], None
        elif line.startswith("### "):
            section, split = line[4:], None
        elif line in splits or line.startswith("Shuffled-order control"):
            split = splits.get(line, ("loo", "train_eval"))
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        where = f"docs/RESULTS.md: line {number}"
        try:
            if dataset and split and len(cells) == 6 and cells[0] in arms:
                key = (dataset, *split, arms[cells[0]])
                x = quality[key]
                want = [cells[0], x["runs"]] + [
                    report.mean_sd(x[f"{m}_mean"], x[f"{m}_sd"])
                    for m in ("test_ndcg@10", "test_hr@10", "validation_ndcg@10")
                ] + [f"{float(x['gpu_hours']):.2f}"]  # fmt: skip
                shown.append(key)
                if cells != want:
                    errors.append(f"{where}: {line} is not {want}")
            elif section == "Notes" and len(cells) == 6 and cells[0] in datasets:
                d = datasets[cells[0]]
                seeds = json.loads((volume / f"seeds-{d}.json").read_text(encoding="utf-8"))
                want = [cells[0], f"{seeds['sigma']:.5f}", str(seeds["n"])] + [
                    f"{power(v, d, 'directional')} / {power(v, d, 'equivalence')}"
                    for v in ("primary", "temporal split")
                ] + [labelled(d)]  # fmt: skip
                if cells != want:
                    errors.append(f"{where}: {line} is not {want}")
            elif dataset and line.startswith(f"- Batch `m3-final-{dataset}`: "):
                batch = r.batches[dataset]
                hours = sum(float(x["gpu_hours"]) for x in batch)
                tuning = report.read(volume / f"m3-tune-{dataset}.csv")
                batches.add(dataset)
                for want in (f"`: {len(batch)} final runs on ", f" {hours:.2f} GPU hours",
                             f"the {len(tuning)} tuning runs read none"):  # fmt: skip
                    if want not in line:
                        errors.append(f"{where}: no '{want}'")
            elif dataset and len(cells) == 8 and re.fullmatch(r"F\d(?:-\w+)?", cells[0]):
                variant = ("temporal split" if "temporal split" in section
                           else "HR@10" if section == "Robustness" else "primary")  # fmt: skip
                fam, test, a, b, n, interval, p, status = cells
                t = r.test(variant, fam, dataset, arms[a], arms[b])
                want = [t["test"], f"{t['n_a']}, {t['n_b']}", report.interval(t), t["status"]]
                if [test, n, interval, status] != want or not typed_p(p, float(t["p"])):
                    errors.append(f"{where}: {line} is not {want}, p = {t['p']}")
            elif dataset and len(cells) == 6 and re.fullmatch(r"F\d(?:-\w+)?", cells[0]):
                fam, test, a, b, n, interval = cells
                path = root / "results" / "analysis" / f"bootstrap-m3-final-{dataset}.csv"
                (x,) = [x for x in report.read(path)
                        if (x["family"], x["a"], x["b"]) == (fam, arms[a], arms[b])]  # fmt: skip
                want = [x["test"], f"{x['n_a']}, {x['n_b']}", report.interval(x)]
                if [test, n, interval] != want:
                    errors.append(f"{where}: {line} is not {want}")
            elif (
                section == "Holm steps" and len(cells) == 7 and cells[0] not in ("Analysis", "---")
            ):
                analysis, name, pair, p, registered, status, shrunk = cells
                variant, fam = analysis.rsplit(" ", 1)
                variant = variant if variant == "HR@10" else variant.lower()
                a, b = pair.split(" − ")
                t = r.test(variant, fam, datasets[name], arms[a], arms[b])
                size = len(families.family(fam))
                known = sum((x["variant"], x["family"]) == (variant, fam) for x in r.tests)
                want = [holm(variant, fam, float(t["p"]), size), t["status"],
                        holm(variant, fam, float(t["p"]), known)]  # fmt: skip
                if [registered, status, shrunk] != want or not typed_p(p, float(t["p"])):
                    errors.append(f"{where}: {line} is not {want}, p = {t['p']}")
        except (KeyError, ValueError) as e:
            errors.append(f"{where}: {line} names no committed result ({e})")
    errors += [f"docs/RESULTS.md: no row of {k} in the quality tables" for k in quality
               if k not in shown]  # fmt: skip
    errors += [f"docs/RESULTS.md: {k} in {n} rows of the quality tables" for k in set(shown)
               if (n := shown.count(k)) > 1]  # fmt: skip
    errors += [f"docs/RESULTS.md: no runs of m3-final-{d}" for d in report.STUDIED
               if d not in batches]  # fmt: skip
    return errors


# RQ5's re-projection (D089) priced the pilot's GPU hours at a rate read on the day, which no
# results file holds.
UNTRACED = "worst case at 74.9950 USD with both datasets and 49.1460 USD with MovieLens-1M"


def typed_errors(root: Path) -> list[str]:
    """The typed numbers of the README, the report and RESULTS that the committed results do
    not give (D095). Every "X% (Y% to Z%)" group must be a row of `tests.csv` or of a bootstrap
    table, and the headline sentences must give the span and the Steam values of the results
    table rows they summarise, and [4]'s gap on Steam. In the README and the report, every
    other number of four decimals and every "N% above" or "N% below" must lie in one of these
    sentences or in one built from `arms.csv`, `tests.csv`, the published values or the runs
    of `ndcg_per_seed.csv`, and so must every time in seconds. Every "p = X" of the three
    documents must be the p of its rows in `P_ROWS`, and the sentences that count runs reaching
    the target or truncated tuning trials, and RESULTS' tables of times to target, must follow
    from `tests.csv`, `times.csv` and `tuning_best.csv`."""
    analysis = root / "results" / "analysis"
    rows = [
        *report.read(analysis / "tests.csv"),
        *(x for f in sorted(analysis.glob("bootstrap-*.csv")) for x in report.read(f)),
    ]
    known = {report.interval(x) for x in rows if x["low"]}  # times to target have no interval
    r = report.Results(root)

    def row(a: str, b: str) -> list[float]:  # a row of the results table, as log differences
        return [float(r.test("primary", "F1", d, a, b)["estimate"]) for d in report.STUDIED]

    def size(x: float) -> str:
        return report.relative(x).lstrip("+-")

    def span(a: str, b: str) -> str:
        low, *_, high = sorted(row(a, b), key=abs)
        return f"{size(low)} to {size(high)}"

    def gap(x: float) -> str:
        return f"{size(x)} {'above' if x > 0 else 'below'}"

    steam = report.STUDIED.index("steam")
    published = {p["arm"]: float(p["published"]) for p in report.read(r.published)
                 if (p["source"], p["dataset"]) == ("[4]", "steam")}  # fmt: skip
    steam_sentences = [
        f"SASRec-CE scores {gap(row(A2, A5)[steam])} BERT4Rec",
        f"gSASRec scores {gap(row(A4, A5)[steam])} BERT4Rec",
        f"has it {gap(math.log(published[A4] / published[A5]))}",
    ]
    ss = [float(r.test("primary", "F2", d, A3, A2)["estimate"]) for d in report.STUDIED]
    ss_span = f"{size(max(ss))} to {size(min(ss))}"
    ce, bert = ([size(x) for x in row(a, b)] for a, b in ((A2, A1), (A2, A5)))
    headlines = {
        "README.md": [
            f"original loss, by {span(A2, A1)} in NDCG@10, and it scores {span(A2, A5)} above "
            f"BERT4Rec. Sampled softmax ends {ss_span} below it",
            *steam_sentences,
        ],
        "docs/RERUN.md": [],
        "docs/REPORT.md": [
            f"above SASRec-BCE by {span(A2, A1)} and above BERT4Rec by {span(A2, A5)}, and "
            f"gSASRec is {span(A4, A2)} below it",
            *steam_sentences,
        ],
        "docs/RESULTS.md": [
            f"by {ce[0]} on MovieLens-1M, {ce[1]} on Video_Games and {ce[2]} on Steam",
            f"above BERT4Rec by {bert[0]}, {bert[1]} and {bert[2]}",
            f"the observed difference is {report.relative(row(A2, A5)[steam])}",
            f"(gSASRec against BERT4Rec, {report.relative(row(A4, A5)[steam])})",
            "(" + ", ".join(report.relative(x) for x in row(A4, A2)) + ")",
        ],
    }

    def mean(d: str, a: str) -> float:  # test NDCG@10, leave-one-out
        key = (d, "loo", "none", a)
        (x,) = [float(x["test_ndcg@10_mean"]) for x in r.arms
                if (x["dataset"], x["split"], x["shuffle"], x["arm"]) == key]  # fmt: skip
        return x

    def pub(source: str, d: str, a: str) -> str:
        (x,) = [p["published"] for p in report.read(r.published)
                if (p["source"], p["dataset"], p["arm"]) == (source, d, a)]  # fmt: skip
        return x

    def versus(a: str, source: str) -> str:  # our Steam mean against a published value
        return gap(math.log(mean("steam", a) / float(pub(source, "steam", a))))

    ml, st = ({a: f"{mean(d, a):.4f}" for a in (A1, A2, A4, A5)} for d in ("ml-1m", "steam"))
    p4, p5 = (
        {a: pub(s, "steam", a) for a in arms} for s, arms in (("[4]", (A4, A5)), ("[5]", (A2, A5)))
    )
    runs = {x["seed"]: float(x["test_ndcg@10"])
            for x in report.read(root / "results" / "report" / "ndcg_per_seed.csv")
            if (x["dataset"], x["arm"]) == ("ml-1m", A5)}  # fmt: skip
    worst = min(runs, key=runs.get)
    rest = sorted(v for seed, v in runs.items() if seed != worst)
    nine, ten = (report.NUMBER_WORDS[len(x)] for x in (rest, runs))
    within = f"{rest[0]:.4f} to {rest[-1]:.4f}"
    me = r.test("primary", "F1-ME", "ml-1m", A5, A1)
    earlier = sum(float(t["p"]) < float(me["p"]) for t in r.tests
                  if (t["variant"], t["family"]) == ("primary", "F1-ME"))  # fmt: skip
    holm = 0.05 / (len(families.family("F1-ME")) - earlier)
    orders = math.comb(10, 5)  # of two arms' five runs each
    steam_bert = f"[5] ({p5[A5]}) and [4] ({p4[A5]})"
    above_it = f"would be above our SASRec-CE ({st[A2]}) and gSASRec ({st[A4]})"
    words = {1: "one", 2: "two", 3: "three", 4: "four", **report.NUMBER_WORDS}

    def reach(d: str, a: str) -> tuple[int, int]:  # runs reaching the target, runs
        hits = [math.isfinite(float(t["time_to_target_s"])) for t in r.times
                if (t["dataset"], t["arm"]) == (d, a)]  # fmt: skip
        return sum(hits), len(hits)

    others = [reach("ml-1m", a) for a in (A1, A3, A4)]
    never = (f"{sum(n - k for k, n in others)} of the {sum(n for _, n in others)} runs of the "
             "other arms never reach")  # fmt: skip

    def finite(d: str, a: str) -> list[str]:  # an arm's times to target, the runs reaching it
        times = sorted(float(t["time_to_target_s"]) for t in r.times
                       if (t["dataset"], t["arm"]) == (d, a))  # fmt: skip
        return [f"{x:.1f}" for x in times if math.isfinite(x)]

    def f6(d: str, b: str) -> dict:  # SASRec-CE's time to target against arm b (H2a)
        return r.test("primary", "F6", d, A2, b)

    vg_ss, st_ss, st_g = f6("video-games", A3), f6("steam", A3), f6("steam", A4)
    st_g2 = r.test("primary", "F2", "steam", A4, A2)
    ml_hits = sum(len(finite("ml-1m", a)) for a in (A1, A3, A4))

    def count(k: int, n: int, the: str = "") -> str:  # "seven of eight", or "all eight"
        return f"{words[k]} of {the}{words[n]}" if k < n else f"all {words[n]}"

    def matching(d: str) -> tuple[int, int]:  # HR@10 statuses that match the primary ones
        same = [t["status"] == r.test("primary", t["family"], d, t["a"], t["b"])["status"]
                for t in r.tests if (t["variant"], t["dataset"]) == ("HR@10", d)]  # fmt: skip
        return sum(same), len(same)

    def directional(d: str) -> tuple[int, int]:  # F1 comparisons rejected, comparisons
        f1 = [t["status"] for t in r.tests if (t["variant"], t["family"], t["dataset"])
              == ("primary", "F1", d)]  # fmt: skip
        return f1.count("rejected"), len(f1)

    ml_diff, st_diff = matching("ml-1m"), matching("steam")
    h1b = [d for d in report.STUDIED if r.conclusions["H1b", d] == "supported"]
    gs_rows = [x for x in report.read(root / "results" / "volume-g2f1edjgjj" / "m3-tune-ml-1m.csv")
               if x["arm"] == A4 and x["truncated"] == "True"]  # fmt: skip
    stops = {
        why: sum(x["stop_reason"] == why for x in gs_rows) for why in ("no_start", "max_epochs")
    }
    pilot = root / "results" / "runs" / "rq4-pilot-toys-and-games.csv"
    toys = {(x["arm"], x["tag"]): budget.epoch_time(x) for x in report.read(pilot)}
    vg = {(x["arm"], x["tag"]): budget.epoch_time(x)
          for x in report.read(root / "results" / "volume-g2f1edjgjj" / "m2-pilot.csv")
          if x["dataset"] == "video-games" and (x["arm"], x["tag"]) in toys}  # fmt: skip
    toys_ratios = sorted(toys[k] / vg[k] for k in toys)
    rq5 = {(x["dataset"], x["arm"], x["tag"]): budget.epoch_time(x)
           for x in report.read(root / "results" / "volume-9wcg0a9w2z" / "rq5-pilot.csv")
           if x["tag"] in ("time-small", "time-large")}  # fmt: skip

    def over_a2(a: str, d: str) -> str:  # epoch time over SASRec-CE's, small and large
        return " and ".join(
            f"{rq5[d, a, s] / rq5[d, A2, s]:.2f}" for s in ("time-small", "time-large")
        )

    kept = ("uci-ease", "electronics-ease", "cosmetics-after", "cosmetics-ease")
    compared = {x: (REPO / "results" / "simple-settings" / f"compare-{x}.md").read_text()
                for x in kept}  # fmt: skip
    begins = ("This file does not separate EASE from BM25", "The comparison speaks of")
    printed = " ".join(re.search(f"{x}.*", compared["uci-ease"])[0] for x in begins)

    def shop(text: str) -> str:  # the first simple model and the first network, by validation
        rows = [[c.strip() for c in x.split("|")[1:-1]] for x in text.splitlines() if "|" in x]
        simple = next(r for r in rows if r[6:7] == ["reference"])
        network = next(r for r in rows if r[0].startswith("SASRec"))
        name = simple[0].removesuffix(" item-item")
        return f"| {name} {simple[4]} | {network[4]} | {network[6]} |"

    *shops, again = [shop(x) for x in compared.values()]
    second = again.split(" | ")[1]  # of the same seed
    known |= set(GROUP.findall(" ".join(shops)))
    st_ce = finite("steam", A2)
    data = root / "results" / "data"
    sources = {x["dataset"]: download(int(x["bytes"])) for x in report.read(data / "sources.csv")}
    steam_items = ("steam", "user filter", "items")  # against [2]'s, which [3] to [5] use
    (items,) = [float(x["relative_difference"])
                for x in report.read(data / "published_comparison.csv")
                if (x["dataset"], x["variant"], x["quantity"]) == steam_items]  # fmt: skip
    catalogue = f"{abs(items):.0%} {'smaller' if items < 0 else 'larger'}"
    (host,) = {x["host"] for d in report.STUDIED for x in r.batches[d]}  # one kind of host
    _, _, cpu, cpus, _ = host.split(" | ")
    cpu = re.sub(r"^AMD | \d+-Core Processor$", "", cpu)
    sizes = [int(x["items"]) for x in r.stats
             if x["split"] == "loo" and x["dataset"] in report.STUDIED]  # fmt: skip
    k, n = reach("video-games", A3)
    tuning = {(x["dataset"], x["arm"]): x for x in
              report.read(root / "results" / "volume-g2f1edjgjj" / "tuning_best.csv")}  # fmt: skip
    bt, gs = tuning["steam", A5], tuning["ml-1m", A4]
    steam_truncated = sorted(int(x["truncated"]) for (d, a), x in tuning.items()
                             if d == "steam" and a != A5)  # fmt: skip
    (example,) = report.read(REPO / "results" / "rerun" / "ce-bce.csv")
    known.add(report.interval(example))
    named = {}  # the first choice of each file, by the last order and by a date
    for x in report.read(REPO / "results" / "simple-settings" / "date-cut.csv"):
        if x["to_use"] == "True":
            named.setdefault(x["shop"], []).append(x["model"])
    stayed = words[sum(a == b for a, b in named.values())]
    simple = REPO / "results" / "simple-settings"
    ahead = lambda x: float(x["validation_ndcg@10"])  # noqa: E731
    leads = []  # SASRec-CE's over the simple model ahead on validation (D130)
    for d in ("ml-1m", "video-games"):
        rows = [x for x in report.read(simple / "study.csv") if x["dataset"] == d]
        best = max((x for x in rows if x["model"] in SIMPLE), key=ahead)
        (ce,) = (x for x in rows if x["model"] == A2)
        leads.append(100 * (float(ce["test_ndcg@10"]) / float(best["test_ndcg@10"]) - 1))
    times = [float(x["seconds"]) for x in report.read(simple / "times.csv")[-24:]
             if x["command"] == "compare" and "-" not in x["file"]]  # fmt: skip
    traced = {
        "README.md": [
            f"{bt['truncated']} of its {bt['trials']} tuning trials were truncated",
            f"on a catalogue {catalogue} than [5]'s",
            f"Three datasets with {min(sizes):,} to {max(sizes):,} items",
            MEASURED,
            TIMED,
            *shops,
            f"with the same seed, the cosmetics network came to {second} {RETRAINED}",
            f"scores {leads[0]:.1f}% above the best simple model on a million film ratings "
            f"(MovieLens-1M) and {leads[1]:.1f}% on 0.8 million game reviews",
            f"simple models, {min(times):.0f} s to {max(times) / 60:.1f} minutes for the shops",
            f"{stayed} of {words[len(named)]} files gave the same first choice",
            printed,
            SERVED,
            f"NDCG@10 of {st[A5]} lies between two published values, {p5[A5]} and {p4[A5]}",
            f"SASRec-CE, which scores {versus(A2, '[5]')} [5]'s value",
        ],
        "docs/RERUN.md": [
            "          ".join(f"{float(example[f'test_ndcg@10_{x}']):.4f}" for x in "ab"),
            f"all but the {slow_tests()} marked slow",
            f"MovieLens-1M only, a {sources['ml-1m']} download",
            f"the three datasets of the analysis: {sources['ml-1m']}, {sources['video-games']} "
            f"(Video_Games) and {sources['steam']} (Steam)",
            f"MovieLens-20M ({sources['ml-20m']}, D070) and Toys_and_Games "
            f"({sources['toys-and-games']}, D085)",
        ],
        "docs/REPORT.md": [
            f"times on one kind of host, a {cpu} with {cpus} CPUs",
            f"scores {st[A5]}, between the values of {steam_bert}; a BERT4Rec at [4]'s value "
            f"{above_it}",
            f"(p = {float(me['p']):.4f} against a Holm threshold of {holm:.4f})",
            f"BERT4Rec's seed {worst} scores {runs[worst]:.4f} on test data; its other {nine} runs "
            f"lie between {rest[0]:.4f} and {rest[-1]:.4f}",
            f"the smallest attainable p is 1/{orders}, about {1 / orders:.4f}",
            f"our SASRec-CE ({ml[A2]}) and gSASRec ({ml[A4]}) are above every published value "
            f"for those arms; so is our SASRec-BCE ({ml[A1]}) for its arm. Our BERT4Rec's mean "
            f"({ml[A5]}) equals [4]'s {pub('[4]', 'ml-1m', A5)}, but {nine} of its {ten} runs "
            f"score {within} and seed {worst} scores {runs[worst]:.4f}",
            f"our gSASRec ({st[A4]}) is {versus(A4, '[4]')} its {p4[A4]} and our BERT4Rec "
            f"({st[A5]}) {versus(A5, '[4]')} its {p4[A5]}",
            f"our SASRec-CE ({st[A2]}) is {versus(A2, '[5]')} its {p5[A2]} and our BERT4Rec "
            f"{versus(A5, '[5]')} its {p5[A5]}",
            f"These are context rows: our catalogue is {catalogue} than theirs.",
            f"NDCG@10 of {st[A5]} lies between the values of {steam_bert}. A BERT4Rec at [4]'s "
            f"value {above_it}",
            f"scores {runs[worst]:.4f} on test data, against {within} for the other {nine}",
            UNTRACED,
            never,
            f"the medians are {float(st_ss['estimate']):.2f} and {float(st_g['estimate']):.2f} "
            "times SASRec-CE's",
            f"On Video_Games {words[k]} of {words[n]} sampled-softmax runs reach the target, with "
            f"a median of {report.seconds(vg_ss['median_b'])} s against "
            f"{report.seconds(vg_ss['median_a'])} s",
            f"In its tuning study {bt['truncated']} of the {bt['stopped']} trials that stopped "
            f"were truncated, {bt['truncated']} of {bt['trials']} trials in all",
            f"The other Steam studies had {steam_truncated[0]} or {steam_truncated[-1]} such "
            "trials each",
            f"{gs['truncated']} of its {gs['stopped']} stopped trials were truncated: "
            f"{stops['no_start']} never passed the start threshold and {stops['max_epochs']} "
            "stopped at the epoch cap",
            QUOTED,
            f"{count(*matching('ml-1m')).capitalize()} statuses match the primary analysis on "
            f"MovieLens-1M, {count(*matching('video-games'))} on Video_Games and "
            f"{count(*matching('steam'))} on Steam",
            f"A1 to A4's epoch times on Toys_and_Games were {toys_ratios[0]:.2f} to "
            f"{toys_ratios[-1]:.2f} times Video_Games'",
            f"HSTU's epoch time was {over_a2('hstu', 'ml-1m')} times SASRec-CE's on MovieLens-1M "
            f"and {over_a2('hstu', 'video-games')} times on Video_Games, and eSASRec's "
            f"{over_a2('esasrec', 'ml-1m')} times on MovieLens-1M and "
            f"{over_a2('esasrec', 'video-games')} times on Video_Games",
        ],
        "docs/RESULTS.md": [
            never,
            f"{words[k].capitalize()} of {words[n]} SASRec-SS runs reach it",
            f"Its median time is {report.seconds(vg_ss['median_b'])} s against "
            f"{report.seconds(vg_ss['median_a'])} s for SASRec-CE, a ratio of "
            f"{float(vg_ss['estimate']):.2f}",
            f"SASRec-SS has a median of {report.seconds(st_ss['median_b'])} s and gSASRec of "
            f"{report.seconds(st_g['median_b'])} s against {report.seconds(st_ss['median_a'])} s "
            f"for SASRec-CE, ratios of {float(st_ss['estimate']):.2f} and "
            f"{float(st_g['estimate']):.2f}",
            f"The gBCE p-value, {float(st_g2['p']):.4f}, is below 0.05",
            f"H1b is supported on {len(h1b)} of {len(report.STUDIED)} "
            f"({', '.join(report.DATASET_NAMES[d] for d in h1b)}) and not supported on "
            + ", ".join(report.DATASET_NAMES[d] for d in report.STUDIED if d not in h1b),
            *(
                f"{count(*directional(d), 'the ').capitalize()} directional comparisons are "
                "rejected"
                for d in report.STUDIED
            ),  # fmt: skip
            *(
                f"{count(*matching(d), 'the ').capitalize()} statuses match the primary analysis"
                for d in report.STUDIED
            ),  # fmt: skip
            f"{words[ml_diff[1] - ml_diff[0]]} of {words[ml_diff[1]]} HR@10 statuses on "
            f"MovieLens-1M and {words[st_diff[1] - st_diff[0]]} on Steam differ",
            f"{words[ml_hits].capitalize()} run reaches it, a gSASRec run at "
            f"{finite('ml-1m', A4)[0]} s against {finite('ml-1m', A2)[0]} to "
            f"{finite('ml-1m', A2)[-1]} s for SASRec-CE",
            f"all {words[len(st_ce)]} SASRec-CE times, {st_ce[0]} s to {st_ce[-1]} s, are below "
            f"all {words[len(finite('steam', A3))]} of SASRec-SS ({finite('steam', A3)[0]} s to "
            f"{finite('steam', A3)[-1]} s) and of gSASRec ({finite('steam', A4)[0]} s to "
            f"{finite('steam', A4)[-1]} s)",
        ],
    }
    for d in report.STUDIED:  # the tables of times to target in RESULTS
        for a in (A2, A1, A3, A4):
            times = [t for t in r.times if (t["dataset"], t["arm"]) == (d, a)]
            hits = finite(d, a)
            median = f6(d, A1)["median_a"] if a == A2 else f6(d, a)["median_b"]
            traced["docs/RESULTS.md"].append(
                f"| {report.ARM_NAMES[a]} | {len(hits)} of {len(times)} | "
                f"{', '.join(hits) or 'none'} | {report.seconds(median)} |"
            )
    errors = results_table_errors(root, r)
    for name in TYPED:
        text = (root / name).read_text(encoding="utf-8")
        errors += [f"{name}: {g} is in no row" for g in GROUP.findall(text) if g not in known]
        errors += [f"{name}: no '{h}'" for h in headlines[name] if h not in text]
        errors += [f"{name}: no '{t}'" for t in traced[name] if t not in text]
        rest_of_text = report.BLOCK.sub("", text)
        typed, start = [], 0  # (bound, fraction, p, the words before it in its sentence)
        for m in P_VALUE.finditer(rest_of_text):
            begin = max(rest_of_text.rfind(". ", 0, m.start()) + 2,
                        rest_of_text.rfind("\n", 0, m.start()) + 1, start)  # fmt: skip
            bound, fraction, *values = m.groups()
            if (bound, fraction, values) == ("=", None, ["1", None]):
                continue  # a test that is not run (D070)
            typed += [(bound, fraction, p, rest_of_text[begin : m.start()]) for p in values if p]
            start = m.end()
        if len(typed) != len(P_ROWS[name]):
            errors.append(f"{name}: {len(typed)} typed p-values, {len(P_ROWS[name])} expected")
        for (bound, fraction, p, before), (words, keys) in zip(typed, P_ROWS[name], strict=False):
            for key in keys:
                exact = float(r.test(*key)["p"])
                num, _, den = (fraction or "").partition("/")
                if (
                    not typed_p(p, exact, bound)
                    or fraction
                    and not math.isclose(int(num) / int(den), exact)
                ):
                    errors.append(f"{name}: p {bound} {fraction or p} is not the p of {key}")
            errors += [f"{name}: p = {p} follows '{before}', which does not name '{w}'"
                       for w in words if w not in before]  # fmt: skip
        for sentence in [*headlines[name], *traced[name]]:
            rest_of_text = rest_of_text.replace(sentence, "")
        found = [*DURATION.findall(CODE.sub("", rest_of_text)), *COUNT.findall(rest_of_text),
                 *RATIO.findall(rest_of_text)]  # fmt: skip
        if name != "docs/RESULTS.md":
            found += [*DECIMAL.findall(rest_of_text), *ABOVE_OR_BELOW.findall(rest_of_text)]
        if name in ("README.md", "docs/RERUN.md"):
            found += SIZE.findall(rest_of_text)
        errors += [f"{name}: {n} follows from no committed result" for n in found]
    return errors


def test_the_typed_numbers_follow_from_the_committed_results():
    assert typed_errors(REPO) == []


@pytest.mark.parametrize(
    "name, typed, edited",
    [
        ("README.md", "by 26.5% to 39.7%", "by 26.5% to 37.9%"),
        ("README.md", "2.9% to 22.8% above", "2.9% to 28.2% above"),
        ("README.md", "ends 1.8% to 4.8% below", "ends 1.8% to 4.1% below"),
        ("README.md", "| EASE 0.0275 | 0.0257 |", "| EASE 0.0275 | 0.0275 |"),
        ("README.md", "network came to 0.0158", "network came to 0.0185"),
        ("README.md", "28.7% on 0.8", "27.8% on 0.8"),
        ("README.md", "29 s to 4.7 minutes", "29 s to 7.4 minutes"),
        ("README.md", "two of four files", "three of four files"),
        ("README.md", "| -27.5% (-40.6% to", "| -25.7% (-40.6% to"),
        ("README.md", "scores 9.8% higher in NDCG@10", "scores 8.9% higher in NDCG@10"),
        ("README.md", "with 3,416 to 25,612 items", "with 3,416 to 52,612 items"),
        ("README.md", "gSASRec scores 1.5% above", "gSASRec scores 1.9% above"),
        ("docs/REPORT.md", "gSASRec is 1.3% to 8.0% below", "gSASRec is 1.3% to 8.1% below"),
        ("docs/RESULTS.md", "(-4.1%, -8.0%, -1.3%)", "(-4.1%, -8.0%, -1.4%)"),
        ("docs/RESULTS.md", "+13.8% (+11.5% to +16.2%) |", "+13.8% (+11.5% to +16.3%) |"),
        ("README.md", "NDCG@10 of 0.0718 lies", "NDCG@10 of 0.0781 lies"),
        ("docs/REPORT.md", "is 15.3% above its 0.0641", "is 13.5% above its 0.0641"),
        ("docs/REPORT.md", "These are context rows", "BCE is 3.1% below. These are context rows"),
        (
            "docs/REPORT.md",
            "sampled softmax is not rejected (p = 0.21)",
            "sampled softmax is not rejected (p = 0.02)",
        ),
        (
            "docs/REPORT.md",
            "a median of 33.9 s against 29.7 s",
            "a median of 29.7 s against 33.9 s",
        ),
        ("docs/RESULTS.md", "(SASRec-SS, p = 0.210)", "(SASRec-SS, p = 0.021)"),
        ("README.md", "5 of its 20 tuning trials", "3 of its 20 tuning trials"),
        (
            "docs/RESULTS.md",
            "- Six of the eight statuses match",
            "- Seven of the eight statuses match",
        ),
        ("docs/REPORT.md", "six of eight on Steam", "seven of eight on Steam"),
        ("docs/RESULTS.md", "Five of the six directional", "Four of the six directional"),
        ("docs/RESULTS.md", "H1b is supported on 2 of 3", "H1b is supported on 3 of 3"),
        ("docs/REPORT.md", "8 never passed", "6 never passed"),
        ("docs/REPORT.md", "were 6.68 to 14.05 times", "were 6.86 to 14.05 times"),
        ("docs/RESULTS.md", "a gSASRec run at 63.5 s", "a gSASRec run at 36.5 s"),
        (
            "docs/RESULTS.md",
            "all five SASRec-CE times, 54.6 s to 66.2 s",
            "all five SASRec-CE times, 45.6 s to 66.2 s",
        ),
        (
            "docs/REPORT.md",
            "against 29.7 s, and the test",
            "against 29.7 s, a median of 2.1 min over all runs, and the test",
        ),
        (
            "docs/REPORT.md",
            "sampled softmax is not rejected (p = 0.21)",
            "sampled softmax is not rejected (p = 0)",
        ),
        (
            "docs/RESULTS.md",
            "BERT4Rec against SASRec-BCE (p = 0.0134)",
            "BERT4Rec against SASRec-BCE (p = 0.0)",
        ),
        (
            "docs/RESULTS.md",
            "p = 1/252 = 0.0040, the smallest attainable value, and are rejected at the strictest"
            " Holm step (0.05/12). They rest",
            "p = 1/126 = 0.0040, the smallest attainable value, and are rejected at the strictest"
            " Holm step (0.05/12). They rest",
        ),
        (
            "docs/RESULTS.md",
            "gSASRec against SASRec-CE (p = 0.0181) and against BERT4Rec (p = 0.0139)",
            "gSASRec against BERT4Rec (p = 0.0181) and against SASRec-CE (p = 0.0139)",
        ),
        (
            "docs/REPORT.md",
            "test of BERT4Rec against SASRec-BCE is not rejected (p = 0.0158",
            "test of gSASRec against SASRec-BCE is not rejected (p = 0.0158",
        ),
        (
            "docs/RESULTS.md",
            "| +12.4% (+3.1% to +22.6%) | 0.0134 | not rejected |",
            "| +12.4% (+3.1% to +22.6%) | 0.0314 | not rejected |",
        ),
        (
            "docs/RESULTS.md",
            "| +12.4% (+3.1% to +22.6%) | 0.0134 | not rejected |",
            "| +12.4% (+3.1% to +22.6%) | 0.0134 | rejected |",
        ),
        ("docs/RESULTS.md", "The gBCE p-value, 0.0258,", "The gBCE p-value, 0.0285,"),
        ("docs/RESULTS.md", "| 0.02584 |", "| 0.02854 |"),
        ("README.md", "a catalogue 8% smaller", "a catalogue 18% smaller"),
        ("docs/REPORT.md", "our catalogue is 8% smaller", "our catalogue is 9% smaller"),
        ("docs/RERUN.md", "0.1762          0.1312", "0.1762          0.1132"),
        ("docs/RERUN.md", "and 1.33 GB (Steam)", "and 1.03 GB (Steam)"),
        ("docs/RERUN.md", "a 5.9 MB download", "a 5.9 MB download of 1.2 GB"),
        ("docs/REPORT.md", "with 14 CPUs", "with 16 CPUs"),
        ("docs/RERUN.md", "all but the 20 marked slow", "all but the 12 marked slow"),
        ("docs/RESULTS.md", "| 0.1913 (0.0024) |", "| 0.1931 (0.0024) |"),
        ("docs/RESULTS.md", "| 0.0739 | 0.1249 |", "| 0.0793 | 0.1249 |"),
        (
            "docs/RESULTS.md",
            "| BERT4Rec | 10 | 0.0327 (0.0014) | 0.0683 (0.0029) | 0.0382 (0.0014) | 0.58 |\n",
            "",
        ),
        ("docs/RESULTS.md", "| 0.005 / 0.000 |", "| 0.805 / 0.000 |"),
        ("docs/RESULTS.md", "| 0.00638 |", "| 0.00683 |"),
        ("docs/RESULTS.md", "temporal-split directional comparisons |", "none |"),
        ("docs/RESULTS.md", "2.88 GPU hours", "1.88 GPU hours"),
        ("docs/RESULTS.md", "65 final runs", "56 final runs"),
    ],
)
def test_an_edited_typed_number_fails(copy, name, typed, edited):
    path = copy / name
    text = path.read_text(encoding="utf-8")
    assert text.count(typed) == 1
    path.write_text(text.replace(typed, edited), encoding="utf-8")
    errors = typed_errors(copy)
    assert errors and all(e.startswith(f"{name}: ") for e in errors)


def test_the_check_says_what_it_checked(capsys):
    assert cli_main(["report", "--check", "--root", str(REPO)]) == 0
    said = capsys.readouterr().out
    texts = [(REPO / n).read_text(encoding="utf-8") for n in report.DOCUMENTS]
    blocks = sum(len(report.BLOCK.findall(t)) for t in texts)
    assert said.startswith(f"[report] {blocks} generated blocks and ")
    assert "sentences that name a verdict in README.md, docs/REPORT.md and docs/RESULTS.md" in said


@pytest.mark.parametrize(
    "name, typed, edited",
    [
        (  # RESULTS' table of verdicts: H2a of Video_Games
            "docs/RESULTS.md",
            "SASRec-SS and gSASRec | supported | not supported | supported |",
            "SASRec-SS and gSASRec | supported | supported | supported |",
        ),
        ("README.md", "gSASRec over BERT4Rec are confirmed", "gSASRec over BERT4Rec are reversed"),
        ("docs/REPORT.md", "over BERT4Rec are confirmed**", "over BERT4Rec are reversed**"),
        ("docs/REPORT.md", "published gaps over BERT4Rec reverse.**", "published gaps hold.**"),
        ("docs/REPORT.md", "H1b holds on Video_Games and Steam.", "H1b holds on all datasets."),
        ("docs/REPORT.md", "so H2a is not supported there", "so H2a is supported there"),
        ("docs/RESULTS.md", "- **H2a: not supported.**", "- **H2a: supported.**"),
        ("docs/RESULTS.md", "G2 and G3 are **reversed**", "G2 and G3 are **confirmed**"),
        ("docs/RESULTS.md", "BERT4Rec, is confirmed on Movie", "BERT4Rec, is reversed on Movie"),
        # A sentence added with a verdict that no committed result gives.
        ("docs/REPORT.md", "These are context rows", "H1c is supported. These are context rows"),
    ],
)
def test_an_edited_verdict_fails_the_check(copy, capsys, name, typed, edited):
    """D102: the verdicts in the three documents follow from conclusions.csv and tests.csv."""
    path = copy / name
    text = path.read_text(encoding="utf-8")
    assert text.count(typed) == 1
    path.write_text(text.replace(typed, edited), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    assert name in capsys.readouterr().err


def test_an_edited_number_in_a_block_fails_the_check(copy, capsys):
    readme = copy / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert text.count("+34.3% (+32.4% to +36.2%)") == 1
    readme.write_text(text.replace("+34.3% (+32.4%", "+34.4% (+32.4%"), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    err = capsys.readouterr().err
    assert "-| SASRec-CE over SASRec-BCE | +34.4%" in err and "README.md (generated)" in err
    assert readme.read_text(encoding="utf-8").count("+34.4%") == 1  # the check writes nothing


@pytest.mark.parametrize(
    "name, said, edited",
    [
        ("README.md", "neither SASRec-CE nor gSASRec is separated", "only gSASRec is separated"),
        ("docs/REPORT.md", "1.2% on MovieLens-1M,", "1.3% on MovieLens-1M,"),
        ("docs/REPORT.md", "48.2% on Video_Games", "42.8% on Video_Games"),
        ("docs/REPORT.md", "13.3% on Steam", "13.4% on Steam"),
    ],
)
def test_what_the_temporal_split_says_is_generated(copy, capsys, name, said, edited):
    """The README's sentence on Steam, and the report's test targets outside the vocabulary."""
    path = copy / name
    text = path.read_text(encoding="utf-8")
    assert text.count(said) == 1
    path.write_text(text.replace(said, edited), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    assert f"{name} (generated)" in capsys.readouterr().err


def test_the_readmes_temporal_sentence_needs_two_tests_that_do_not_reject():
    r = report.Results(REPO)
    for a in ("sasrec-ce", "gsasrec"):
        row = r.test("temporal split", "F1", "steam", a, "bert4rec")
        row["status"] = "rejected"
        with pytest.raises(ValueError, match=f"{a} against BERT4Rec is rejected"):
            report.temporal_readme(r)
        row["status"] = "not rejected"


def test_a_changed_figure_value_fails_the_check(copy, capsys):
    data = copy / "results" / "report" / "differences.csv"
    lines = data.read_text(encoding="utf-8").splitlines(keepends=True)
    cells = lines[1].split(",")
    cells[4] = repr(float(cells[4]) + 1e-12)  # estimate
    data.write_text("".join([lines[0], ",".join(cells), *lines[2:]]), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    assert "results/report/differences.csv (generated)" in capsys.readouterr().err


@pytest.mark.parametrize("factor, status", [(1 + 4e-16, 0), (1 + 1e-9, 1)])
def test_the_check_reads_figure_values_to_a_relative_1e_12(copy, factor, status):
    """D003: on a Mac `analyze` changes about the last of 16 significant digits of some values
    of tests.csv, which the figure data copy; such a change passes, a larger one fails."""
    data = copy / "results" / "report" / "differences.csv"
    lines = data.read_text(encoding="utf-8").splitlines(keepends=True)
    cells = lines[1].split(",")
    changed = repr(float(cells[5]) * factor)  # the interval's lower end
    assert changed != cells[5]
    cells[5] = changed
    data.write_text("".join([lines[0], ",".join(cells), *lines[2:]]), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == status


def test_writing_restores_what_the_check_found(copy):
    readme = copy / "README.md"
    approved = readme.read_text(encoding="utf-8")
    readme.write_text(approved.replace("+34.3% (+32.4%", "+34.4% (+32.4%"), encoding="utf-8")
    (copy / "results" / "report" / "ndcg_per_seed.csv").unlink()
    assert cli_main(["report", "--root", str(copy)]) == 0
    assert readme.read_text(encoding="utf-8") == approved
    assert cli_main(["report", "--check", "--root", str(copy)]) == 0


def test_a_block_without_its_end_or_without_a_generator_is_an_error():
    generated = {"a": lambda: "x\n"}
    begin, end = "<!-- BEGIN generated:a -->\n", "<!-- END generated:a -->\n"
    assert report.fill(f"{begin}old\n{end}", generated, "doc") == f"{begin}x\n{end}"
    with pytest.raises(ValueError, match="do not each close"):
        report.fill("<!-- BEGIN generated:a -->\nold\n", generated, "doc")
    with pytest.raises(ValueError, match="no generator for block 'b'"):
        report.fill("<!-- BEGIN generated:b -->\n<!-- END generated:b -->\n", generated, "doc")


def test_the_figures_render_from_their_data(tmp_path):
    written = report.render(REPO / "results" / "report", tmp_path)
    assert sorted(p.name for p in written) == [
        "differences.svg", "ndcg_per_seed.svg", "rq4_recall.svg", "validation_curves.svg",
    ]  # fmt: skip
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert text.lstrip().startswith("<?xml") and "<dc:date>" not in text


def test_the_recall_figure_draws_every_search_point_of_every_arm():
    """F3 of the paper: recall@10 against efSearch and nprobe, one line per arm, from the arm
    means of results/rq4/points.csv as printed, the exact search left out."""
    data = report.figure_data(report.Results(REPO))["rq4_recall"]
    points = report.read(REPO / "results" / "rq4" / "points.csv")
    searched = {(p["dataset"], p["index"], p["param"], p["arm"]): p["recall@10_mean"]
                for p in points if p["index"] != "flat"}  # fmt: skip
    drawn = {(x["dataset"], x["index"], x["param"], x["arm"]): x["recall@10_mean"] for x in data}
    assert len(data) == len(drawn) == len(searched) and drawn == searched
    assert {x["arm"] for x in data} == set(report.RQ4_ARMS)
    assert {(x["dataset"], x["index"]) for x in data if x["primary"] == "True"} == {
        (d, k) for d in report.STUDIED for k in ("hnsw", "ivf")
    }


def test_the_figures_command_draws_the_same_figures_as_pdf(tmp_path):
    assert cli_main(["figures", "--root", str(REPO), "--out", str(tmp_path)]) == 0
    (tmp_path / "svg").mkdir()
    svg = report.render(REPO / "results" / "report", tmp_path / "svg")
    assert sorted(p.name for p in tmp_path.glob("*.pdf")) == sorted(
        p.with_suffix(".pdf").name for p in svg
    )
    for path in tmp_path.glob("*.pdf"):
        data = path.read_bytes()
        assert data.startswith(b"%PDF") and b"/CreationDate" not in data
    with pytest.raises(ValueError, match="figure format 'png'"):
        report.render(REPO / "results" / "report", tmp_path, "png")


PUBLISHED = REPO / "results" / "data" / "published_quality.csv"
OWN_ITEMS = {"ml-1m": 3416, "steam": 11961}


def test_ours_is_the_committed_arm_mean():
    """D082: `ours` is the arm's unrounded mean test NDCG@10 on leave-one-out with the order
    kept, as `arms.csv` holds it."""
    arms = {(a["dataset"], a["arm"]): a["test_ndcg@10_mean"]
            for a in report.read(REPO / "results" / "analysis" / "arms.csv")
            if (a["split"], a["shuffle"]) == ("loo", "none")}  # fmt: skip
    rows = report.read(PUBLISHED)
    assert rows
    for p in rows:
        assert p["ours"] == arms[p["dataset"], p["arm"]], (p["source"], p["model"])


def test_each_published_row_follows_the_inclusion_rule():
    """D082: the columns, the pinned versions and the role of every row."""
    versions = {"[3]": "arXiv 2207.07483v1", "[4]": "arXiv 2308.07192v1",
                "[5]": "arXiv 2309.07602v1", "HSTU": "arXiv 2402.17152v3",
                "eSASRec": "arXiv 2508.06450v1"}  # fmt: skip
    rows = report.read(PUBLISHED)
    assert list(rows[0]) == [
        "dataset", "arm", "model", "published", "ours", "role", "source", "version", "table",
        "split", "history_masking", "items", "training_negatives", "seeds",
    ]  # fmt: skip
    keys = [(p["source"], p["dataset"], p["model"]) for p in rows]
    assert len(keys) == len(set(keys))
    for p in rows:
        assert p["dataset"] in OWN_ITEMS and p["arm"] in report.ARM_NAMES, p
        assert p["version"] == versions[p["source"]] and 0 < float(p["published"]) < 1, p
        comparable = (
            p["source"] not in ("HSTU", "eSASRec")
            and p["split"] == "leave-one-out"
            and p["items"] != "not stated"
            and abs(int(p["items"]) / OWN_ITEMS[p["dataset"]] - 1) <= 0.01
        )
        assert p["role"] == ("comparable" if comparable else "context"), p


def test_the_published_table_has_a_line_per_row():
    text = report.published_table(report.Results(REPO))
    assert text.count("\n") == 2 + len(report.read(PUBLISHED))
    assert "| Steam | BERT4Rec | BERT4Rec | 0.0746 | 0.0718 | context |" in text


def test_signed_keeps_the_sign_of_a_nonzero_value_that_rounds_to_zero():
    values = (-1.9e-05, 0.0, 1.9e-05, -0.01344)
    assert [report.signed(v) for v in values] == ["-0.0000", "+0.0000", "+0.0000", "-0.0134"]


def test_small_rounds_an_upper_bound_up_to_two_significant_figures():
    values = ("6.913e-07", "3.05e-06", "2.47e-07", "0.0")
    assert [report.small(v) for v in values] == ["7.0e-07", "3.1e-06", "2.5e-07", "0"]


def test_every_block_renders_from_the_committed_results():
    """Blocks no committed document uses yet are still built from the committed files, so a
    change to those files cannot break them unseen."""
    prose = {"answer", "rq4-summary", "rq4-checks", "rq4-machine", "rq4-post-hoc",
             "temporal-readme", "temporal-targets"}  # fmt: skip
    for name, generate in report.blocks(report.Results(REPO)).items():
        text = generate()
        if name in prose:
            assert text.endswith(".\n") and text.count("\n") == 1, name
        else:
            assert text.startswith("|") and text.count("\n") >= 3, name
