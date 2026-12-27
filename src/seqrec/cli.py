"""Command line: `seqrec compare FILE`, `seqrec export-model FILE...` and
`seqrec lists [EXPORT] FILE...` for one's own data, and for the study's
`seqrec data prepare`, `seqrec run|test|tune PLAN`, `seqrec seeds CSV`,
`seqrec anchors CSV`, `seqrec budget CSV`, `seqrec final-plan CSV`, `seqrec analyze CSV`,
`seqrec bootstrap DIR`, `seqrec report [--check]`, `seqrec figures --out DIR`, `seqrec export`,
`seqrec rq3 grid|run|analyze` and `seqrec rq4 verify|measure|latency|analyze`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from seqrec.analysis.families import A1, A2, A3, A4, A5, STUDIED
from seqrec.data.registry import (
    CORE_DATASETS,
    DATASETS,
    EXTENSION,
    EXTENSION_CAP_USD,
    FIRST_VOLUME_EXPORTS,
    OWN_SPLITS,
    RQ5_SEEDS,
)
from seqrec.runner.config import SIMPLE


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="seqrec")
    sub = parser.add_subparsers(dest="command", required=True)

    comp = sub.add_parser(
        "compare", help="train the study's losses on your own interactions and compare them"
    )
    comp.add_argument("file", type=Path, help="a CSV or Parquet file with a user, item and time")
    for role in ("user", "item", "time"):
        comp.add_argument(f"--{role}", metavar="COLUMN", help=f"the column of the {role}")
    comp.add_argument(
        "--arms", nargs="+", choices=[A2, A3, A1, A4, A5, *SIMPLE], default=[A2, A3, A1, *SIMPLE],
        help="default: full cross-entropy, sampled softmax, BCE with one negative, and five simple "
        "models: popularity, what followed the last item, BM25 between items, ALS, and EASE",
    )  # fmt: skip
    comp.add_argument("--seeds", nargs="+", type=_positive, default=[1], help="default: 1")
    comp.add_argument(
        "--settings", choices=[*STUDIED, "all"],
        help="whose tuned settings to use, or all: each loss keeps those of the three that score "
        "highest on validation; default: those of Video_Games",
    )  # fmt: skip
    comp.add_argument(
        "--core", type=int, choices=sorted(OWN_SPLITS.values()), default=5,
        help="train on users with N different items or more and items with N such users or more; "
        "the questions are the same for both; default: 5",
    )  # fmt: skip
    comp.add_argument("--since", metavar="DATE", help="leave out rows from before this day")
    comp.add_argument(
        "--max-epochs", type=_positive, metavar="N",
        help="the most epochs of a run; default: the study's 300 or 600, and 80 for a run that "
        "has not scored 1.5 times MostPop by then",
    )  # fmt: skip
    comp.add_argument(
        "--ce-chunk", type=_positive, metavar="N",
        help="full cross-entropy over N positions at a time: the same loss, less memory",
    )  # fmt: skip
    comp.add_argument(
        "--validation-only", action="store_true", help="read no test data, while settings change"
    )
    comp.add_argument("--dir", type=Path, help="default: own/<name of the file>")
    comp.add_argument("--device", default=None)

    model = sub.add_parser(
        "export-model",
        help="train on all orders the loss that was ahead on validation in compare, for a server",
    )
    model.add_argument(
        "file", type=Path, nargs="+", help="as for compare; the rows of several files are joined"
    )
    for role in ("user", "item", "time"):
        model.add_argument(f"--{role}", metavar="COLUMN", help=f"the column of the {role}")
    model.add_argument("--since", metavar="DATE", help="leave out rows from before this day")
    model.add_argument(
        "--dir", type=Path, help="the comparison's directory; default: own/<name of the first file>"
    )
    model.add_argument(
        "--arm", choices=[A2, A3, A1, A4], help="default: the one ahead on validation"
    )
    model.add_argument("--seed", type=int, help="default: the comparison's first")
    model.add_argument("--device", default=None)

    lists = sub.add_parser(
        "lists",
        help="ten items for each customer as a CSV, from what export-model wrote or a simple model",
    )
    lists.add_argument(
        "path", type=Path, nargs="+",
        help="the directory that export-model named at its end, then the files with your orders "
        "up to now; with --model the files alone",
    )  # fmt: skip
    lists.add_argument(
        "--model", choices=SIMPLE, help="fit this simple model of compare to the files"
    )
    lists.add_argument(
        "--core", type=int, choices=sorted(OWN_SPLITS.values()), help="with --model, as for compare"
    )
    lists.add_argument(
        "--since", metavar="DATE", help="with --model: fit it to the rows from this day on"
    )
    for role in ("user", "item", "time"):
        lists.add_argument(f"--{role}", metavar="COLUMN", help=f"the column of the {role}")
    lists.add_argument(
        "--anyway", action="store_true",
        help="write the lists of an exported model also where fewer than half of the rows are on "
        "items that it knows",
    )  # fmt: skip
    lists.add_argument(
        "--for-sale", type=Path, metavar="FILE",
        help="list only the items in the item column of this file, those you still sell",
    )  # fmt: skip
    lists.add_argument(
        "--out", type=Path, default=Path("own/lists.csv"), help="default: own/lists.csv"
    )

    data = sub.add_parser("data", help="download and preprocess datasets")
    data_sub = data.add_subparsers(dest="action", required=True)
    prep = data_sub.add_parser("prepare")
    prep.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(CORE_DATASETS),
        help="default: the three datasets of the analysis; MovieLens-20M and RQ4's large "
        "catalogue are prepared when named",
    )
    prep.add_argument("--data-dir", type=Path, default=Path("data"))
    prep.add_argument("--results-dir", type=Path, default=Path("results/data"))

    for name, text in (
        ("run", "train every pending run of a plan"),
        ("test", "read test data once for each trained final or anchor run of a plan"),
        ("tune", "run the Optuna studies of a tuning plan"),
    ):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("--runs-dir", type=Path, default=Path("runs"))
        cmd.add_argument("--data-dir", type=Path, default=Path("data"))
        cmd.add_argument("--device", default=None)
        if name == "test":
            _earlier_exports(cmd)
            cmd.add_argument(
                "--committed",
                type=Path,
                default=Path("results/runs"),
                help="batch files exported from this machine; a test read recorded there and "
                "not made in the runs directory stops the task, and a final plan needs its "
                "dataset's seeds-<dataset>.json there (D064)",
            )

    seeds = sub.add_parser("seeds", help="seed count from pilot validation scores (METHODS 7.5)")
    seeds.add_argument(
        "csv",
        type=Path,
        nargs="+",
        help="exported batch CSVs, e.g. results/volume-g2f1edjgjj/m2-pilot.csv; runs in a later "
        "file replace earlier runs with the same tag, dataset, split, shuffle and arm",
    )
    seeds.add_argument("--tag", default="sigma")
    seeds.add_argument("--dataset", default="ml-1m")
    seeds.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="use the runs with these seeds only and require them of every arm: 1 2 3 4 5 for "
        "the estimate after the first 5 final seeds (METHODS 7.5; final runs have --tag '')",
    )
    seeds.add_argument(
        "--write",
        type=Path,
        help="with --tag '' and --seeds: also write the estimate and the runs it rests on, "
        "which `seqrec test` requires before a final read, e.g. results/runs/seeds-<dataset>.json "
        "(D064)",
    )

    anchors = sub.add_parser("anchors", help="anchor runs against published bands (D032)")
    anchors.add_argument(
        "csv", type=Path, help="the anchor export, e.g. results/volume-g2f1edjgjj/m2-anchor.csv"
    )
    anchors.add_argument(
        "--pilot",
        type=Path,
        nargs="+",
        help="pilot exports, to compare limits (D033); as for seeds",
    )
    anchors.add_argument("--plan", type=Path, default=Path("configs/plans/m2-anchor.toml"))

    budget = sub.add_parser("budget", help="GPU-hour projection from the pilot (D034)")
    budget.add_argument(
        "csv",
        type=Path,
        nargs="+",
        help="pilot exports, e.g. results/volume-g2f1edjgjj/m2-pilot.csv; as for seeds",
    )
    budget.add_argument("--overview", type=Path, help="default: overview.csv next to the first")
    budget.add_argument("--seeds", type=int, help="default: the METHODS 7.5 rule on the pilot")

    ext = sub.add_parser(
        "extension-budget", help="re-projection of RQ4's large catalogue from its pilot (D085)"
    )
    ext.add_argument("pilot", type=Path, help="the pilot's batch file")
    ext.add_argument("--price", type=float, required=True, help="USD per hour, read just before")
    ext.add_argument(
        "--storage-price", type=float, required=True,
        help="network volume, USD per GB and month, read just before",
    )  # fmt: skip
    ext.add_argument(
        "--cap", type=float, default=EXTENSION_CAP_USD,
        help=f"USD; default the cap in force, {EXTENSION_CAP_USD:.2f} (D085)",
    )  # fmt: skip
    ext.add_argument("--dataset", default=EXTENSION[0], choices=EXTENSION)
    ext.add_argument(
        "--m2-pilot", type=Path, default=Path(FIRST_VOLUME_EXPORTS) / "m2-pilot.csv",
        help="the M2 pilot's batch file, with Video_Games' timing runs",
    )  # fmt: skip
    ext.add_argument(
        "--overview", type=Path, default=Path(FIRST_VOLUME_EXPORTS) / "overview.csv",
        help="the overview with Video_Games' M3 tuning and final batches",
    )  # fmt: skip

    analyze = sub.add_parser("analyze", help="the registered tests on final runs (METHODS 7, 8)")
    analyze.add_argument(
        "csv", type=Path, nargs="+", help="exported batches of final runs, after their test reads"
    )
    analyze.add_argument("--out-dir", type=Path, default=Path("results/analysis"))

    boot = sub.add_parser(
        "bootstrap", help="two-level bootstrap of F1 and F2 from kept test ranks (METHODS 7.6)"
    )
    boot.add_argument("batch_dir", type=Path, help="a tested batch's runs, e.g. runs/<batch>")
    boot.add_argument("--out", type=Path, required=True, help="the table of intervals")

    rep = sub.add_parser(
        "report", help="rewrite the generated blocks of the README and REPORT and the figures"
    )
    rep.add_argument("--root", type=Path, default=Path("."), help="the repository")
    rep.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail if a block, a data file or a verdict in the prose differs",
    )

    figs = sub.add_parser(
        "figures", help="draw the report's figures from their committed data into a directory"
    )
    figs.add_argument("--root", type=Path, default=Path("."), help="the repository")
    figs.add_argument("--format", choices=["svg", "pdf"], default="pdf")
    figs.add_argument("--out", type=Path, required=True, help="the directory to write into")

    final = sub.add_parser("final-plan", help="write a dataset's final-run plan (METHODS 5.5)")
    final.add_argument("csv", type=Path, help="tuning_best.csv, e.g. results/runs/tuning_best.csv")
    final.add_argument("--tuning-batch", required=True, help="the batch of the dataset's studies")
    final.add_argument("--dataset", required=True, choices=list(DATASETS))
    final.add_argument(
        "--seeds", type=int, required=True,
        help="leave-one-out seeds, 5 to 10; 5 for RQ4's large catalogue (D085)",
    )  # fmt: skip
    final.add_argument("--out", type=Path, required=True, help="the plan file, named <batch>.toml")

    proj = sub.add_parser("rq5-project", help="RQ5's re-projection (docs/RQ5-NEW-ARMS.md, 7)")
    proj.add_argument("--charges", type=float, required=True, help="USD of this part so far")
    proj.add_argument("--price", type=float, required=True, help="USD per hour, read just before")
    proj.add_argument(
        "--storage-price", type=float, required=True, help="USD per GB and month, read just before"
    )
    proj.add_argument("--cap", type=float, required=True, help="the cap of this part in USD")
    proj.add_argument(
        "--given-up", nargs="*", default=[], choices=list(RQ5_SEEDS),
        help="datasets given up by earlier amendments of D089",
    )  # fmt: skip
    proj.add_argument("--runs-dir", type=Path, default=Path("results/runs"))

    rq5 = sub.add_parser("rq5-plan", help="write a plan of RQ5 by rule (docs/RQ5-NEW-ARMS.md, 4)")
    rq5.add_argument("kind", choices=["pilot", "tune", "final"])
    rq5.add_argument("--dataset", choices=list(RQ5_SEEDS), help="for tune and final")
    rq5.add_argument(
        "--best", type=Path, default=Path("results/runs/tuning_best.csv"),
        help="tuning_best.csv with the dataset's studies (final)",
    )  # fmt: skip
    rq5.add_argument("--out-dir", type=Path, default=Path("configs/plans"))

    exp = sub.add_parser("export", help="aggregate finished runs into results/runs")
    exp.add_argument("--runs-dir", type=Path, default=Path("runs"))
    exp.add_argument("--out-dir", type=Path, default=Path("results/runs"))
    exp.add_argument(
        "--summaries-only",
        action="store_true",
        help="read no run directories; rewrite overview.csv and tuning_best.csv from the "
        "batch files in the output directory",
    )
    exp.add_argument(
        "--plan",
        type=Path,
        help="fail, writing nothing, unless every run of this plan is trained or given up "
        "(for a tuning plan: every study has reached its trial budget)",
    )
    exp.add_argument(
        "--check-reads",
        action="store_true",
        help="write nothing; fail if a batch file in the output directory records a test "
        "read that was not made in the runs directory",
    )
    exp.add_argument(
        "--written", type=Path, help="list the batch files written in this file, one per line"
    )
    _earlier_exports(exp)

    rq3 = sub.add_parser("rq3", help="efficiency sessions and decision rules (METHODS 9)")
    rq3_sub = rq3.add_subparsers(dest="action", required=True)
    grid = rq3_sub.add_parser("grid", help="write the session files of configs/rq3 by rule")
    grid.add_argument("--dir", type=Path, default=Path("configs/rq3"))
    grid.add_argument("--check", action="store_true", help="fail if a file differs from the rule")
    session = rq3_sub.add_parser("run", help="run or resume a session on this Pod")
    session.add_argument("session", type=Path, help="a session file in configs/rq3")
    session.add_argument("--out", type=Path, required=True, help="the session's directory")
    proof = rq3_sub.add_parser("proof", help="check a finished proof session (D073)")
    proof.add_argument("session_dir", type=Path)
    rq3_an = rq3_sub.add_parser("analyze", help="H3a, H3b and H3c from finished sessions")
    rq3_an.add_argument("sessions", type=Path, nargs="+", help="session directories")
    rq3_an.add_argument("--out-dir", type=Path, default=Path("results/rq3/analysis"))
    rq3_an.add_argument(
        "--f3", choices=["equivalent", "not-equivalent", "pending"], default="pending",
        help="the result of family F3, the quality half of H3c",
    )  # fmt: skip

    rq4 = sub.add_parser("rq4", help="approximate search on the final runs (METHODS 10, D084)")
    rq4_sub = rq4.add_subparsers(dest="action", required=True)
    for name, text in (
        ("verify", "check that each run reproduces: checkpoint, data, validation NDCG@10"),
        ("measure", "recall@10 and the NDCG change at every search point, per run"),
    ):
        cmd = rq4_sub.add_parser(name, help=text)
        cmd.add_argument("run_dirs", type=Path, nargs="+", help="final run directories")
        cmd.add_argument("--data-dir", type=Path, default=Path("data"))
        cmd.add_argument("--stats", type=Path, default=Path("results/data/stats.csv"))
        cmd.add_argument(
            "--prepared-stats", type=Path, required=True,
            help="stats.csv that `seqrec data prepare` wrote for the data in --data-dir",
        )  # fmt: skip
        cmd.add_argument("--out", type=Path, required=True, help="the CSV to write")
        cmd.add_argument("--threads", type=int, default=2, help="torch and faiss threads")
        if name == "measure":
            cmd.add_argument(
                "--save-dir", type=Path, help="write the indexes and latency queries here"
            )
    lat = rq4_sub.add_parser("latency", help="time the saved indexes at their primary points")
    lat.add_argument("--save-dir", type=Path, required=True)
    lat.add_argument("--out-dir", type=Path, required=True)
    lat.add_argument("--rounds", type=int, default=3)
    rq4_an = rq4_sub.add_parser("analyze", help="the hypothesis and the tables of results/rq4")
    rq4_an.add_argument("--rq4-dir", type=Path, default=Path("results/rq4"))
    rq4_an.add_argument("--runs-dir", type=Path, default=Path(FIRST_VOLUME_EXPORTS))
    rq4_an.add_argument("--out-dir", type=Path, default=Path("results/rq4"))

    args = parser.parse_args(argv)
    if args.command == "rq3":
        return _rq3(args)
    if args.command == "rq4":
        return _rq4(args)
    if args.command == "seeds" and args.write and (args.tag != "" or not args.seeds):
        parser.error("--write needs --tag '' and --seeds: the estimate after the first final seeds")
    if args.command == "data":
        from seqrec.data.prepare import prepare

        prepare(args.datasets, args.data_dir, args.results_dir)
        return 0
    if args.command in ("compare", "export-model"):
        return _own(args)
    if args.command == "lists":
        if not args.model and (len(args.path) < 2 or args.core or args.since):
            parser.error("lists takes the directory of export-model and your files, or your files "
                         "and --model, to which --core and --since belong")  # fmt: skip
        if args.model and _torch("lists") is None:
            return 1
        from seqrec.data.own import BadFile
        from seqrec.runner.lists import write_lists

        try:
            write_lists(args.path, args.out, _columns(args), args.model, args.core or 5, args.since,
                        args.anyway, args.for_sale)  # fmt: skip
        except BadFile as err:
            print(f"[lists] {err}", file=sys.stderr)
            return 1
        return 0
    if args.command in ("run", "test", "tune"):
        torch = _torch(args.command)
        if torch is None:
            return 1
        from seqrec import models  # noqa: F401  registers the arms
        from seqrec.runner.batch import run_batch, test_batch, tune_batch

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        step = {"run": run_batch, "test": test_batch, "tune": tune_batch}[args.command]
        more = {}
        if args.command == "test":
            more = {"earlier": _earlier(args), "committed": args.committed}
        failed = step(args.plan, args.runs_dir, args.data_dir, device, **more)
        return 1 if failed else 0
    if args.command in ("seeds", "anchors", "budget"):
        from seqrec.analysis.power import IncompleteRerun

        try:
            print(_analysis(args) + _free_plans(args))
        except IncompleteRerun as e:
            print(f"[{args.command}] {e}", file=sys.stderr)
            return 1
        return 0
    if args.command == "analyze":
        from seqrec.analysis.confirm import report as confirm_report

        print(confirm_report(args.csv, args.out_dir))
        return 0
    if args.command == "bootstrap":
        from seqrec.analysis.bootstrap import report as bootstrap_report

        print(bootstrap_report(args.batch_dir, args.out))
        return 0
    if args.command == "report":
        from seqrec.analysis.report import run as report_run

        diffs = report_run(args.root, args.check)
        for d in diffs:
            print(d, file=sys.stderr)
        if diffs:
            print(f"[report] {len(diffs)} difference(s) from the committed results; `seqrec "
                  "report` rewrites the blocks and data files, a sentence is edited by hand",
                  file=sys.stderr)  # fmt: skip
        return 1 if diffs else 0
    if args.command == "figures":
        from seqrec.analysis.report import FIGURES_DIR, render

        args.out.mkdir(parents=True, exist_ok=True)
        for path in render(args.root / FIGURES_DIR, args.out, args.format):
            print(path)
        return 0
    if args.command == "extension-budget":
        from seqrec.analysis.budget import extension_report

        text, within = extension_report(
            args.pilot, args.m2_pilot, args.overview, args.dataset, args.price,
            args.storage_price, args.cap,
        )  # fmt: skip
        print(text)
        return 0 if within else 1
    if args.command == "rq5-project":
        from seqrec.analysis import rq5_budget

        inputs = rq5_budget.read_inputs(
            args.runs_dir, args.charges, args.price, args.storage_price, args.cap,
            tuple(args.given_up),
        )  # fmt: skip
        print(rq5_budget.report(inputs))
        return 0 if rq5_budget.project(inputs)["within"] else 1
    if args.command == "rq5-plan":
        import csv

        from seqrec.runner import rq5_plans

        if args.kind == "pilot":
            name, text = "rq5-pilot", rq5_plans.pilot_plan()
        elif args.dataset is None:
            parser.error(f"rq5-plan {args.kind} needs --dataset")
        elif args.kind == "tune":
            name, text = f"rq5-tune-{args.dataset}", rq5_plans.tune_plan(args.dataset)
        else:
            with args.best.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            name, text = f"rq5-final-{args.dataset}", rq5_plans.final_plan(rows, args.dataset)
        (args.out_dir / f"{name}.toml").write_text(text, encoding="utf-8")
        return 0
    if args.command == "final-plan":
        import csv

        from seqrec.runner.final_plan import final_plan

        with args.csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        text = final_plan(rows, args.dataset, args.tuning_batch, args.seeds, args.out.stem)
        args.out.write_text(text, encoding="utf-8")
        return 0
    from seqrec.runner.export import export, summarize, unbacked_reads

    if args.check_reads:
        problems = unbacked_reads(args.out_dir, args.runs_dir)
        for p in problems:
            print(f"[export] {p}", file=sys.stderr)
        if problems:
            print(
                f"[export] {args.out_dir} records test reads made on another volume; move its "
                "batch files to results/<name>/ (D045)",
                file=sys.stderr,
            )
        return 1 if problems else 0
    if args.plan:
        from seqrec import models  # noqa: F401  registers the arms
        from seqrec.runner.batch import unfinished

        left = unfinished(args.plan, args.runs_dir)
        if left:
            print(f"[export] {args.plan.name}: {len(left)} not finished, e.g. {left[0]}",
                  file=sys.stderr)  # fmt: skip
            return 1
    if args.summaries_only:
        problems = summarize(args.out_dir, _earlier(args))
    else:
        problems = export(args.runs_dir, args.out_dir, _earlier(args), args.written)
    for p in problems:
        print(f"[export] {p}", file=sys.stderr)
    return 1 if problems else 0


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError(f"{text} is not 1 or more")
    return value


def _columns(args) -> dict[str, str | None]:
    return {role: getattr(args, role) for role in ("user", "item", "time")}


def _own(args) -> int:
    """`compare` and `export-model`, which read one's own files."""
    torch = _torch(args.command)
    if torch is None:
        return 1
    from seqrec import models  # noqa: F401  registers the arms
    from seqrec.data.own import BadFile
    from seqrec.runner.compare import Stop, compare
    from seqrec.runner.export_model import export_model

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    first = args.file if args.command == "compare" else args.file[0]
    out = args.dir or Path("own") / Path(first.name.removesuffix(".gz")).stem
    flags = _columns(args)
    try:
        if args.command == "export-model":
            export_model(args.file, out, device, flags, args.arm, args.seed, args.since)
            return 0
        return compare(
            args.file, out, device, flags, args.arms, args.seeds, args.settings, args.since,
            args.max_epochs, args.ce_chunk, args.validation_only, args.core,
        )  # fmt: skip
    except (Stop, BadFile) as err:
        print(f"[{args.command}] {err}", file=sys.stderr)
        return 1


def _rq3(args) -> int:
    if args.action == "grid":
        from seqrec.rq3.grid import write

        differ = write(args.dir, check=args.check)
        for name in differ:
            print(f"[rq3] {args.dir / name} differs from the rule", file=sys.stderr)
        return 1 if differ else 0
    if args.action == "run":
        from seqrec.rq3.session import Session, load_config

        print(Session(load_config(args.session), args.out).run())
        return 0
    if args.action == "proof":
        from seqrec.rq3.session import proof_problems

        problems = proof_problems(args.session_dir)
        for p in problems:
            print(f"[rq3] {p}", file=sys.stderr)
        print("proof: " + ("failed" if problems else "passed"))
        return 1 if problems else 0
    from seqrec.analysis.rq3 import analyze

    f3 = {"equivalent": True, "not-equivalent": False, "pending": None}[args.f3]
    print(analyze(args.sessions, args.out_dir, f3))
    return 0


def _rq4(args) -> int:
    if args.action == "analyze":
        from seqrec.analysis.rq4 import analyze

        print(analyze(args.rq4_dir, args.runs_dir, args.out_dir))
        return 0
    if args.action == "latency":
        from seqrec.rq4.latency import run_latency

        run_latency(args.save_dir, args.out_dir, args.rounds)
        return 0
    torch = _torch(f"rq4 {args.action}")
    if torch is None:
        return 1
    import faiss

    from seqrec.rq4.runs import measure_runs, verify_runs

    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    common = (args.run_dirs, args.data_dir, args.stats, args.prepared_stats, args.out)
    if args.action == "measure":
        measure_runs(*common, save_dir=args.save_dir)
        return 0
    failed = verify_runs(*common)
    for record in failed:
        print(f"[rq4] {record['run_id']} does not reproduce: {record}", file=sys.stderr)
    return 1 if failed else 0


def _torch(command: str):
    """torch, or None after saying how to install it: on Linux it comes with an extra."""
    try:
        import torch
    except ModuleNotFoundError:
        print(
            f"[{command}] needs torch, which is not installed; on Linux sync with "
            "`uv sync --locked --extra cpu`, or `--extra cu132` with an NVIDIA GPU",
            file=sys.stderr,
        )
        return None
    return torch


def _earlier_exports(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--earlier-exports",
        type=Path,
        nargs="*",
        help="directories of batch files exported from another machine, whose anchor reads "
        "count toward the limit of METHODS 11.5 and whose runs stay out of the summaries "
        "(default: results/laptop and every other directory under results/ but runs, data, "
        "env and analysis; give no directory for none)",
    )


def _earlier(args) -> list[Path]:
    from seqrec.runner.export import earlier_exports

    return earlier_exports() if args.earlier_exports is None else args.earlier_exports


def _free_plans(args) -> str:
    """A line on the free plans among the exports that `seeds`, `anchors` or `budget` read."""
    from seqrec.analysis.confirm import read_runs

    paths = args.csv if isinstance(args.csv, list) else [args.csv, *(args.pilot or [])]
    free = sorted({r["batch"] for r in read_runs(paths) if r.get("plan")})
    return f"\n{', '.join(free)}: a free plan, none of the study's (D125)" if free else ""


def _analysis(args) -> str:
    if args.command == "seeds":
        import json

        from seqrec.analysis.power import report, seed_record

        text = report(args.csv, args.tag, args.dataset, args.seeds)
        if args.write:
            record = seed_record(args.csv, args.dataset, args.seeds)
            args.write.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return text
    if args.command == "anchors":
        from seqrec.analysis.anchors import report as anchor_report

        return anchor_report(args.csv, args.plan, args.pilot)
    from seqrec.analysis.budget import report as budget_report

    overview = args.overview or args.csv[0].with_name("overview.csv")
    return budget_report(args.csv, overview, args.seeds)


if __name__ == "__main__":
    sys.exit(main())
