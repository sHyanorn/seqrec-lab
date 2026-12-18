"""`seqrec report`: generated blocks, figure data and figures (D082)."""

import hashlib
import shutil
from pathlib import Path

import pytest

from seqrec.analysis import report
from seqrec.cli import main as cli_main

REPO = Path(__file__).resolve().parents[1]
# SHA-256 of the README's results table as approved at 550a72f, written by hand before the
# table was generated: the generator must give it byte for byte.
APPROVED_TABLE = "17a162e1af7d711066a7d9ea4817501706174c53003379ba2f12d68adaa4de6d"


@pytest.fixture
def copy(tmp_path):
    """The files `seqrec report` reads and writes, copied from the repository."""
    for name in ("README.md", "docs/REPORT.md"):
        if (REPO / name).exists():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, tmp_path / name)
    for name in ("analysis", "volume-g2f1edjgjj", "data", "report", "rq4"):
        shutil.copytree(REPO / "results" / name, tmp_path / "results" / name)
    return tmp_path


def test_the_committed_blocks_and_figure_data_follow_from_the_committed_results(capsys):
    assert cli_main(["report", "--check", "--root", str(REPO)]) == 0, capsys.readouterr().err


def test_the_readme_table_is_the_approved_one():
    table = report.results_table(report.Results(REPO))
    assert hashlib.sha256(table.encode()).hexdigest() == APPROVED_TABLE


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
    "figure, edited",
    [
        ("-1.7% (-4.6% to +1.2%)", "-1.8% (-4.6% to +1.2%)"),  # SASRec-CE, temporal split
        ("-1.9% (-3.8% to +0.1%)", "-1.9% (-3.8% to +0.2%)"),  # gSASRec, temporal split
        ("1.2% of the test targets on MovieLens-1M", "1.3% of the test targets on MovieLens-1M"),
        ("48.2% on Video_Games", "42.8% on Video_Games"),  # test targets outside the vocabulary
        ("13.3% on Steam", "13.4% on Steam"),
        ("0.40 on Steam", "0.60 on Steam"),  # Kendall's tau
        ("0.906 to 0.934", "0.906 to 0.943"),  # gSASRec on HNSW, post hoc
    ],
)
def test_the_readme_figures_beside_the_results_are_generated(copy, capsys, figure, edited):
    """The temporal split beside the leave-one-out results and the post hoc check beside RQ4's
    HNSW recall: each figure is in the README once, and an edit by hand fails the check."""
    readme = copy / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert text.count(figure) == 1
    readme.write_text(text.replace(figure, edited), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    assert "README.md (generated)" in capsys.readouterr().err


def test_a_changed_figure_value_fails_the_check(copy, capsys):
    data = copy / "results" / "report" / "differences.csv"
    lines = data.read_text(encoding="utf-8").splitlines(keepends=True)
    cells = lines[1].split(",")
    cells[4] = repr(float(cells[4]) + 1e-12)  # estimate
    data.write_text("".join([lines[0], ",".join(cells), *lines[2:]]), encoding="utf-8")
    assert cli_main(["report", "--check", "--root", str(copy)]) == 1
    assert "results/report/differences.csv (generated)" in capsys.readouterr().err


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
    prose = {"rq4-readme", "rq4-summary", "rq4-checks", "rq4-machine", "rq4-post-hoc",
             "temporal-readme"}  # fmt: skip
    for name, generate in report.blocks(report.Results(REPO)).items():
        text = generate()
        if name in prose:
            assert text.endswith(".\n") and text.count("\n") == 1, name
        else:
            assert text.startswith("|") and text.count("\n") >= 3, name
