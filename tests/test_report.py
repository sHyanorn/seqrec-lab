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
    for name in ("analysis", "runs", "data", "report"):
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


def test_a_changed_figure_value_fails_the_check(copy, capsys):
    data = copy / "results" / "report" / "differences.csv"
    lines = data.read_text(encoding="utf-8").splitlines(keepends=True)
    cells = lines[1].split(",")
    cells[4] = repr(float(cells[4]) + 1e-12)  # relative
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
        "differences.svg", "ndcg_per_seed.svg", "validation_curves.svg",
    ]  # fmt: skip
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert text.lstrip().startswith("<?xml") and "<dc:date>" not in text

