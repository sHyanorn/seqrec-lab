import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_import_pins_triton_fp_fusion():
    """Importing the package fixes Triton's FMA fusion on, whatever the environment says (D037)."""
    env = os.environ | {"TRITON_DEFAULT_FP_FUSION": "0"}
    out = subprocess.run(
        [sys.executable, "-c", "import os, seqrec; print(os.environ['TRITON_DEFAULT_FP_FUSION'])"],
        env=env, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert out.stdout.strip() == "1"


# Runs the command line as if torch were not installed.
NO_TORCH = """
import importlib.abc, sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}")

sys.meta_path.insert(0, NoTorch())
from seqrec.cli import main
sys.exit(main())
"""


def without_torch(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", NO_TORCH, *args], cwd=REPO,
                          capture_output=True, text=True)  # fmt: skip


def test_analyze_and_report_check_run_without_torch(tmp_path):
    """The published numbers can be checked where torch is not installed (D099)."""
    volume = "results/volume-g2f1edjgjj"
    csvs = [f"{volume}/m3-{step}-{d}.csv" for d in ("ml-1m", "video-games", "steam")
            for step in ("tune", "final")]  # fmt: skip
    for args in (["analyze", *csvs, "--out-dir", str(tmp_path)], ["report", "--check"]):
        out = without_torch(args)
        assert out.returncode == 0, out.stderr


def test_commands_that_need_torch_name_the_extras_that_install_it():
    """Without torch, `compare`, `export-model`, `lists --model`, `run`, `test`, `tune` and
    `rq4 verify` exit with status 1 and name the two extras of the README, with no traceback."""
    plan = "configs/plans/m2-pilot.toml"
    rq4 = ["rq4", "verify", "results", "--prepared-stats", "stats.csv", "--out", "out.csv"]
    own = (["compare", "x.csv"], ["export-model", "x.csv"], ["lists", "x.csv", "--model", "als"])
    for args in (*own, ["run", plan], ["test", plan], ["tune", plan], rq4):
        out = without_torch(args)
        assert out.returncode == 1, out.stderr
        assert "Traceback" not in out.stderr, out.stderr
        assert "--extra cpu" in out.stderr and "--extra cu132" in out.stderr, out.stderr
