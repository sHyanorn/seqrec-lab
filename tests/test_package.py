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


def test_analyze_and_report_check_run_without_torch(tmp_path):
    """The published numbers can be checked where torch is not installed (D099)."""
    volume = "results/volume-g2f1edjgjj"
    csvs = [f"{volume}/m3-{step}-{d}.csv" for d in ("ml-1m", "video-games", "steam")
            for step in ("tune", "final")]  # fmt: skip
    code = """
import importlib.abc, sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}")

sys.meta_path.insert(0, NoTorch())
from seqrec.cli import main
sys.exit(main())
"""
    for args in (["analyze", *csvs, "--out-dir", str(tmp_path)], ["report", "--check"]):
        out = subprocess.run([sys.executable, "-c", code, *args], cwd=REPO, capture_output=True,
                             text=True)  # fmt: skip
        assert out.returncode == 0, out.stderr
