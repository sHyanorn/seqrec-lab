"""A1 to A5 give the same numbers as before the new arms (D088).

Each arm trains two epochs on planted data through the runner, reads the test split and
scores a fixed batch, on one thread. The values in tests/golden/a1_a5.json were recorded
at commit edcc08cd, before training batches and the evaluator carried timestamps, and are
compared exactly: floats by their hexadecimal form, scores by the SHA-256 of their bytes.
`python tests/test_golden.py` records them again.
"""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from planted import planted_frame

from seqrec import models  # noqa: F401  registers the arms
from seqrec.data.preprocess import build_log
from seqrec.data.store import load_splits, log_path
from seqrec.runner import run as run_mod
from seqrec.runner.config import RunConfig

GOLDEN = Path(__file__).parent / "golden" / "a1_a5.json"
CPU = torch.device("cpu")
LENGTH = 50
ARMS = {
    "sasrec-bce": {"dim": 32},
    "sasrec-ce": {"dim": 32},
    "sasrec-ss": {"dim": 32, "negatives": 16},
    "gsasrec": {"dim": 32, "negatives": 16},
    "bert4rec": {"dim": 32, "heads": 2},
}
SAMPLE = 8  # scores also kept one by one, to show how far a mismatch is


def fixed_inputs(n_items: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, n_items + 1, (16, LENGTH), generator=g)
    ids[:8, :20] = 0  # left padding
    return ids


def measure(root: Path) -> dict:
    """Every arm's losses, validation and test metrics and scores, floats as hex."""
    runs, data = root / "runs", root / "data"
    build_log(planted_frame(users=300, p=0.5)).save(log_path(data, "ml-1m"))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # sums do not depend on how many cores the machine has
    out = {}
    try:
        for arm, params in ARMS.items():
            cfg = RunConfig(
                "golden", "ml-1m", "loo", arm, 3, "final", params=params, max_epochs=2,
                max_len=LENGTH,
            )  # fmt: skip
            summary = run_mod.execute(cfg, runs, data, CPU, log=lambda _: None)
            tested = run_mod.test_run(cfg, runs, data, CPU, log=lambda _: None)
            run_dir = runs / "golden" / cfg.run_id
            epochs = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
            splits, _ = run_mod._prepare_splits(cfg, data)
            model = run_mod.ARMS[arm](cfg, splits.train, CPU)
            model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False))
            scores = model.score(fixed_inputs(splits.n_items))[:, : splits.n_items + 1]
            flat = scores.flatten()
            step = len(flat) // SAMPLE
            floats = {
                "loss": [e["loss"] for e in epochs],
                "val_ndcg@10": [e["val_ndcg@10"] for e in epochs],
                "val_hr@10": [e["val_hr@10"] for e in epochs],
                "start_reference": [summary["start_reference"]],
                "best_val_ndcg@10": [summary["validation"]["ndcg@10"]],
                "test": [tested["test"][k] for k in ("ndcg@10", "hr@10", "ndcg@20", "hr@20")],
                "test_inputs_shuffled": [tested["test_inputs_shuffled"]["ndcg@10"]],
                "scores_sample": flat[::step][:SAMPLE].tolist(),
            }
            out[arm] = {k: [float(x).hex() for x in v] for k, v in floats.items()} | {
                "scores_shape": list(scores.shape),
                "scores_dtype": str(scores.dtype),
                "scores_sha256": hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
            }
    finally:
        torch.set_num_threads(threads)
        load_splits.cache_clear()
    return out


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    return measure(tmp_path_factory.mktemp("golden"))


@pytest.mark.parametrize("arm", ARMS)
def test_arm_reproduces_the_recorded_values(arm, measured):
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))["arms"][arm]
    got = measured[arm]
    far = {
        key: max(
            abs(float.fromhex(a) - float.fromhex(b)) for a, b in zip(got[key], want, strict=True)
        )
        for key, want in recorded.items()
        if isinstance(want, list) and key != "scores_shape" and got[key] != want
    }
    assert got == recorded, f"largest absolute differences: {far}"


if __name__ == "__main__":
    import subprocess
    import sys
    import tempfile

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        arms = measure(Path(tmp))
    GOLDEN.parent.mkdir(exist_ok=True)
    record = {"commit": commit, "torch": torch.__version__, "arms": arms}
    GOLDEN.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(f"recorded {len(arms)} arms at {commit}\n")
