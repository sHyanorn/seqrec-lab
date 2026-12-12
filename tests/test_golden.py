"""A1 to A5 give the same numbers as before the new arms (D088).

Each arm trains two epochs on planted data through the runner, reads the test split and
scores a fixed batch, on one thread with fp32 products at full precision. The values in
tests/golden/a1_a5.json were recorded at commit edcc08cd, before training batches and the
evaluator carried timestamps. `python tests/test_golden.py` records them again.

Metrics are compared exactly on a machine with the record's torch build and CPU instruction
set. Elsewhere they may differ by 1e-6, which is below the smallest change that one user's
rank can make: every recorded metric is a mean over the 243 evaluated users, and a move from
rank 19 to rank 20 changes a user's NDCG@20 by 1 / log2(20) - 1 / log2(21) = 0.0037, the
mean by 1.5e-5. So on no machine can one user's rank move among the first 20 unseen.

Losses and scores are compared within 1e-5 on every machine. With another instruction set
the sums inside a product run in another order: limited to AVX2, the machine that recorded
the values moved no loss or score by more than 5e-7 and no metric at all (D088). A change
that moves losses and scores by less than 1e-5 and no rank among the first 20 passes; D088
gives one.
"""

import hashlib
import json
import math
from pathlib import Path
from unittest import mock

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
SAMPLE = 37  # every 37th score of the item columns is kept
ALLOWED = {"loss": 1e-5, "scores_sample": 1e-5}  # absolute; every other value is a metric
USERS = 243  # evaluated users of the generated data, in validation and in test
SMALLEST_MOVE = (1 / math.log2(20) - 1 / math.log2(21)) / USERS  # one user, rank 19 to 20
METRIC_ELSEWHERE = 1e-6  # allowed on a machine other than the record's


def fixed_inputs(n_items: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, n_items + 1, (16, LENGTH), generator=g)
    ids[:8, :20] = 0  # left padding
    return ids


def measure(root: Path) -> dict:
    """Every arm's losses, validation and test metrics and scores, floats as hex."""
    runs, data = root / "runs", root / "data"
    build_log(planted_frame(users=300, p=0.5)).save(log_path(data, "ml-1m"))
    threads, precision = torch.get_num_threads(), torch.get_float32_matmul_precision()
    torch.set_num_threads(1)  # sums do not depend on how many cores the machine has
    torch.set_float32_matmul_precision("highest")
    out = {}
    try:
        # Training asks for the faster fp32 products of METHODS 5.1, which is a matter for the
        # hardware; here they stay exact, so the request is dropped.
        with mock.patch.object(torch, "set_float32_matmul_precision"):
            for arm, params in ARMS.items():
                cfg = RunConfig(
                    "golden", "ml-1m", "loo", arm, 3, "final", params=params, max_epochs=2,
                    max_len=LENGTH,
                )  # fmt: skip
                summary = run_mod.execute(cfg, runs, data, CPU, log=lambda _: None)
                tested = run_mod.test_run(cfg, runs, data, CPU, log=lambda _: None)
                run_dir = runs / "golden" / cfg.run_id
                epochs = [
                    json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()
                ]
                splits, _ = run_mod._prepare_splits(cfg, data)
                model = run_mod.ARMS[arm](cfg, splits.train, CPU)
                model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False))
                scores = model.score(fixed_inputs(splits.n_items))[:, : splits.n_items + 1]
                floats = {
                    "loss": [e["loss"] for e in epochs],
                    "val_ndcg@10": [e["val_ndcg@10"] for e in epochs],
                    "val_hr@10": [e["val_hr@10"] for e in epochs],
                    "start_reference": [summary["start_reference"]],
                    "best_val_ndcg@10": [summary["validation"]["ndcg@10"]],
                    "test": [tested["test"][k] for k in ("ndcg@10", "hr@10", "ndcg@20", "hr@20")],
                    "test_inputs_shuffled": [tested["test_inputs_shuffled"]["ndcg@10"]],
                    "scores_sample": scores[:, 1:].flatten()[::SAMPLE].tolist(),
                }
                out[arm] = {k: [float(x).hex() for x in v] for k, v in floats.items()} | {
                    "scores_shape": list(scores.shape),
                    "scores_dtype": str(scores.dtype),
                    "scores_sha256": hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
                }
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)
        load_splits.cache_clear()
    return out


def machine() -> dict:
    return {"torch": torch.__version__, "cpu": torch.backends.cpu.get_cpu_capability()}


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    return measure(tmp_path_factory.mktemp("golden"))


@pytest.mark.parametrize("arm", ARMS)
def test_arm_reproduces_the_recorded_values(arm, measured):
    record = json.loads(GOLDEN.read_text(encoding="utf-8"))
    recorded, got = record["arms"][arm], measured[arm]
    assert got.keys() == recorded.keys()
    assert (got["scores_shape"], got["scores_dtype"]) == (
        recorded["scores_shape"],
        recorded["scores_dtype"],
    )
    assert 10 * METRIC_ELSEWHERE < SMALLEST_MOVE
    floats = [k for k, v in recorded.items() if isinstance(v, list) and k != "scores_shape"]
    same_machine = machine() == record["machine"]
    far = {}
    for key in floats:
        assert len(got[key]) == len(recorded[key])
        pairs = zip(got[key], recorded[key], strict=True)
        worst = max(abs(float.fromhex(a) - float.fromhex(b)) for a, b in pairs)
        allowed = ALLOWED.get(key, 0.0 if same_machine else METRIC_ELSEWHERE)
        if worst > allowed:
            far[key] = worst
    same = got["scores_sha256"] == recorded["scores_sha256"]
    assert not far, (
        f"largest absolute differences beyond the allowance: {far}; scores bit for bit: "
        f"{same}; here {machine()}, recorded on {record['machine']}"
    )


def test_the_record_holds_the_evaluated_users_the_allowance_assumes():
    """Every recorded hit rate is a whole number of users out of USERS."""
    record = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for arm in ARMS:
        rates = record["arms"][arm]["val_hr@10"] + record["arms"][arm]["test"][1::2]
        for rate in map(float.fromhex, rates):
            assert abs(rate * USERS - round(rate * USERS)) < 1e-9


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
    record = {"commit": commit, "machine": machine(), "arms": arms}
    GOLDEN.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(f"recorded {len(arms)} arms at {commit}\n")
