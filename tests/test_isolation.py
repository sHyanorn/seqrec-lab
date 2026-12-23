"""Static guard for METHODS 11.6: only approved code opens the sealed test split."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "seqrec"
ALLOWED = {
    ("eval/test_access.py", "read"),
    ("data/invariants.py", "check"),
    ("data/splits.py", "transform"),
}


def test_only_approved_modules_unseal_test_data():
    found = set()
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(SRC).as_posix()
        assert "_TestHandle__split" not in text, rel
        for purpose in re.findall(r"\.unseal\(\s*\"(\w+)\"\s*\)", text):
            found.add((rel, purpose))
        assert not re.search(r"\.unseal\(\s*[^\"\s)]", text), f"{rel}: unseal with a variable"
    assert found == ALLOWED


# `SplitSet.full` holds every complete sequence, test targets included, so reading it opens
# test data for structure (METHODS 11.6). Each allowed use is counted; a new one fails here.
FULL_USES = {
    "data/invariants.py": 3,  # invariant checks, one of them of a reader's own file (D106)
    "data/stats.py": 1,  # dataset statistics
    "data/store.py": 2,  # preprocessing checks, of the study's data and of a reader's own
    "runner/run.py": 3,  # data fingerprint in the manifest and before the test read;
    # item count for the test shuffle
}


def test_only_approved_code_reads_the_full_sequences():
    found = {}
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel == "data/splits.py":  # defines SplitSet and the shuffle transform
            continue
        uses = len(re.findall(r"\.full\b(?!\s*\()", path.read_text(encoding="utf-8")))
        if uses:
            found[rel] = uses
    assert found == FULL_USES


def test_the_scans_cover_the_rq4_code():
    """RQ4 reads validation data only (D084): its modules are scanned above, and none of them
    opens the test split or reads the full sequences."""
    rq4 = sorted((SRC / "rq4").glob("*.py"))
    assert {p.name for p in rq4} >= {"runs.py", "search.py", "latency.py"}
    assert set(rq4) <= set(SRC.rglob("*.py"))
    for path in rq4:
        text = path.read_text(encoding="utf-8")
        assert ".unseal(" not in text, path.name
        assert not re.search(r"\.full\b(?!\s*\()", text), path.name


def test_only_the_split_code_names_a_targets_time():
    """A6 reads timestamps (D088). The time of a validation or test target is kept in
    `EvalSplit.target_ts`, which only the code that builds and checks splits may name: no
    model, evaluator or runner module does. The runtime side is in test_times.py."""
    found = set()
    for path in SRC.rglob("*.py"):
        if "target_ts" in path.read_text(encoding="utf-8"):
            found.add(path.relative_to(SRC).as_posix())
    assert found == {"data/splits.py", "data/invariants.py"}
