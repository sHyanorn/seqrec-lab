"""`seqrec export-model`: a comparison's model, written for a server (D105)."""

import copy
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import frame
from test_package import without_torch

from seqrec import models  # noqa: F401  registers the arms
from seqrec.cli import main as cli_main
from seqrec.data import own
from seqrec.data.own import by_event, event_id
from seqrec.data.store import load_splits
from seqrec.models.sasrec import SASRec
from seqrec.models.trainer import NeuralModel
from seqrec.runner import export_model as em

DAY = 1_700_000_000  # 2023-11-14, in seconds
SERVE = Path(__file__).with_name("serve_alone.py")
OUT = Path("own/shop")
STUB = {"customers": 0, "lists": 0, "largest_user_emb_difference": 0.0, "lists_that_differ": 0,
        "lists_with_a_swap": 0}  # fmt: skip


def orders(seed=0):
    """A shop's rows (customer, sku, time): orders of one to four lines with one time, items
    bought again, rare items, customers with one order, and one with hundreds of rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(50):
        t = 0
        for _ in range(rng.integers(4, 9)):
            t += int(rng.integers(1, 100)) * 3600
            for i in rng.choice(40, rng.integers(1, 5), replace=False):
                rows.append((f"c{c:02d}", f"sku-{i:02d}", DAY + t))
        if c % 5 == 0:
            rows.append((f"c{c:02d}", f"rare-{c // 10}", DAY + t + 7200))  # two customers each
    rows += [(f"once{c}", f"sku-{c:02d}", DAY + 3600 * c) for c in range(8)]
    rows += [("stranger", "rare-one", DAY + 60)]
    rows += [("c00", f"sku-{n % 3:02d}", DAY + 10**6 + 60 * n) for n in range(300)]
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("customer_id", "sku", "timestamp"), *rows])


@pytest.fixture(scope="module")
def compared(tmp_path_factory):
    """A directory with shop.csv and a finished comparison of it."""
    path, here = tmp_path_factory.mktemp("shop"), Path.cwd()
    write(path / "shop.csv", orders())
    with pytest.MonkeyPatch.context() as m:
        m.chdir(path)
        load_splits.cache_clear()
        arms = ["--arms", "sasrec-ce", "bert4rec", "mostpop", "--max-epochs", "2", "--device"]
        assert cli_main(["compare", "shop.csv", *arms, "cpu"]) == 0
        load_splits.cache_clear()
    assert Path.cwd() == here
    return path


@pytest.fixture
def shop(compared, monkeypatch):
    monkeypatch.chdir(compared)
    return orders()


def export(*files, arm="sasrec-ce", **more):
    """The directory written, and the trained model."""
    kept, fit = [], em.fit
    with pytest.MonkeyPatch.context() as m:
        m.setattr(em, "fit", lambda *a: kept.append(fit(*a)) or kept[0])
        paths = [Path(f) for f in files or ["shop.csv"]]
        path = em.export_model(paths, OUT, torch.device("cpu"), {}, arm, **more)
    return path, kept[0]


def manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def five_core(rows, k=5):
    """The (customer, sku) pairs left, counted without the package."""
    pairs = {(u, i) for u, i, _ in rows}
    while True:
        users, items = Counter(u for u, _ in pairs), Counter(i for _, i in pairs)
        kept = {(u, i) for u, i in pairs if users[u] >= k and items[i] >= k}
        if kept == pairs:
            return pairs
        pairs = kept


def assert_serves_the_same(path, model, rows, tmp_path, core=5):
    """The files, read by another process without torch and without this package, give every
    customer the list that the network gives for the row it was trained on. Raw ids are
    compared. A customer with more events than the encoder takes is left out."""
    write(tmp_path / "rows.csv", rows)
    args = [sys.executable, "-I", SERVE, path, tmp_path / "lists.json", tmp_path / "rows.csv"]
    ran = subprocess.run(args, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    lists = json.loads((tmp_path / "lists.json").read_text(encoding="utf-8"))
    pairs = five_core(rows, core)
    users, items = sorted({u for u, _ in pairs}), ["", *sorted({i for _, i in pairs})]
    ptr, seen, length = model.data.indptr.tolist(), model.data.items.tolist(), model.max_len
    assert len(ptr) == len(users) + 1
    differ, compared = [], 0
    for n, user in enumerate(users):
        got, events = lists[user]
        if events > manifest(path)["max_seq_len"]:
            continue
        compared += 1
        row = seen[ptr[n] : ptr[n + 1]]
        score = model.score(torch.tensor([([0] * length + row)[-length:]]))[0].numpy()
        if not em.same_list(score, [items.index(i) for i in got], em.top(score, row)):
            differ.append(user)
    assert compared > 40
    assert not differ, f"the lists of {len(differ)} of {compared} customers differ"


# The same model


def test_the_files_alone_give_the_lists_of_the_trained_network(shop, tmp_path):
    path, model = export()
    assert_serves_the_same(path, model, shop, tmp_path)
    found = manifest(path)["build"]["check"]
    assert found["lists_that_differ"] == 0 and found["largest_user_emb_difference"] <= em.TOLERANCE
    assert found["customers"] == len({u for u, _, _ in shop}) > found["lists"] > 50


def test_the_lists_are_those_of_a_server_and_need_no_torch(shop, tmp_path):
    """`seqrec lists` where torch is not installed, against `serve_alone.py`."""
    path, _ = export()
    rows = [("late", "sku-01", DAY), *shop]  # a customer whom the training did not know
    write(tmp_path / "rows.csv", rows)
    server = [sys.executable, "-I", SERVE, path, tmp_path / "lists.json", tmp_path / "rows.csv"]
    assert subprocess.run(server).returncode == 0
    out = tmp_path / "new" / "lists.csv"
    args = ["lists", path.resolve(), tmp_path / "rows.csv", "--out", out]
    ran = without_torch([str(a) for a in args])
    assert ran.returncode == 0, ran.stderr
    assert "1 customers have no list: the model knows none of their latest items" in ran.stdout
    found = {}
    with out.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            assert int(row["rank"]) == len(found.setdefault(row["user"], [])) + 1
            found[row["user"]].append(row["item"])
    wanted = json.loads((tmp_path / "lists.json").read_text(encoding="utf-8"))
    assert found == {user: ten for user, (ten, _) in wanted.items()}
    assert "late" in found and "stranger" not in found
    ran = without_torch(["lists", str(tmp_path), str(tmp_path / "rows.csv")])
    assert ran.returncode == 1 and "no directory that `seqrec export-model` wrote" in ran.stderr


def ids_one_row_off(m):
    dump = em._dump

    def shifted(path, text):
        if path.name == "items.ids":
            lines = text.splitlines(keepends=True)
            text = "".join(lines[1:] + lines[:1])
        dump(path, text)

    m.setattr(em, "_dump", shifted)


def positions_one_off(m):
    write_encoder = em.write_encoder

    def rolled(encoder, window, path):
        encoder = copy.deepcopy(encoder)
        encoder.net.position.weight.data = encoder.net.position.weight.data.roll(1, 0)
        write_encoder(encoder, window, path)

    m.setattr(em, "write_encoder", rolled)


def latest_of_a_repeated_item(m):
    def forward(self, item_seq):
        place = torch.arange(1, item_seq.shape[1] + 1)
        later = (item_seq[:, :, None] == item_seq[:, None, :]) & (place[:, None] < place)
        keep = (item_seq > 0) & (item_seq <= self.n_items) & ~later.any(-1)
        last = (place * keep).topk(self.length, dim=1).values.flip(1)
        ids = torch.where(last > 0, item_seq.gather(1, (last - 1).clamp(min=0)), 0)
        return self.net(ids)[:, -1] * (ids[:, -1:] > 0)

    m.setattr(em.Encoder, "forward", forward)


def equal_times_in_the_order_of_the_file(m):
    m.setattr(own, "by_event", lambda df: df)


FAULTS = [ids_one_row_off, positions_one_off, latest_of_a_repeated_item]


@pytest.mark.parametrize("fault", FAULTS)
def test_the_command_keeps_no_files_with_a_fault(shop, monkeypatch, fault):
    fault(monkeypatch)
    before = set((OUT / "export").glob("*/"))
    with pytest.raises(em.Stop, match="do not give the trained network's lists"):
        export()
    assert set((OUT / "export").glob("*/")) == before


@pytest.mark.parametrize("fault", [*FAULTS, equal_times_in_the_order_of_the_file])
def test_the_files_alone_show_a_fault(shop, tmp_path, monkeypatch, fault):
    """Each fault with the command's own check switched off. That check cannot see the last
    one, since it takes the order of equal times from the function that is broken."""
    fault(monkeypatch)
    if fault in FAULTS:
        monkeypatch.setattr(em, "check", lambda *a: STUB)
    path, model = export()
    with pytest.raises(AssertionError, match="customers differ"):
        assert_serves_the_same(path, model, shop, tmp_path)


def test_lists_may_swap_only_items_whose_scores_nearly_tie():
    score = np.array([0, 5, 4, 4 - 0.9e-4, 3, 3 - 1.1e-4], dtype=np.float64)
    assert em.same_list(score, [1, 2, 3], [1, 2, 3])
    assert em.same_list(score, [1, 3, 2], [1, 2, 3])  # 0.9e-4 apart
    assert em.same_list(score, [1, 3], [1, 2])  # also where the list ends between them
    assert not em.same_list(score, [1, 5], [1, 4])  # 1.1e-4 apart
    assert not em.same_list(score, [2, 1], [1, 2])
    assert not em.same_list(score, [2, 2], [2, 3])  # one item twice
    assert not em.same_list(score, [1, 2], [1, 2, 3])


def test_a_list_holds_the_highest_scores_without_the_history():
    score = np.arange(20, dtype=np.float32)
    score[[3, 4]] = 30
    assert em.top(score, [19, 17, 19]) == [3, 4, 18, 16, 15, 14, 13, 12, 11, 10]
    assert score[19] == 19  # the caller's array stays


def test_the_encoder_reads_what_training_would_have_kept():
    """Unknown ids out, the earliest of a repeated item, the last of what remains."""
    torch.manual_seed(0)
    n, length, window = 30, 6, 24
    net = SASRec(n, length, 8, 1, 1, 0.0, True).eval()
    encoder, rng = em.Encoder(net, n, length).eval(), np.random.default_rng(0)
    for size in [0, 1, *rng.integers(2, window + 1, 60).tolist()]:
        history = rng.integers(1, n + 8, size).tolist()
        shown = []
        for i in history:
            if i <= n and i not in shown:
                shown.append(i)
        shown = shown[-length:]
        assert em.read_by_training(history, n, length) == shown
        with torch.no_grad():
            got = encoder(torch.tensor([[0] * (window - size) + history]))[0]
            want = net(torch.tensor([[0] * (length - len(shown)) + shown]))[0, -1]
        assert torch.equal(got, want if shown else torch.zeros(8))
    assert not encoder(torch.tensor([[0] * (window - 2) + [n + 1, n + 1]])).any()


# What it learns from


def test_event_ids_are_those_of_the_server():
    assert event_id("u", "i", 1) == 0x34D8A4C785E89872  # recserve's TestEventID
    assert event_id("ab", "c", 1) != event_id("a", "bc", 1)


def test_equal_times_get_one_order_whatever_the_file_has():
    rows = [("a", "x", 5), ("a", "y", 5), ("a", "z", 5), ("a", "w", 1), ("b", "x", 5)]
    ids = {i: event_id("a", i, 5) for i in "xyz"}
    for order in (rows, rows[::-1]):
        df = by_event(frame(order)).sort_values(["user", "ts", "row"])
        assert df["item"].tolist() == ["w", *sorted("xyz", key=ids.get), "x"]


def test_nothing_is_held_out_and_the_order_of_the_file_changes_nothing(shop):
    path, model = export()
    assert len(model.data.items) == len(five_core(shop))
    assert manifest(path)["build"]["rows"] == len(five_core(shop))
    write("turned.csv", shop[::-1])
    assert export("turned.csv")[0] == path


def test_several_files_are_one(shop):
    rows = sorted(shop, key=lambda r: r[2])
    write("old.csv", rows[:400])
    write("new.csv", rows[400:])
    assert export("old.csv", "new.csv")[0] == export()[0]


def test_the_cut_off_is_the_latest_time_that_the_files_or_the_comparison_read(shop, capsys):
    rows = sorted(shop, key=lambda r: r[2])
    write("old.csv", rows[:400])
    path, _ = export("old.csv")
    build = manifest(path)["build"]
    assert build["newest_ts"] == rows[399][2] * 1000 < build["comparison_newest_ts"]
    assert manifest(path)["train_cutoff_ts"] == build["comparison_newest_ts"]
    assert "the comparison, which chose the loss, read rows up to 2023-" in capsys.readouterr().out
    write("later.csv", [*shop, ("c01", "sku-01", rows[-1][2] + 60)])
    path, _ = export("later.csv")
    assert manifest(path)["train_cutoff_ts"] == (rows[-1][2] + 60) * 1000


def test_what_has_no_vector_is_counted(shop, capsys):
    export()
    items, without = {i for _, i, _ in shop}, {i for _, i, _ in shop if i.startswith("rare")}
    rows = sum(i in without for _, i, _ in shop) / len(shop)
    assert (
        f"{len(without)} of {len(items)} items have no vector, {len(without) / len(items):.1%} "
        f"of the items and {rows:.1%} of the rows; 1 of {len({u for u, _, _ in shop})} customers"
    ) in capsys.readouterr().out


def test_a_stopped_command_goes_on_and_gives_the_same_files(shop, monkeypatch, capsys):
    choice, epoch_of = em.choice, NeuralModel.train_epoch
    monkeypatch.setattr(em, "choice", lambda *a: (choice(*a)[0], 4))
    whole, _ = export()
    assert "going on" not in capsys.readouterr().out
    assert not list(whole.parent.glob("*.pt"))

    def stopped(self, train, epoch):
        if epoch == 2:
            raise KeyboardInterrupt
        return epoch_of(self, train, epoch)

    with monkeypatch.context() as m:
        m.setattr(NeuralModel, "train_epoch", stopped)
        with pytest.raises(KeyboardInterrupt):
            export()
    trained = []
    monkeypatch.setattr(NeuralModel, "train_epoch",
                        lambda self, *a: trained.append(a[1]) or epoch_of(self, *a))  # fmt: skip
    assert export()[0] == whole  # named after the checksums of its files
    assert trained[-2:] == [2, 3] and "going on after epoch 2" in capsys.readouterr().out


def test_the_state_of_another_run_is_not_gone_on_with(shop, monkeypatch, capsys):
    whole, _ = export()
    kept = whole.parent / f"{next(OUT.glob('runs/compare/sasrec-ce-*')).name}.pt"
    torch.save({"run": ["another"]}, kept)
    assert export()[0] == whole and "going on" not in capsys.readouterr().out


def test_it_trains_on_the_core_of_the_comparison(shop, tmp_path, monkeypatch, capsys):
    flags = ["--arms", "sasrec-ce", "--core", "2", "--max-epochs", "2", "--validation-only"]
    assert cli_main(["compare", "shop.csv", "--dir", "two", *flags]) == 0
    monkeypatch.setattr(f"{__name__}.OUT", Path("two"))
    path, model = export()
    assert manifest(path)["build"]["core"] == 2
    left, five = five_core(shop, 2), five_core(shop)
    assert manifest(path)["item_count"] == len({i for _, i in left}) > len({i for _, i in five})
    assert manifest(path)["build"]["customers"] == len({u for u, _ in left})
    assert "after the 2-core" in capsys.readouterr().out
    assert_serves_the_same(path, model, shop, tmp_path, core=2)


def test_the_seed_changes_the_model_and_one_seed_gives_one(shop):
    first, _ = export()
    assert export()[0] == first
    second, _ = export(seed=2)
    assert second != first and manifest(second)["build"]["seed"] == 2


# What it refuses


def _refused(*args, capsys, arm=("--arm", "sasrec-ce")):
    assert cli_main(["export-model", *args, *arm, "--device", "cpu"]) == 1
    return capsys.readouterr().err


def scored(tmp_path, validation, test):
    """A copy of the comparison in which the arms have these scores."""
    out = tmp_path / f"{len(list(tmp_path.iterdir()))}"
    shutil.copytree(OUT, out, ignore=shutil.ignore_patterns("data", "export"))
    for scores, name, key in (
        (validation, "summary.json", "validation"),
        (test, "test.json", "test"),
    ):
        for arm, score in scores.items():
            (path,) = out.glob(f"runs/compare/{arm}-*/{name}")
            kept = json.loads(path.read_text(encoding="utf-8"))
            kept[key]["ndcg@10"] = score
            path.write_text(json.dumps(kept), encoding="utf-8")
    return out


def test_the_arm_exported_is_the_one_ahead_on_validation(shop, tmp_path):
    """And not the one that the test data, which judge it, put first (D119)."""
    ce, others = {"sasrec-ce": 0.5}, {"bert4rec": 0.3, "mostpop": 0.2}
    said = []
    out = scored(tmp_path, ce | others, {"sasrec-ce": 0.1} | others)
    assert em.choice(out, None, said.append)[0].arm == "sasrec-ce"
    assert said[0].startswith("SASRec-CE, NDCG@10 0.5000 on validation and 0.1000 on test data, ")
    out = scored(tmp_path, {"sasrec-ce": 0.1} | others, ce | others)
    with pytest.raises(em.Stop, match="BERT4Rec was ahead on validation, NDCG@10 0.3000, and can"):
        em.choice(out, None, said.append)


def test_an_arm_that_is_no_product_of_vectors_is_named_with_the_best_that_is(
    shop, tmp_path, capsys
):
    for best in ("mostpop", "bert4rec"):
        rest = {"mostpop": 0.1, "bert4rec": 0.1, "sasrec-ce": 0.2}
        out = scored(tmp_path, rest | {best: 0.5}, {})
        said = _refused("shop.csv", "--dir", str(out), arm=(), capsys=capsys)
        assert "was ahead on validation, NDCG@10 0.5000, and cannot be exported" in said
        why = em.BIAS if best == "bert4rec" else "`uv run seqrec lists shop.csv --model mostpop` w"
        assert why in said and "SASRec-CE, 0.2000: --arm sasrec-ce" in said


def test_a_comparison_that_is_missing_or_unfinished_is_asked_for(shop, tmp_path, capsys):
    assert "holds no comparison" in _refused("shop.csv", "--dir", str(tmp_path), capsys=capsys)
    said = _refused("shop.csv", arm=("--arm", "gsasrec"), capsys=capsys)
    assert "has no scores of gsasrec, only of " in said
    plan = OUT / "plan.toml"
    now = plan.read_text()
    plan.write_text(now.replace('split = "orders5"', 'split = "loo"'))
    try:
        assert "as an earlier version did (D106)" in _refused("shop.csv", capsys=capsys)
    finally:
        plan.write_text(now)
    summary = next(OUT.glob("runs/compare/bert4rec-*/summary.json"))
    summary.rename(summary.with_name("away"))
    try:
        assert "has not finished" in _refused("shop.csv", capsys=capsys)
    finally:
        summary.with_name("away").rename(summary)


def test_a_file_that_gives_no_list_is_refused(shop, capsys):
    few = [(f"c{c}", f"sku-{i}", DAY + 60 * i) for c in range(6) for i in range(8)]
    write("few.csv", few)
    assert "8 items are left" in _refused("few.csv", "--dir", str(OUT), capsys=capsys)
    assert "there is no file gone.csv" in _refused("gone.csv", "--dir", str(OUT), capsys=capsys)
    write("broken.csv", [(u, i.replace("sku-01", "sku\n01"), t) for u, i, t in shop])
    assert "holds a line break" in _refused("broken.csv", "--dir", str(OUT), capsys=capsys)
