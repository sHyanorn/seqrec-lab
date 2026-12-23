"""`seqrec lists` for a shop without a server: from a simple model of `compare` (D113) and from an
exported one, with what the command checks before it writes (D112, D114), and the warnings that
the three commands on one's own file share (D115)."""

import csv
import math
import re
import shlex
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import frame, random_frame
from serve_alone import event_id
from test_compare import DAY as FIRST
from test_compare import _compare, _histories, _questions, _run, _shop, shop  # noqa: F401  a fixture
from test_export_model import DAY, compared, export, five_core, orders, write  # noqa: F401

from seqrec.cli import main as cli_main
from seqrec.data.preprocess import build_log
from seqrec.runner import compare
from seqrec.runner import export_model as em
from seqrec.runner.lists import Exported


def apart(seed=1):
    """Twenty customers who buy five of eight items that no one else buys, and all of them one."""
    rng = np.random.default_rng(seed)
    picks = [(c, [0, *(1 + rng.choice(7, 4, replace=False))]) for c in range(20)]
    return [
        (f"m{c}", f"mini-{i}", DAY + 600 * c + 60 * n) for c, x in picks for n, i in enumerate(x)
    ]


def lists_of(*args, out="own/lists.csv"):
    """What the command writes, by customer."""
    assert cli_main(["lists", *map(str, args), "--out", str(out)]) == 0
    found = {}
    with open(out, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            assert int(row["rank"]) == len(found.setdefault(row["user"], [])) + 1
            found[row["user"]].append(row["item"])
    return found


# From a simple model


def by_hand(model, rows, core=5, since=0):
    """The lists written a second time: from rows (customer, item, seconds), with nothing of the
    package. The fit takes the rows from `since` on, and a list leaves out all that was bought."""
    fitted = [r for r in rows if r[2] >= since]
    pairs = five_core(fitted, core)
    items = sorted({i for _, i in pairs})
    known = set(items)

    def histories(rows):
        found = {}
        for u, i, _ in sorted(rows, key=lambda r: (r[0], r[2], event_id(*r[:2], r[2] * 1000))):
            if i in known and i not in found.setdefault(u, []):
                found[u].append(i)
        return found

    core_users = {u for u, _ in pairs}
    trained = {u: h for u, h in histories(fitted).items() if u in core_users}
    bought = Counter(i for h in trained.values() for i in h)
    after = Counter(p for h in trained.values() for p in zip(h, h[1:], strict=False))
    table = np.array([[i in h for i in items] for h in trained.values()], dtype=float)
    if model == "bm25":
        norm = 0.25 + 0.75 * table.sum(0) / table.sum(0).mean()
        idf = np.log(len(items)) - np.log(1 + table.sum(1))
        weight = 2.2 * table / (1.2 * norm + 1) * idf[:, None]
        near = weight.T @ weight
        for n, row in enumerate(near):
            nearest = sorted(range(len(items)), key=lambda j: (-round(row[j], 9), j))[:20]
            near[n, [j for j in range(len(items)) if j not in nearest]] = 0
    if model == "als":
        vectors = np.random.default_rng(1).random((len(items) + 1, 64))
        table = np.hstack([np.zeros((len(table), 1)), table])
        ridge = 0.05 * np.eye(64)
        for _ in range(15):
            users = np.linalg.solve(vectors.T @ vectors + ridge, (table @ vectors).T).T
            vectors = np.linalg.solve(users.T @ users + ridge, (table.T @ users).T).T

    def score(history):
        at = [items.index(i) for i in history]
        if model == "mostpop":
            return [bought[i] for i in items]
        if model == "transition":
            return [(after[history[-1], i], bought[i]) for i in items]
        if model == "bm25":
            return [round(s, 9) for s in near[at].sum(0)]
        user = np.linalg.solve(
            vectors.T @ vectors + ridge, vectors[[a + 1 for a in at[-50:]]].sum(0)
        )
        return (vectors[1:] @ user).tolist()

    found = {}
    for u, history in ({u: [] for u, _, _ in rows} | histories(rows)).items():
        if history or model == "mostpop":
            s = score(history)
            left = [
                n for n, i in enumerate(items) if i not in history and (model != "bm25" or s[n])
            ]
            best = sorted(left, key=lambda n: s[n], reverse=True)[:10]  # stable: ties by id
            found[u] = [items[n] for n in best]
    return found


@pytest.mark.parametrize("model", compare.SIMPLE)
@pytest.mark.parametrize("core, since", [(5, 0), (2, DAY + 86400 * 5)])
def test_a_simple_models_lists_are_those_counted_by_hand(tmp_path, monkeypatch, capsys, model,
                                                         core, since):  # fmt: skip
    """Customers outside the core among them, one who bought nothing known, one of more than 50
    items, and twenty who buy few items that no one else does."""
    monkeypatch.chdir(tmp_path)
    rows = [*orders(), *apart(), *((f"c{c}", f"sku-{n % 70}", DAY + 86400 * 9 + n)
                                     for c in range(8) for n in range(60 + c))]  # fmt: skip
    write("rows.csv", rows)
    more = ["--core", core, "--since", pd.Timestamp(since, unit="s")] if since else []
    found = lists_of("rows.csv", "--model", model, *more)
    assert found == by_hand(model, rows, core, since)
    said = capsys.readouterr().out
    assert ("stranger" in found) == (model == "mostpop") == ("have no list" not in said)
    if not since:
        few = sum(len(x) < 10 for x in found.values())
        assert few == (20 if model == "bm25" else 0)
        assert (f"; {few} of them get fewer" in said) == (few > 0)


@pytest.mark.parametrize("model", compare.SIMPLE)
def test_a_simple_models_lists_give_the_scores_of_compare(shop, model):  # noqa: F811
    """From the rows that `compare` trained on, each user's place of the validation item gives the
    NDCG@10 that it reported. Its ranks count ties against the item, so with ties it is lower."""
    frame = _shop(Path("secret-shop.csv"), random_frame(per_user=(14, 25)))
    assert _compare("--arms", model, "--validation-only") == 0
    summary = pd.read_json(_run(model, "s1") / "summary.json", typ="series")
    trained, asked, _ = _questions(frame)
    times = _histories(frame)
    rows = [(u, i, FIRST + times[u][i]) for u, h in trained.items() for i in h]
    assert len(five_core(rows)) == len(rows)
    write("trained.csv", rows)
    found = lists_of("trained.csv", "--model", model)
    places = [found[u].index(i) + 1 for u, (_, i) in asked.items() if i in found[u]]
    got = sum(1 / math.log2(p + 1) for p in places) / len(asked)
    told = summary["validation"]["ndcg@10"]
    assert told > 0
    assert got == pytest.approx(told, abs=1e-12) if model in ("bm25", "als") else got >= told


def test_the_command_that_compare_names_writes_the_lists(shop, capsys):  # noqa: F811
    """As it is printed, with the columns, the core and the day of the comparison."""
    text = Path("secret-shop.csv").read_text().replace("customer_id", "the buyer")
    Path("my shop.csv").write_text(text)
    flags = ["--user", "the buyer", "--core", "2", "--since", "2023-11-14"]
    arms = ["--arms", "sasrec-bce", "bm25", "als", "--max-epochs", "1"]
    assert cli_main(["compare", "my shop.csv", *flags, *arms]) == 0
    advice = Path("own/my shop/result.md").read_text().split("\n\n")[1]
    (command,) = re.findall(r"`(uv run seqrec lists .*?)`", advice)
    words = shlex.split(command)[3:]
    assert words[:2] == ["lists", "my shop.csv"] and set(flags) < set(words)
    assert cli_main(words) == 0 and Path("own/lists.csv").exists()
    assert compare.lists_command([Path("a.parquet")], {}, 5, None) == (
        "uv run --with pyarrow seqrec lists a.parquet --model")  # fmt: skip


def test_what_the_command_lacks_is_asked_for(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write("few.csv", orders()[:20])
    for args in (["few.csv"], ["export", "few.csv", "--core", "2"]):
        with pytest.raises(SystemExit):
            cli_main(["lists", *args])
        assert "takes the directory of export-model and your files, or" in capsys.readouterr().err
    assert cli_main(["lists", "few.csv", "--model", "als"]) == 1
    assert "0 items are left after the 5-core" in capsys.readouterr().err
    assert not Path("own/lists.csv").exists()


# From an exported model


@pytest.fixture(scope="module")
def exported(compared):  # noqa: F811
    with pytest.MonkeyPatch.context() as m:
        m.chdir(compared)
        return compared / export()[0]


@pytest.fixture
def here(exported, tmp_path, monkeypatch):
    """A copy of the exported directory and the shop's rows, in a directory of their own."""
    monkeypatch.chdir(tmp_path)
    Path("model").mkdir()
    for path in exported.iterdir():
        Path("model", path.name).write_bytes(path.read_bytes())
    write("rows.csv", orders())
    return orders()


@pytest.mark.parametrize("name", ["items.npy", "items.ids", "user_encoder.onnx", "golden.jsonl"])
def test_a_changed_or_missing_file_of_the_model_gives_no_list(here, capsys, name):
    def refused(says):
        assert cli_main(["lists", "model", "rows.csv"]) == 1
        said = capsys.readouterr().err.replace("\\", "/")
        assert said.startswith(f"[lists] model/{name} is {says}") and said.count("\n") == 1
        assert not Path("own/lists.csv").exists()

    path = Path("model", name)
    if name == "items.npy":  # as whole as before, with the vectors of two items exchanged
        vectors = np.load(path)
        vectors[[1, 2]] = vectors[[2, 1]]
        np.save(path, vectors)
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    refused("not the file that")
    path.unlink()
    refused("missing")


def test_the_share_of_known_rows_is_said_and_another_shop_is_warned_of(here, capsys):
    known = {i for _, i in five_core(here)}
    lists_of("model", "rows.csv")
    said = capsys.readouterr().out
    rows, users = [r for r in here if r[1] in known], {u for u, _, _ in here}
    assert f"] {len(rows):,} of {len(here):,} rows ({len(rows) / len(here):.1%}) are on" in said
    assert f"{len({u for u, _, _ in rows})} of {len(users)} customers bought one" in said
    assert "WARNING" not in said
    other = [(f"x{n % 30}", f"other-{n % 17}", DAY + n) for n in range(100)]
    for ours, warned in ((101, False), (99, True)):
        write("other.csv", other + [(f"x{n % 30}", "sku-01", DAY - n) for n in range(ours)])
        lists_of("model", "other.csv")
        last = capsys.readouterr().out.splitlines()[-1]
        assert ("WARNING: only 49.7% of the rows" in last) is warned
        assert ("may not be the shop it was trained on" in last) is warned
    write("other.csv", other)
    Path("own/lists.csv").unlink()
    assert cli_main(["lists", "model", "other.csv"]) == 1
    assert "Was it trained on this shop?" in capsys.readouterr().err
    assert not list(Path("own").glob("lists.csv*"))


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_a_stop_while_lists_are_written_leaves_the_earlier_file(here, monkeypatch, capsys, error):
    lists_of("model", "rows.csv")
    before, encode, calls = Path("own/lists.csv").read_bytes(), Exported.encode, []

    def stopped(self, history):
        calls.append(1)
        if len(calls) == 20:
            raise error
        return encode(self, history)

    monkeypatch.setattr(Exported, "encode", stopped)
    args = ["lists", "model", "rows.csv"]
    if isinstance(error, OSError):
        assert cli_main(args) == 1
        assert (
            "lists.csv is not written, and an earlier one is as it was" in capsys.readouterr().err
        )
    else:
        with pytest.raises(KeyboardInterrupt):
            cli_main(args)
    assert Path("own/lists.csv").read_bytes() == before and not list(Path("own").glob("*.part"))


@pytest.mark.parametrize("source", [["model"], ["--model", "mostpop"]])
def test_no_item_that_the_files_have_them_buying_is_listed(here, source):
    """Also none bought more than 500 events ago. The first customer bought all but twelve items
    then, the second only things that the model does not know since."""
    then = [("long", f"sku-{n:02d}", DAY + n) for n in range(28)]
    since = [("long", f"sku-{n % 3:02d}", DAY + 10**6 + n) for n in range(600)]
    lost = [("lost", "sku-01", DAY)] + [("lost", f"new-{n}", DAY + 1 + n) for n in range(600)]
    write("rows.csv", [*here, *then, *since, *lost])
    found = lists_of(*source, "rows.csv")
    bought = {(u, i) for u, i, _ in [*here, *then, *since, *lost]}
    assert not bought & {(u, i) for u, best in found.items() for i in best}
    assert len(found["long"]) == 10
    assert ("lost" in found) is (source != ["model"])  # the encoder read nothing it knows


# What the commands say of the file


def test_the_same_purchases_under_other_ids_are_other_rows():
    one, other = (build_log(frame([(f"u{x}", "a", 1), (f"u{x}", "b", 2)])) for x in "12")
    assert one.fingerprint() == other.fingerprint()
    assert em.other_rows(one, one) == "" and "NOTE" in em.other_rows(one, other)


def test_export_model_says_when_the_score_comes_from_other_rows(compared, monkeypatch, capsys):  # noqa: F811
    monkeypatch.chdir(compared)
    try:
        for same in (orders()[::-1], orders()[:-200]):  # turned round, or with fewer repeats
            write("shop.csv", same)
            export()
            assert "NOTE" not in capsys.readouterr().out
        rows = orders()[100:]
        write("shop.csv", rows)
        path, _ = export()
        held = [len({(u, i) for u, i, _ in r}) for r in (orders(), rows)]
        said = capsys.readouterr().out
        assert f"The comparison read {held[0]:,} purchases up to 2023-" in said
        assert f"and these are {held[1]:,} purchases up to 2023-" in said and held[1] < held[0]
        assert "NDCG@10" in said.split("NOTE")[0] and path.is_dir()
    finally:
        write("shop.csv", orders())


def test_the_three_commands_warn_of_returns_and_how_to_leave_them_out(tmp_path, monkeypatch,
                                                                      capsys):  # fmt: skip
    monkeypatch.chdir(tmp_path)
    rows = [("Customer ID", "sku", "timestamp", "Order Quantity")]
    rows += [(f"0{u}", i, t, -1 if n % 50 == 0 else n % 3) for n, (u, i, t) in enumerate(orders())]
    returned = sum(1 for r in rows[1:] if r[3] == -1)
    with open("shop.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    epochs = ["--max-epochs", "1", "--device", "cpu"]
    for args in (["compare", "shop.csv", "--arms", "sasrec-ce", "mostpop", *epochs],
                 ["export-model", "shop.csv", "--arm", "sasrec-ce", "--device", "cpu"],
                 ["lists", "shop.csv", "--model", "mostpop"]):  # fmt: skip
        assert cli_main(args) == 0
        said = capsys.readouterr().out
        assert f"WARNING: {returned} rows have a Order Quantity below 0." in said, args
    assert "WARNING" in Path("own/shop/result.md").read_text()
    exec(said.split("for example with pandas: ")[1].splitlines()[0], {"pd": pd})
    with open("kept.csv", encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [[str(x) for x in r] for r in rows if r[3] != -1]
    assert cli_main(["lists", "kept.csv", "--model", "mostpop"]) == 0
    assert "WARNING" not in capsys.readouterr().out
