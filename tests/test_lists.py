"""`seqrec lists` for a shop without a server: from a simple model of `compare` (D113) and from an
exported one, with what the command checks before it writes (D112, D114), and the warnings that
the three commands on one's own file share (D115)."""

import csv
import json
import math
import re
import shlex
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import random_frame
from serve_alone import event_id
from test_compare import DAY as FIRST
from test_compare import (  # noqa: F401  a fixture
    _as_if_of,
    _compare,
    _histories,
    _questions,
    _run,
    _shop,
    shop,
)
from test_export_model import DAY, compared, export, five_core, orders, write  # noqa: F401

from seqrec.cli import main as cli_main
from seqrec.runner import compare
from seqrec.runner.config import WHOLE, load_plan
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


def by_hand(model, rows, core=5, since=0, setting=None, sold=None):
    """Each customer's items with their scores, the highest first, a second time: from rows
    (customer, item, seconds) and the numbers of the setting, with nothing of the package. The
    fit takes the rows from `since` on, and all that a customer bought is left out. With `sold`
    only these items are listed, and only they can be neighbours."""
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
        k1, b, neighbours = setting
        norm = 1 - b + b * table.sum(0) / table.sum(0).mean()
        idf = np.log(len(items)) - np.log(1 + table.sum(1))
        weight = (k1 + 1) * table / (k1 * norm + 1) * idf[:, None]
        near = weight.T @ weight * [sold is None or i in sold for i in items]
        for n, row in enumerate(near):
            nearest = sorted(range(len(items)), key=lambda j: (-round(row[j], 9), j))
            nearest = nearest[: int(min(neighbours, len(items)))]
            near[n, [j for j in range(len(items)) if j not in nearest]] = 0
    if model == "als":
        factors, regularization, alpha, rounds = setting
        vectors = np.random.default_rng(1).random((len(items) + 1, int(factors)))
        table = np.hstack([np.zeros((len(table), 1)), table])

        def fit(vectors, wanted):
            """The vector of one row: a purchase weighs alpha and every other item 1."""
            own = vectors.T @ (np.where(wanted, alpha, 1)[:, None] * vectors)
            own += regularization * np.eye(int(factors))
            return np.linalg.solve(own, alpha * vectors.T @ wanted)

        for _ in range(int(rounds)):
            users = np.array([fit(vectors, row) for row in table])
            vectors = np.array([fit(users, row) for row in table.T])

    if model == "ease":  # a ridge regression of each item on the others
        near = np.linalg.inv(table.T @ table + setting[0] * np.eye(len(items)))
        near = near / -np.diag(near)
        np.fill_diagonal(near, 0)

    def score(history):
        at = [items.index(i) for i in history]
        if model == "mostpop":
            return [bought[i] for i in items]
        if model == "transition":
            return [(after[history[-1], i], bought[i]) for i in items]
        if model in WHOLE:
            return [round(s, 9) for s in near[at].sum(0)]
        user = fit(vectors, np.isin(np.arange(len(vectors)), [a + 1 for a in at[-50:]]) * 1.0)
        return (vectors[1:] @ user).tolist()

    found = {}
    for u, history in ({u: [] for u, _, _ in rows} | histories(rows)).items():
        if history or model == "mostpop":
            s = score(history)
            left = [
                n
                for n, i in enumerate(items)
                if i not in history and (model not in WHOLE or s[n]) and (sold is None or i in sold)
            ]
            left.sort(key=lambda n: s[n], reverse=True)  # stable: ties by id
            found[u] = [(items[n], s[n]) for n in left]
    return found


NUMBER = r"(\d+(?:\.\d+)?)"
SETTING = {
    "bm25": rf"has the setting K1 {NUMBER}, B {NUMBER}, (\d+|all) neighbours",
    "als": f"has the setting {NUMBER} factors, regularization {NUMBER}, alpha {NUMBER}, "
    f"{NUMBER} rounds",
    "ease": f"has the setting lambda {NUMBER}",
}
NEAR = {"bm25": 1e-6, "als": 1e-6, "ease": 1e-5}  # fp32; the others count in whole numbers


def setting_said(text, model):
    """The numbers of the setting that `lists` names, nothing for a model that has none."""
    if model not in SETTING:
        assert "has the setting" not in text
        return None
    (found,) = re.finditer(SETTING[model], text)
    return [math.inf if x == "all" else float(x) for x in found.groups()]


def assert_same_lists(found, wanted, near=0.0):
    """Two items may change places if their scores by hand are less than `near` apart, which
    another processor's rounding can turn round."""
    assert found.keys() == wanted.keys()
    for user, got in found.items():
        score, best = dict(wanted[user]), wanted[user][:10]
        assert len(got) == len(best) == len(set(got)), user
        for item, (other, s) in zip(got, best, strict=True):
            assert item == other or abs(score[item] - s) < near, (user, got, best)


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
    said = capsys.readouterr().out
    wanted = by_hand(model, rows, core, since, setting_said(said, model))
    assert_same_lists(found, wanted, NEAR.get(model, 0))
    assert ("stranger" in found) == (model == "mostpop") == ("have no list" not in said)
    if not since:
        few = sum(len(x) < 10 for x in found.values())
        assert few == (20 if model in WHOLE else 0)
        assert (f"; {few} of them get fewer" in said) == (few > 0)


EACH = [(m, s) for m in compare.SIMPLE for s in compare.TRIED.get(m, [{}])]


@pytest.mark.parametrize("model, setting", EACH)
def test_a_simple_models_lists_give_the_scores_of_compare(shop, monkeypatch, model, setting):  # noqa: F811
    """With each setting: from the rows that `compare` trained on, each user's place of the
    validation item gives the NDCG@10 that it reported. Its ranks count ties against the item, so
    with ties it is lower."""
    if setting:
        monkeypatch.setitem(compare.TRIED, model, [setting])
    frame = _shop(Path("secret-shop.csv"), random_frame(per_user=(14, 25)))
    assert _compare("--arms", model, "--validation-only") == 0
    summary = pd.read_json(_run(model) / "summary.json", typ="series")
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
    assert got == pytest.approx(told, abs=1e-12) if model in NEAR else got >= told


@pytest.mark.parametrize("model", compare.TRIED)
@pytest.mark.parametrize("core", ["5", "2"])
def test_lists_take_the_setting_that_compare_kept(shop, capsys, model, core):  # noqa: F811
    """The one with the highest validation score, which alone read test data. Four shops, so that
    more than one setting is kept."""
    kept = set()
    for seed in range(1, 5):
        _shop(Path(f"{seed}.csv"), random_frame(seed=seed, per_user=(8, 25)))
        flags = ["--core", core]
        assert cli_main(["compare", f"{seed}.csv", "--arms", model, *flags]) == 0
        (run,) = load_plan(Path(f"own/{seed}/plan.toml")).runs
        runs = Path(f"own/{seed}/runs/compare")
        score = {p.parent.name: json.loads(p.read_text())["validation"]["ndcg@10"]
                 for p in runs.glob("*/summary.json")}  # fmt: skip
        assert len(score) == len(compare.TRIED[model])
        assert score[run.run_id] == max(score.values())
        assert [p.parent.name for p in runs.glob("*/test.json")] == [run.run_id]
        assert f"Validation chose {compare.setting(run)}." in capsys.readouterr().out
        lists_of(f"{seed}.csv", "--model", model, *flags)
        said = capsys.readouterr().out
        assert setting_said(said, model) == [float(x) for x in run.params.values()]
        assert f"NDCG@10 {score[run.run_id]:.4f}. `seqrec compare` chooses in the same way" in said
        kept.add(run.tag)
    assert len(kept) > 1


def test_of_equal_settings_both_commands_take_the_first(shop, monkeypatch, capsys):  # noqa: F811
    """With K1 0 the B changes nothing."""
    same = [dict(k1=0, b=b, neighbours=9) for b in (0.5, 0.25, 0.75)]
    monkeypatch.setitem(compare.TRIED, "bm25", same)
    assert _compare("--arms", "bm25") == 0
    assert "Validation chose K1 0, B 0.5, 9 neighbours." in capsys.readouterr().out
    lists_of("secret-shop.csv", "--model", "bm25")
    assert setting_said(capsys.readouterr().out, "bm25") == [0, 0.5, 9]


@pytest.mark.parametrize("model", compare.TRIED)
def test_where_nothing_can_be_chosen_the_first_setting_is_taken_and_said(
    tmp_path, monkeypatch, capsys, model
):
    """Every customer has one order."""
    monkeypatch.chdir(tmp_path)
    rows = [(u, i, DAY) for u, i, _ in orders()]
    write("once.csv", rows)
    found = lists_of("once.csv", "--model", model)
    said = capsys.readouterr().out
    first = [float(x) for x in compare.TRIED[model][0].values()]
    assert setting_said(said, model) == first
    assert "no customer has the three orders that a choice takes" in said
    assert_same_lists(found, by_hand(model, rows, setting=first), 1e-6)


def test_the_command_that_compare_names_writes_the_lists(shop, capsys):  # noqa: F811
    """As it is printed, with the columns, the core and the day of the comparison."""
    text = Path("secret-shop.csv").read_text().replace("customer_id", "the buyer")
    Path("my shop.csv").write_text(text)
    flags = ["--user", "the buyer", "--core", "2", "--since", "2023-11-14"]
    arms = ["--arms", "sasrec-bce", "bm25", "als", "--max-epochs", "1"]
    assert cli_main(["compare", "my shop.csv", *flags, *arms]) == 0
    advice = Path("own/my shop/result.md").read_text().split("\n|")[0]
    (command,) = re.findall(r"`(uv run seqrec lists .*?)`", advice)
    words = shlex.split(command)[3:]
    assert words[:2] == ["lists", "my shop.csv"] and set(flags) < set(words)
    assert cli_main(words) == 0 and Path("own/lists.csv").exists()
    assert compare.lists_command([Path("a.parquet")], {}, 5, None) == (
        "uv run --with pyarrow seqrec lists a.parquet --model")  # fmt: skip


def test_lists_of_ease_stop_at_300_000_items_with_the_reason(tmp_path, monkeypatch, capsys):
    """D127: before the fit, with the check of `compare`. A smaller model goes through."""
    monkeypatch.chdir(tmp_path)
    write("rows.csv", orders())
    _as_if_of(300_000, monkeypatch)
    assert cli_main(["lists", "rows.csv", "--model", "ease"]) == 1
    said = capsys.readouterr().err
    assert "ease may take 34" in said and "take another --model" in said
    assert not Path("own/lists.csv").exists()
    assert cli_main(["lists", "rows.csv", "--model", "bm25"]) == 0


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


@pytest.mark.parametrize("model", compare.SIMPLE)
def test_only_items_for_sale_are_listed_and_the_lists_stay_full(
    tmp_path, monkeypatch, capsys, model
):
    """D117. Two thirds of the items are gone. What is left is ranked as by hand, and BM25 looks for
    its neighbours among the items for sale, so nobody's list is shorter for it."""
    monkeypatch.chdir(tmp_path)
    rows = orders()
    write("rows.csv", rows)
    before = lists_of("rows.csv", "--model", model)
    items = sorted({i for _, i, _ in rows})
    sold = [i for n, i in enumerate(items) if n % 3 == 0]
    Path("sale.csv").write_text("name;SKU\n" + "".join(f"ring; {i} \n" for i in [*sold, "new-1"]))
    capsys.readouterr()
    found = lists_of("rows.csv", "--model", model, "--for-sale", "sale.csv")
    said = capsys.readouterr().out
    assert found.keys() == before.keys()
    assert {i for best in found.values() for i in best} <= set(sold)
    left = {u: set(sold) & {i for _, i in five_core(rows)} - {i for v, i, _ in rows if v == u}
            for u in found}  # fmt: skip
    assert all(len(best) == min(10, len(left[u])) for u, best in found.items())
    wanted = by_hand(model, rows, setting=setting_said(said, model), sold=set(sold))
    assert_same_lists(found, wanted, NEAR.get(model, 0))
    assert f"sale.csv: {len(sold) + 1} items for sale, 1 of them in no order" in said


@pytest.mark.parametrize("text, says", [
    ("name,price\nring,1\n", "no single item column"),
    ("sku\nother-1\n", "the model knows none of the 1 items for sale"),
    ("sku\n\n", "lists no item"),
    ("sku,name\nsku-01\n", "line 2: 1 fields, not 2"),
    ("sku\n1.2E+11\n", "line 2: the item .* a spreadsheet has rounded"),
    (None, "there is no file"),
])  # fmt: skip
def test_a_file_of_items_for_sale_that_cannot_be_used_gives_no_list(here, capsys, text, says):
    if text is not None:
        Path("sale.csv").write_text(text)
    for source in (["model"], ["--model", "mostpop"]):
        assert cli_main(["lists", *source, "rows.csv", "--for-sale", "sale.csv"]) == 1
        said = capsys.readouterr().err
        assert re.search(says, said) and "sale.csv" in said and said.count("\n") == 1
        assert not Path("own/lists.csv").exists()


def test_an_exported_models_lists_hold_only_items_for_sale(here, capsys):
    everything = lists_of("model", "rows.csv")
    sold = sorted({i for _, i in five_core(here)})[::2]
    write("sale.csv", [("x", i, 1) for i in sold])
    found = lists_of("model", "rows.csv", "--for-sale", "sale.csv")
    bought = {u: {i for v, i, _ in here if v == u} for u in found}
    assert found.keys() == everything.keys()
    for user, best in found.items():
        assert len(best) == min(10, len(set(sold) - bought[user])) and set(best) <= set(sold)
        kept = [i for i in everything[user] if i in sold]
        assert best[: len(kept)] == kept  # the order of the model, with the next ones after it
    write("sale.csv", [("x", "sku-01", 1)])  # who has bought it has no list left
    found = lists_of("model", "rows.csv", "--for-sale", "sale.csv")
    owners = {u for u, i, _ in here if i == "sku-01"}
    assert found and all(best == ["sku-01"] for best in found.values())
    assert owners and found.keys() == everything.keys() - owners
    said = capsys.readouterr().out
    assert f" 10 items for each of {len(found)} customers" in said
    assert f"] {len({u for u, _, _ in here} - found.keys())} customers have no list" in said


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


def test_the_share_of_known_rows_is_said_and_another_shop_gets_no_list(here, capsys):
    known = {i for _, i in five_core(here)}
    lists_of("model", "rows.csv")
    said = capsys.readouterr().out
    rows, users = [r for r in here if r[1] in known], {u for u, _, _ in here}
    assert f"] {len(rows):,} of {len(here):,} rows ({len(rows) / len(here):.1%}) are on" in said
    assert f"{len({u for u, _, _ in rows})} of {len(users)} customers bought one" in said
    before = Path("own/lists.csv").read_bytes()
    other = [(f"x{n % 30}", f"other-{n % 17}", DAY + n) for n in range(100)]
    write("other.csv", other + [(f"x{n % 30}", "sku-01", DAY - n) for n in range(99)])
    assert cli_main(["lists", "model", "other.csv"]) == 1
    said = capsys.readouterr().err
    assert said.startswith("[lists] only 49.7% of the rows are on items") and "--anyway" in said
    assert Path("own/lists.csv").read_bytes() == before
    assert len(lists_of("model", "other.csv", "--anyway")) == 30
    write("other.csv", other + [(f"x{n % 30}", "sku-01", DAY - n) for n in range(100)])
    assert len(lists_of("model", "other.csv")) == 30
    core = [(f"z{n // 10}", f"sku-1{n % 10}", DAY + n) for n in range(50)]
    write("few.csv", [(f"y{n}", f"sku-{n % 8}", DAY + n) for n in range(60)] + core)
    assert lists_of("few.csv", "--model", "mostpop") and "(45.5%)" in capsys.readouterr().out
    write("other.csv", other)
    before = Path("own/lists.csv").read_bytes()
    assert cli_main(["lists", "model", "other.csv", "--anyway"]) == 1
    assert "Was it trained on this shop?" in capsys.readouterr().err
    assert Path("own/lists.csv").read_bytes() == before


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


def test_export_model_tells_growth_from_purchases_that_are_gone(compared, monkeypatch, capsys):  # noqa: F811
    """Counted from the rows: a purchase is the first row of a customer and an item."""
    monkeypatch.chdir(compared)
    read = {(u, i) for u, i, _ in orders()}
    last = max(t for _, _, t in orders())
    week = [(f"c{n:02d}", f"new-{n % 3}", last + 60 * n) for n in range(1, 40)]
    noon = sorted(t for _, _, t in orders())[300]
    recent = [r for r in orders() if r[2] >= noon]

    def told(rows):
        write("shop.csv", rows)
        path, _ = export()
        assert path.is_dir()
        said = capsys.readouterr().out
        assert "NDCG@10" in said.split("purchases")[0]
        return [x for x in said.splitlines() if "purchases" in x]

    try:
        assert told(orders()[::-1]) == told(orders()[:-200]) == []  # turned round, fewer repeats
        assert told(recent) == []  # and only the latest rows
        for rows in (orders() + week, recent + week):
            (line,) = told(rows)
            more = len({(u, i) for u, i, _ in rows} - read)
            assert line.startswith(f"[export-model] {more} purchases more than the comparison read")
            assert more == 39 and ", up to 2023-" in line
        firsts = {}
        for u, i, t in sorted(orders(), key=lambda r: r[2]):
            firsts.setdefault((u, i), t)
        gone = [r for n, r in enumerate(orders()) if n % 9 == 0 and firsts[r[:2]] == r[2]]
        for rows, missing in (([r for r in orders() if r not in gone] + week, len(gone)),
                              ([(f"{u}x", i, t) for u, i, t in orders()], len(read))):  # fmt: skip
            (line,) = told(rows)
            assert "WARNING: the score above comes from other rows. " in line
            assert (
                f" {missing} of the {len(read)} purchases that the comparison read are not" in line
            )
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
