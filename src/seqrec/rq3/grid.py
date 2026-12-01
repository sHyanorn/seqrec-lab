"""The session files of RQ3, written by rule into `configs/rq3/` (D078, D079).

`h3.toml` holds the 15 comparisons of the decision rules (METHODS 9.3, 9.4). `grid.toml` holds
the descriptive cells: one-factor sweeps around the H3b workload in which every level of
METHODS 9.1 appears at least once. `cool.toml` holds the four base cells measured from a cool
start. `proof.toml` and `proof-cool.toml` run every code path once on a new Pod with short
windows; no rule reads them. The files are generated, committed and checked by a test, and
never edited by hand or on the Pod.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from seqrec.analysis.rq3 import H3A_CONFIGS, H3B_SIZES, H3C_NAME, h3a_name, h3b_name
from seqrec.rq3.workload import BACKENDS, FUSED, MODELS, Cell, ce_form

SIZES = (3_416, 13_047, 18_345, 25_600, 100_000)  # METHODS 9.1
LENGTHS = (50, 100, 200, 400, 800)
DIMS = (64, 128)
SWEEP_LENGTHS = (50, 200, 800)  # shortest, H3 length, longest
BASE = Cell()  # the H3b workload at N = 25,600: bf16, default backend, padding mask
HEADER = "# Written by `seqrec rq3 grid` from seqrec/rq3/grid.py; do not edit (D079).\n"


def _cell(**kw) -> dict:
    cell = dataclasses.replace(BASE, **kw)
    if "loss" not in kw:
        cell = dataclasses.replace(cell, loss=ce_form(cell.model, cell.n_items, cell.length))
    return dataclasses.asdict(cell)


def h3() -> dict:
    conditions = []
    for n, length, d in H3A_CONFIGS:
        for b in FUSED:
            cell = _cell(n_items=n, length=length, dim=d, backend=b, mask="none", loss="plain")
            conditions.append(
                {"comparison": h3a_name(n, length, d), "name": b, "measure": "window"} | cell
            )
    for n in H3B_SIZES:
        loss = "plain" if n == 25_600 else "chunked"  # METHODS 9.3
        if ce_form("sasrec", n, 200) != loss:
            raise AssertionError(f"the plain-or-chunked rule disagrees with METHODS 9.3 at N={n}")
        for name, form in (("full", loss), ("proxy", "proxy")):
            conditions.append(
                {"comparison": h3b_name(n), "name": name, "measure": "window"}
                | _cell(n_items=n, loss=form)
            )
    for p in ("fp32", "bf16"):
        conditions.append(
            {"comparison": H3C_NAME, "name": p, "measure": "window"}
            | _cell(precision=p, loss="plain")
        )
    return {"session": {"name": "h3", "regime": "steady", "seed": 9301}, "condition": conditions}


def grid() -> dict:
    """Every cell names why it is there; `levels` (tests) checks that each level appears."""
    cells: list[tuple[str, dict, list[str]]] = []
    for m in MODELS:
        for length in LENGTHS:
            for n in SIZES:
                cells.append(
                    (
                        "length and catalogue size; inference at batch 1 and 256",
                        _cell(model=m, n_items=n, length=length),
                        ["phases", "attention", "inference"],
                    )
                )
        for length in SWEEP_LENGTHS:
            cells.append(("dimension", _cell(model=m, length=length, dim=128), ["phases"]))
            for b in BACKENDS:
                for mask in ("none", "padding"):
                    if b == "flash" and mask == "padding":
                        continue  # flash takes no explicit mask (METHODS 9.1)
                    cells.append(
                        (
                            "attention backend and mask form",
                            _cell(model=m, length=length, backend=b, mask=mask),
                            ["phases", "attention"],
                        )
                    )
            for p in ("fp32", "tf32"):
                cells.append(("precision", _cell(model=m, length=length, precision=p), ["phases"]))
            cells.append(("torch.compile", _cell(model=m, length=length, compile=True), ["phases"]))
    conditions = [
        {
            "comparison": "grid",
            "name": Cell(**cell).key,
            "measure": "short",
            "extras": extras,
            "fallback": True,
            "reason": reason,
        }
        | cell
        for reason, cell, extras in cells
    ]
    return {"session": {"name": "grid", "regime": "steady", "seed": 9201}, "condition": conditions}


def _base_cells() -> list[tuple[str, dict]]:
    return [
        ("h3b-full-N25600", _cell(loss="plain")),
        ("h3b-proxy-N25600", _cell(loss="proxy")),
        ("h3c-fp32-N25600", _cell(precision="fp32", loss="plain")),
        ("h3b-full-N100000", _cell(n_items=100_000, loss="chunked")),
    ]


def cool() -> dict:
    conditions = [
        {"comparison": "cool", "name": name, "measure": "cool", "reason": "base cell of H3b or H3c"}
        | cell
        for name, cell in _base_cells()
    ]
    return {"session": {"name": "cool", "regime": "cool", "seed": 9202}, "condition": conditions}


def proof() -> dict:
    """Short windows over every code path: the three fused backends at the smallest and the
    largest shape of H3a (N = 25,600, L = 200, d = 128) as two comparisons, a plain
    cell too large for the card (it must fall back to chunked), BERT4Rec, math with a mask,
    compilation, and every extra measurement."""
    conditions = [
        {"comparison": "proof backends", "name": b, "measure": "window"}
        | _cell(length=50, backend=b, mask="none", loss="plain")
        for b in FUSED
    ]
    conditions += [
        {"comparison": "proof backends large", "name": b, "measure": "window"}
        | _cell(length=200, dim=128, backend=b, mask="none", loss="plain")
        for b in FUSED
    ]
    extras = ["phases", "attention", "inference"]
    for name, cell in (
        ("plain too large", _cell(length=800, loss="plain")),
        ("bert4rec", _cell(model="bert4rec")),
        ("math padding", _cell(backend="math")),
        ("compiled", _cell(compile=True)),
    ):
        conditions.append(
            {"comparison": "proof cells", "name": name, "measure": "short", "extras": extras}
            | {"fallback": True}
            | cell
        )
    session = {
        "name": "proof",
        "regime": "steady",
        "seed": 9001,
        "rounds": 2,
        "window_min_s": 10.0,
        "window_min_steps": 2_000,
    }
    return {"session": session, "condition": conditions}


def proof_cool() -> dict:
    name, cell = _base_cells()[0]
    conditions = [{"comparison": "proof cool", "name": name, "measure": "cool"} | cell]
    session = {"name": "proof-cool", "regime": "cool", "seed": 9002, "rounds": 2}
    return {"session": session, "condition": conditions}


FILES = {
    "h3.toml": h3,
    "grid.toml": grid,
    "cool.toml": cool,
    "proof.toml": proof,
    "proof-cool.toml": proof_cool,
}


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    return json.dumps(v)  # strings and lists of strings: valid TOML


def to_toml(data: dict) -> str:
    lines = [HEADER, "[session]"]
    lines += [f"{k} = {_value(v)}" for k, v in data["session"].items()]
    for c in data["condition"]:
        lines += ["", "[[condition]]"] + [f"{k} = {_value(v)}" for k, v in c.items()]
    return "\n".join(lines) + "\n"


def write(directory: Path, check: bool = False) -> list[str]:
    """Writes the files; with `check`, returns the names that differ from the rule instead."""
    differ = []
    for name, make in FILES.items():
        text = to_toml(make())
        path = directory / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                differ.append(name)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    return differ
