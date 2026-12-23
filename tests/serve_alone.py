"""The lists that an exported model gives, from its files and a shop's CSV files alone: what
docs/EXPORT.md asks of a server, with NumPy and ONNX Runtime and nothing of this repository.

usage: python -I serve_alone.py EXPORT OUT FILE...

FILE has the columns customer_id, sku and timestamp, in seconds. OUT gets, for each customer
with an item that has a vector, the raw ids of ten items and the number of events read.
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

EVENTS = 500  # of a customer, the latest


def event_id(user, item, ms):
    parts = [t.encode() for t in (user, item, str(ms), "rating")]
    digest = hashlib.sha256(b"".join(len(p).to_bytes(4, "little") + p for p in parts)).digest()
    return int.from_bytes(digest[:8], "little")


def main(export, out, *files):
    export = Path(export)
    manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((export / name).read_bytes()).hexdigest() == digest, name
    raw = (export / "items.ids").read_bytes().decode().split("\n")[:-1]
    place = {item: n for n, item in enumerate(raw, 1)}
    vectors = np.load(export / "items.npy").astype(np.float64)
    assert vectors.shape == (len(raw) + 1, manifest["dim"]) and len(raw) == manifest["item_count"]
    session = ort.InferenceSession(str(export / "user_encoder.onnx"))

    def user_vector(history):
        window = manifest["max_seq_len"]
        seq = np.zeros((1, window), dtype=np.int64)
        history = history[-window:]
        seq[0, window - len(history) :] = history
        return session.run(["user_emb"], {"item_seq": seq})[0][0]

    def ten(user, history):
        score = vectors @ user.astype(np.float64)
        score[[0, *(i for i in history if i <= len(raw))]] = -np.inf
        return [int(i) for i in np.argsort(-score, kind="stable")[:10]]

    for line in (export / "golden.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        assert [place[i] for i in case["history_raw"]] == case["history"]
        user = user_vector(case["history"])
        assert np.abs(user - np.array(case["user_emb"])).max() <= 1e-4, "a golden user vector"
        assert ten(user, case["history"]) == case["top10"], "a golden list"

    events = defaultdict(set)
    for file in files:
        with open(file, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                user, item, ms = row["customer_id"], row["sku"], int(row["timestamp"]) * 1000
                events[user].add((ms, event_id(user, item, ms), item))
    lists = {}
    for user, theirs in events.items():
        # An item without a vector gets the id after the last, as in a longer list of items.
        history = [place.get(item, len(raw) + 1) for _, _, item in sorted(theirs)[-EVENTS:]]
        if (vector := user_vector(history)).any():
            lists[user] = [[raw[i - 1] for i in ten(vector, history)], len(theirs)]
    assert not {"torch", "seqrec"} & set(sys.modules)
    Path(out).write_text(json.dumps(lists), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
