# A trained model for a server

`seqrec export-model` trains one loss on every row of the files it is given, the one that was ahead on validation in `seqrec compare`, and writes a directory that a server can load. This page is the contract: what the directory holds and what a server does with it. The format is that of [recserve](https://github.com/sHyanorn/recserve), section 8 of its `docs/SPEC.md`. The reasons are in [D105](DECISIONS.md).

```
uv run seqrec compare shop/Shop.train.csv.gz
uv run seqrec export-model shop/Shop.train.csv.gz      # writes own/Shop.train/export/<version>/
```

- **The cut-off is the end of the files.** Nothing is held out. A later stage, such as a ranker, may learn only from events after `train_cutoff_ts`. recserve's `make split` writes a file for each stage, so both commands read the first one, `Shop.train.csv.gz`, and see nothing of the later ones.
- **Several files are joined.** `seqrec export-model shop/Shop.train.csv.gz shop/Shop.valid.csv.gz shop/Shop.test.csv.gz` trains on all three, with the loss, the settings and the epochs of the comparison in `own/Shop.train`. `train_cutoff_ts` then lies after the start of the second file, so no ranker may learn from that file with these vectors.
- **Items and customers.** The comparison's `--core` applies: 5, or 2, which keeps customers with two different items and items with two such customers. Everything else has no vector. The command prints how many items, rows and customers that is.
- `--arm` takes another loss of the comparison and `--seed` another seed. The epochs are the median of the best epochs of the comparison's seeds.
- After a stop the same command goes on from the last whole epoch. The same command on the same machine gives the same files, and so the same version, for SASRec-CE. For the other losses that holds on one thread; on more the weights differ by about 1e-7.

## The files

| File | Content |
|---|---|
| `items.ids` | A raw item id on each line, UTF-8, sorted. Line i is the item with id i, from 1 to n |
| `items.npy` | float32, (n + 1) by D. Row i is the vector of item i. Row 0 is zero and no other row is |
| `user_encoder.onnx` | Input `item_seq`, int64, 1 by `max_seq_len`. Output `user_emb`, float32, 1 by D. Opset 17 |
| `golden.jsonl` | 20 customers, fewer in a small shop: `history` in ids, `history_raw` in raw ids, `user_emb` and `top10`, the ids of the list without the history |
| `manifest.json` | The fields below, and the SHA-256 of each other file |

| Field of `manifest.json` | Meaning |
|---|---|
| `format_version` | 1 |
| `model_version` | The first 12 hex digits of the SHA-256 of all names and checksums. It is the directory's name |
| `train_cutoff_ts` | In milliseconds, the latest time that the training or the comparison read. The comparison chose the loss, so its rows count |
| `item_count`, `dim` | n and D |
| `max_seq_len` | The events the encoder takes |
| `metric`, `normalized`, `pad_id`, `user_encoder` | `dot`, false, 0, `onnx` |
| `build` | For people: loss, settings, seed, epochs, rows, versions, `items_read` (the different items the network reads) and `check`, the figures of the check below |

## What a server does

1. **Order.** It sorts a customer's events by time in milliseconds, then by event id, with each event once. The event id is the first eight bytes, as a little-endian number, of the SHA-256 of the user, the item, the time as decimal digits and the word `rating`, each after its length in bytes as four little-endian bytes. For user `u`, item `i` and time 1 it is `0x34d8a4c785e89872`. The lines of one order have one time, and the training data had them in this order too.
2. **Ids.** It keeps ids 1 to n for the items of `items.ids`. Items that are not there have no vector. It may list them after n, with zero vectors.
3. **History.** It gives the encoder the ids of the latest `max_seq_len` events, oldest first, with zeros before them. Repeats and ids above n go in as they are. The encoder leaves out the ids above n, keeps the earliest of a repeated item, as the training data did, and reads the last `items_read` that remain.
4. **No vector.** A user vector of zeros means that no event was on an item with a vector. Another source answers then. A customer needs one such item and no place in the training data.
5. **List.** The score is the product of the user vector and the item vector. The history's items are left out, and equal scores go to the lower id.

`uv run seqrec lists own/Shop.train/export/<version> shop/Shop.*.csv.gz` does this for every customer of the files and writes the lists to `own/lists.csv`, for a shop without a server. It needs no PyTorch.

- It first compares every file of the directory with the checksums of `manifest.json`. If one is missing or differs, it writes no list.
- A server leaves out the items of the latest 500 events. `lists` leaves out everything that the files have the customer buying.
- A customer whose vector is zero is not in the file.
- It says how many rows are on items with a vector. Where that is less than half, the files may be another shop's, and it writes no list without `--anyway`.
- `--for-sale FILE` lists only the items in the item column of that CSV or Parquet file, as recserve's `make split` takes it. The next items fill the places. It says how many of them no order holds, which no list can have ([D117](DECISIONS.md)).
- The files must hold all orders to date. What they lack was not bought, as far as the command knows.

With `--model` and one of `bm25`, `als`, `ease`, `transition` and `mostpop` the command takes no directory. It fits that model of the comparison to all rows of the files, which takes seconds to minutes and needs PyTorch installed, and writes the same columns. For `bm25`, `als` and `ease` it first chooses the setting as `compare` does, on the validation orders of these files, and says which one it took ([D123](DECISIONS.md)). Where the model may not fit into memory it says so and writes nothing. The scores there order the items of one customer and have no unit ([D113](DECISIONS.md)).

## How long the encoder takes

One call of `user_encoder.onnx` for one customer, in milliseconds, median and 99th percentile. ONNX Runtime 1.31.1 on one thread of an Intel Xeon at 2.10 GHz, `max_seq_len` different items in each history, 10,000 items in the catalogue. Each cell is 4,350 calls in three rounds, with 100 calls before each round that do not count. The list of ten is not in it.

| Settings of | Items read, `max_seq_len` | SASRec-CE | SASRec-SS | SASRec-BCE |
|---|---|---|---|---|
| Video_Games, the default | 50, 200 | 1.16, 1.65 | 1.71, 2.45 | 1.16, 1.74 |
| Steam | 50, 200 | 1.64, 2.07 | 1.21, 1.45 | 0.37, 0.55 |
| MovieLens-1M | 200, 500 | 7.50, 10.74 | 5.71, 8.48 | 3.43, 4.76 |

With 3,000 items the medians are within 5% of these. The encoder reads a customer's own items only, so its time follows from the length it reads and the size of the network.

## Who gives what

| recserve reads | From |
|---|---|
| `items.ids`, `items.npy`, `user_encoder.onnx`, `golden.jsonl`, `manifest.json` | this directory. Without one of them recserve's `verify.py` stops |
| `cooc_ids.npy`, `cooc_counts.npy`, `popular.npy`, `first_ts.npy`, `ranker.onnx` | recserve's build. `verify.py` accepts a directory without them |

The directory passes recserve's `verify.py` as it is (tried with recserve at ff56853). A build that adds items or files writes `manifest.json` and `golden.jsonl` anew.

## The same model

Before the directory gets its name, the command loads its files with NumPy and ONNX Runtime and draws up to 1,000 customers with the run's seed. For each it compares the user vector and the first ten items with those of the trained network. A user vector may differ by 1e-4 in a coordinate, which is recserve's tolerance. Two items may change places if their scores by the network are less than 1e-4 apart. Otherwise no directory is kept. `tests/serve_alone.py` does what this page asks of a server in a process without PyTorch and without this package, and the tests compare its lists with the network's.
