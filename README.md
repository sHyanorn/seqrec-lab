# seqrec-lab

Which loss should you train a sequential recommender with, and does the answer hold on your own data? This is a pre-registered study of SASRec, BERT4Rec and gSASRec on three public datasets, with commands that train its losses on your file and write the best one for a server.

<!-- BEGIN generated:answer -->
**Train SASRec with full cross-entropy.** With the same tuning budget for every model it scored highest on all three datasets. It beats BCE with one negative, SASRec's original loss, by 26.5% to 39.7% in NDCG@10, and it scores 2.9% to 22.8% above BERT4Rec. Sampled softmax ends 1.8% to 4.8% below it and needs less memory, so it is the one to try when the catalogue is too large for full cross-entropy.
<!-- END generated:answer -->

## Start here

Take the settings of the dataset nearest to yours in interactions per user, or Video_Games' for a shop's orders:

<!-- BEGIN generated:start-here -->
| | MovieLens-1M | Steam | Video_Games |
|---|---|---|---|
| Users, items | 6,040, 3,416 | 281,210, 11,961 | 94,762, 25,612 |
| Interactions per user | 165.5 | 12.4 | 8.6 |
| Repeats removed from the file | 0.0% | 11.6% | 0.0% |
| Full cross-entropy | lr 0.00027, dim 256, 3 blocks, 1 head, dropout 0.33, weight decay 0.0001 | lr 0.00019, dim 256, 3 blocks, 1 head, dropout 0.27 | lr 0.00015, dim 256, 2 blocks, 1 head, dropout 0.53 |
| Time, GPU memory | 1.9 to 2.7 min, 1.3 GiB | 15.3 to 16.5 min, 0.5 GiB | 3.2 to 3.7 min, 0.5 GiB |
| Sampled softmax | lr 0.00017, dim 256, 2 blocks, 2 heads, dropout 0.26, 1,024 negatives | lr 0.00014, dim 256, 2 blocks, 2 heads, dropout 0.33, 1,024 negatives | lr 0.00027, dim 256, 3 blocks, 2 heads, dropout 0.49, 4,096 negatives |
| Time, GPU memory | 1.3 to 2.4 min, 0.7 GiB | 14.3 to 16.5 min, 0.3 GiB | 5.2 to 5.8 min, 0.3 GiB |
<!-- END generated:start-here -->

Every run uses Adam, batches of 128 users and shared embeddings, and reads a user's last 200 items on MovieLens-1M, 50 elsewhere. Times are whole runs on an RTX 4090; memory is the peak PyTorch allocated. Settings: `configs/plans/m3-final-<dataset>.toml`.

## Your own data

You need [uv](https://docs.astral.sh/uv/), a git clone, and one CSV or Parquet file with a user, an item and a time in each row:

```
uv sync --locked --extra cu132      # Linux with an NVIDIA GPU; --extra cpu without one; no extra on Windows or Apple silicon
uv run seqrec compare orders.csv --arms mostpop transition bm25 als    # simple models, half a minute
uv run seqrec compare orders.csv    # adds training, a first look
uv run seqrec compare orders.csv --settings all --seeds 1 2 3 4 5    # the comparison to act on
uv run seqrec export-model orders.csv    # the best loss, for a server
uv run seqrec lists own/orders/export/<version> orders.csv    # ten items per customer
uv run seqrec lists orders.csv --model bm25 --for-sale items.csv    # a simple model's, of items for sale
```

`compare` trains SASRec with full cross-entropy, sampled softmax and BCE beside four models fitted in seconds: best sellers, what followed the last item, BM25 between items, and recserve's ALS. It first says whether a trained network beats those, and for how many customers. If none does, run `lists` with the winner. For a server, build [recserve](https://github.com/sHyanorn/recserve)'s default bundle, without training; from 0.4.0 on its [`compare-bundles`](https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md) says whether it beats the best sellers. On UCI Online Retail II ALS scored 0.0412, BM25 0.0394 and full cross-entropy 0.0310 (validation, background scored afterwards, [D110](docs/DECISIONS.md)).

- **Rows.** Take out returns, postage and manual entries: each row counts as bought. Give `lists` all orders to date, or it repeats purchases.
- **Measure.** One new item of a user's last order is ranked among all items new to them. HR@10 is the share with it in the first ten; NDCG@10 also counts its place. Repeats are not judged.
- **Users and items.** They stay while each has five of the other, the 5-core. `--core 2` trains on more, asks about the same ones and was no better at three shops.
- **Settings and seeds.** The first look takes Video_Games' settings, close to the best of three ([D116](docs/DECISIONS.md)), which can swap two losses. `--settings all` tries all three on validation. One seed compares trained models, five the losses.
- **Time.** It prints an estimate first; after a stop the same command goes on. On four 2.1 GHz cores a shop with 3,615 customers and 3,328 items took 22.5 minutes with full cross-entropy, 43.9 with sampled softmax and 29.0 with BCE. With 100,000 users and 40,000 items a loss takes 3 to 78 hours there and minutes on a GPU.
- **Serving.** `export-model` trains on every row and writes a model for recserve ([EXPORT](docs/EXPORT.md)).

Files go to `own/`, which git ignores.

## Results

The registered analysis on leave-one-out: relative differences of mean log NDCG@10 with descriptive 95% Welch intervals. The smallest effect of interest (SESOI) is 2%. SASRec-CE, -SS and -BCE are SASRec with full cross-entropy, sampled softmax and BCE with one negative. Details, and approximate search on the item vectors: [report](docs/REPORT.md), [RESULTS](docs/RESULTS.md) and [paper](paper/training-objectives.pdf), not peer-reviewed.

<!-- BEGIN generated:results-table -->
| | MovieLens-1M | Video_Games | Steam |
|---|---|---|---|
| Final runs | 99 in the batch, 2.88 GPU hours; ten seeds per neural arm in leave-one-out | 65 in the batch, 28.50 GPU hours; six seeds per neural arm in leave-one-out | 59 in the batch, 50.56 GPU hours; five seeds per neural arm in leave-one-out |
| SASRec-CE over SASRec-BCE | +34.3% (+32.4% to +36.2%) | +39.7% (+38.2% to +41.3%) | +26.5% (+25.5% to +27.4%) |
| SASRec-CE over BERT4Rec | +19.5% (+9.6% to +30.3%) | +22.8% (+21.3% to +24.3%) | +2.9% (+2.1% to +3.7%) |
| gSASRec against SASRec-CE | -4.1% (-5.0% to -3.1%) | -8.0% (-8.4% to -7.5%) | -1.3% (-2.0% to -0.7%) |
| H1a: SASRec-CE is not below BERT4Rec by more than the SESOI | supported | not registered | not registered |
| H1b: SASRec-CE, gSASRec and BERT4Rec are each above SASRec-BCE by more than the SESOI | not supported | supported | supported |
| H2a: SASRec-CE reaches the target sooner than SASRec-BCE, SASRec-SS and gSASRec, on seeds 1 to 5 trained on one Pod | supported, resting on censored runs: 14 of the 15 runs of the other arms never reach the target | not supported | supported; the five SASRec-BCE runs never reach the target |
| H2b: sampled softmax and gBCE are equivalent to full cross-entropy within the SESOI | not supported | not supported | not supported |
| H2b: BCE with one negative is worse than full cross-entropy by more than the SESOI | supported | supported | supported |
<!-- END generated:results-table -->

- **On Steam, both published gaps over BERT4Rec reverse.** SASRec-CE scores 2.9% above BERT4Rec, against the order [[5]](docs/SPEC.md#12-references) reports. gSASRec scores 1.5% above BERT4Rec, where [[4]](docs/SPEC.md#12-references) has it 1.5% below; that is under the SESOI, and its equivalence test does not reject.
- On MovieLens-1M the published gaps of SASRec-CE and gSASRec over BERT4Rec are confirmed. That of BERT4Rec over SASRec-BCE is inconclusive there and confirmed on Steam.

<!-- BEGIN generated:temporal-readme -->
On the temporal split, a secondary analysis, neither SASRec-CE nor gSASRec is separated from BERT4Rec on Steam ([report](docs/REPORT.md#7-robustness)).
<!-- END generated:temporal-readme -->

## Check the numbers

No GPU, dataset or PyTorch is needed; on Linux `uv sync --locked` is enough (509 MB, 93 of them ONNX and its runtime, against 1.3 GB with `--extra cpu`).

```
uv run seqrec analyze results/volume-g2f1edjgjj/m3-tune-ml-1m.csv results/volume-g2f1edjgjj/m3-final-ml-1m.csv results/volume-g2f1edjgjj/m3-tune-video-games.csv results/volume-g2f1edjgjj/m3-final-video-games.csv results/volume-g2f1edjgjj/m3-tune-steam.csv results/volume-g2f1edjgjj/m3-final-steam.csv --out-dir results/analysis
uv run seqrec report --check
```

The first rebuilds every test, and on Linux `git status` then shows no change. The second checks this page, the report and RESULTS against them. To run the tests or the study itself, see [RERUN](docs/RERUN.md).

## Limits

- Three datasets with 3,416 to 25,612 items; MovieLens-20M was dropped for cost ([D070](docs/DECISIONS.md)), and its tests count as not rejected.
- MovieLens-1M's directional and equivalence comparisons are labelled underpowered, and its test targets had been read for anchor checks before the final runs (D032).
- On Steam, BERT4Rec's test NDCG@10 of 0.0718 lies between two published values, 0.0662 and 0.0746, and 5 of its 20 tuning trials were truncated. A BERT4Rec at the higher value would rank above SASRec-CE and gSASRec there.
- The Steam reversal of [5]'s order comes mostly from SASRec-CE, which scores 15.3% above [5]'s value on a catalogue 8% smaller than [5]'s.
- Sampled softmax was tested for equivalence to full cross-entropy, not for a difference.

## Data and licence

No dataset is redistributed; each keeps its own terms of use ([SPEC](docs/SPEC.md#5-datasets)). Code: MIT.
