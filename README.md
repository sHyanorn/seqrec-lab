# seqrec-lab

`seqrec compare` reads a shop's orders and says which model best predicts what a customer buys next: a simple one that is fitted in minutes, or a network that you have to train. It is for shops that recommend items, and for anyone who trains a sequential recommender such as SASRec or BERT4Rec.

**Compare before you train.** On the orders of three real shops no trained network was shown to beat the best simple model ([D124 and D127](docs/DECISIONS.md)). Each network was trained with one seed. The scores are NDCG@10 on customers' last orders, higher the nearer the item bought next stands to the top of a list of ten:

| Shop | Simple model | Trained network | Difference (95% interval) |
|---|---|---|---|
| Gifts, UCI Online Retail II | EASE 0.0444 | 0.0282 | -36.5% (-49.4% to -21.1%) |
| Electronics | EASE 0.0275 | 0.0257 | -6.4% (-17.0% to +5.3%) |
| Cosmetics | BM25 0.0262 | 0.0190 | -27.5% (-40.6% to -11.8%) |

Try it on your own file, CSV or Parquet, with a user, an item and a time in each row. You need [uv](https://docs.astral.sh/uv/):

```
git clone "https://github.com/sHyanorn/seqrec-lab"
cd seqrec-lab
uv sync --locked --extra cpu    # Linux; --extra cu132 with an NVIDIA GPU; no extra on Windows or Apple silicon
uv run seqrec compare orders.csv --arms mostpop transition bm25 als ease    # simple models, about a minute
```

On the gift shop's orders from December 2009 to October 2010 it says:

```
Use EASE: it was ahead on validation, the order before each customer's last. This file does not separate EASE from BM25 item-item: on the test items of 1,623 users EASE scores 9.8% higher in NDCG@10 (95% interval -1.7% to +23.7%). The comparison speaks of 1,623 of the 3,861 customers in the file.
...
```

You get the model to use, how sure that is, and then the command that writes ten items for each customer. To add networks to the comparison, see [Your own data](#your-own-data).

If you train a network, this is the loss to use. It is the result of a study on three public datasets:

<!-- BEGIN generated:answer -->
**Train SASRec with full cross-entropy.** With the same tuning budget for every model it scored highest on all three datasets. It beats BCE with one negative, SASRec's original loss, by 26.5% to 39.7% in NDCG@10, and it scores 2.9% to 22.8% above BERT4Rec. Sampled softmax ends 1.8% to 4.8% below it and needs less memory, so it is the one to try when the catalogue is too large for full cross-entropy.
<!-- END generated:answer -->

## Settings to start from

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

Run the simple models first. Then let `compare` train, and act on its last form, with all settings and five seeds:

```
uv run seqrec compare orders.csv    # adds training, a first look
uv run seqrec compare orders.csv --settings all --seeds 1 2 3 4 5    # the comparison to act on
uv run seqrec lists orders.csv --model bm25 --for-sale items.csv    # a simple model's ten items per customer, of items for sale
uv run seqrec export-model orders.csv    # the best loss, trained on every row
uv run seqrec lists own/orders/export/<version> orders.csv    # the network's ten items per customer
```

`compare` trains SASRec with full cross-entropy, sampled softmax and BCE beside five simple models: best sellers, what followed the last item, BM25 between items, ALS, and EASE, which fits a weight for each pair of items. Validation data pick between two settings of BM25, of ALS and of EASE, then the best model of each kind. Test data then say whether the network wins, and for how many customers. If it does not, run `lists` with the model named, which takes the same setting.

- **Rows.** Take out returns, postage and manual entries: each row counts as bought. Give `lists` all orders, or it repeats purchases.
- **Measure.** One new item of a user's last order is ranked among all items new to them. HR@10 is the share with it in the first ten; NDCG@10 also counts its place. Repeat purchases are not judged.
- **Users and items.** They stay while each has five of the other. `--core 2` trains on more, asks about the same users and was no better at three shops ([D116](docs/DECISIONS.md)).
- **Settings and seeds.** The first look takes Video_Games' settings, which can swap two losses that are close. `--settings all` tries those of all three datasets on validation data. One seed compares trained models, five compare the losses.
- **Time.** It prints an estimate, and after a stop the same command goes on. On four 2.1 GHz cores a shop with 3,615 customers and 3,328 items took 22.5 minutes with full cross-entropy, 43.9 with sampled softmax and 29.0 with BCE. With 100,000 users and 40,000 items a loss takes 3 to 78 hours there and minutes on a GPU.

Files go to `own/`, which git ignores.

## On a server

[recserve](https://github.com/sHyanorn/recserve) serves lists live. They differ from those of `compare` and `lists`: its default bundle needs no training and joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. From recserve 0.4.0 on, its [`compare-bundles`](https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md) says whether the bundle beats the best sellers on your orders.

**On three shops a network trained here brought no more.** In recserve in place of its ALS vectors, with all else kept, it had 0.955 times the right new items on a gift shop (95% interval 0.912 to 0.998), 0.895 times on a cosmetics shop (0.856 to 0.935) and 1.031 times on an electronics shop (0.931 to 1.151), among customers with two orders or more, each side with its best of six settings ([record](https://github.com/sHyanorn/recserve/blob/main/docs/BENCHMARKS.md#a-sequence-model-gorse-implicit-and-the-best-sellers-on-three-shops-orders-2026-12-24)).

If `compare` says that the network wins on your own file, `export-model` writes it for recserve ([EXPORT](docs/EXPORT.md)). Serve it only if `compare-bundles` then says `Serve B` of its bundle beside the default one.

## Results

Full cross-entropy came first on all three datasets, far ahead of SASRec's original loss. Its lead over BERT4Rec is large on two datasets and small on Steam.

The table gives differences in NDCG@10 in percent, with 95% intervals. We treat differences under 2% as too small to matter; the table calls this limit SESOI. SASRec-CE, -SS and -BCE are SASRec with full cross-entropy, sampled softmax and BCE with one negative. Rows H1a to H2b are hypotheses written down before any training on these datasets, with what became of them.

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

Published papers put BERT4Rec ahead of both SASRec-CE and gSASRec on Steam. We found it behind both, and behind gSASRec by less than the 2%:

- **On Steam, both published gaps over BERT4Rec reverse.** SASRec-CE scores 2.9% above BERT4Rec, against the order [[5]](docs/SPEC.md#12-references) reports. gSASRec scores 1.5% above BERT4Rec, where [[4]](docs/SPEC.md#12-references) has it 1.5% below; that is under the SESOI, and its equivalence test does not reject.
- On MovieLens-1M the published gaps of SASRec-CE and gSASRec over BERT4Rec are confirmed. That of BERT4Rec over SASRec-BCE is inconclusive there and confirmed on Steam.

Split by time, with training on the past and tests on later days, Steam shows no clear difference between BERT4Rec and these two:

<!-- BEGIN generated:temporal-readme -->
On the temporal split, a secondary analysis, neither SASRec-CE nor gSASRec is separated from BERT4Rec on Steam ([report](docs/REPORT.md#7-robustness)).
<!-- END generated:temporal-readme -->

Details, and approximate search on the item vectors: [report](docs/REPORT.md), [RESULTS](docs/RESULTS.md) and [paper](paper/training-objectives.pdf), not peer-reviewed.

## Check the numbers

You can rebuild every test of the study without a GPU, a dataset or PyTorch. On Linux `uv sync --locked` is enough (509 MB, 93 of them ONNX and its runtime, against 1.3 GB with `--extra cpu`).

```
uv run seqrec analyze results/volume-g2f1edjgjj/m3-tune-ml-1m.csv results/volume-g2f1edjgjj/m3-final-ml-1m.csv results/volume-g2f1edjgjj/m3-tune-video-games.csv results/volume-g2f1edjgjj/m3-final-video-games.csv results/volume-g2f1edjgjj/m3-tune-steam.csv results/volume-g2f1edjgjj/m3-final-steam.csv --out-dir results/analysis
uv run seqrec report --check
```

The first rebuilds every test, and on Linux `git status` shows no change. The second checks this page, the report and RESULTS against them. To check one claim with a plan of your own, or to run the tests or the study itself, see [RERUN](docs/RERUN.md).

## Limits

- The networks at the three shops were trained with one seed, and at the gift and the cosmetics shop with one of the study's three settings. At the cosmetics shop they stopped at the limit of 80 epochs, so longer training may raise their scores. Trained once more there with the same seed, the network scored 0.0158 in place of 0.0190. The settings of BM25, ALS and EASE were found on these shops' validation data ([D121 and D127](docs/DECISIONS.md)).
- The models of `compare` also learn from what other customers bought after the order asked about, which nobody has yet on the day the lists are written. With nothing learned from after a date, two of four files gave the same first choice, and at the other two the later orders did not separate the new one from the old ([D129](docs/DECISIONS.md)).
- Three datasets with 3,416 to 25,612 items; MovieLens-20M was dropped for cost ([D070](docs/DECISIONS.md)), and its tests count as not rejected.
- MovieLens-1M's directional and equivalence comparisons are labelled underpowered, and its test targets had been read for anchor checks before the final runs (D032).
- On Steam, BERT4Rec's test NDCG@10 of 0.0718 lies between two published values, 0.0662 and 0.0746, and 5 of its 20 tuning trials were truncated. A BERT4Rec at the higher value would rank above SASRec-CE and gSASRec there.
- The Steam reversal of [5]'s order comes mostly from SASRec-CE, which scores 15.3% above [5]'s value on a catalogue 8% smaller than [5]'s.

## Data and licence

No dataset is redistributed; each keeps its own terms of use ([SPEC](docs/SPEC.md#5-datasets)). Code: MIT.
