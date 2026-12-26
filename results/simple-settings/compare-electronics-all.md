With one seed, the best trained network is not shown to beat the best simple model on this file: SASRec-SS scores 1.1% lower in NDCG@10 than BM25 item-item, which is fitted in minutes (95% interval -12.3% to +11.6%), on the test items of 6,216 users. The comparison speaks of 6,216 of the 129,757 customers in the file, 4.8%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

Until it is, use BM25 item-item: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate BM25 item-item from ALS: on the test items of 6,216 users BM25 item-item scores 0.8% lower in NDCG@10 (95% interval -8.7% to +7.7%).

BM25 item-item goes by which items the same customers bought. Validation chose K1 1.2, B 0, all neighbours. `uv run seqrec lists electronics.csv.gz --model bm25` fits it to all rows, with the setting that it chooses in the same way, and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. To serve them live, build the default bundle of recserve, which needs no training: it joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-SS was ahead on validation. This file does not separate SASRec-SS from SASRec-CE: on the test items of 6,216 users SASRec-SS scores 6.1% higher in NDCG@10 (95% interval -1.2% to +14.4%).

The intervals hold for these trained models: they draw the 6,216 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 6,216 of 8,265 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against BM25 item-item (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| BM25 item-item | K1 1.2, B 0, all neighbours | 1 | 0.0312 | 0.0262 | 0.0475 | reference | | | 0.0 |
| ALS | 256 factors, regularization 200, alpha 100, 15 rounds | 1 | 0.0312 | 0.0264 | 0.0495 | +0.8% (-7.1% to +9.5%) | | | 0.0 |
| SASRec-SS | Video_Games | 1 | 0.0298 | 0.0259 | 0.0484 | -1.1% (-12.3% to +11.6%) | 19 of 79 | patience | 33.3 |
| SASRec-CE | MovieLens-1M | 1 | 0.0296 | 0.0244 | 0.0449 | -6.8% (-17.3% to +5.1%) | 12 of 42 | patience | 32.0 |
| SASRec-BCE | Video_Games | 1 | 0.0253 | 0.0215 | 0.0413 | -17.9% (-28.2% to -6.3%) | 47 of 77 | patience | 20.0 |
| Transition | | 1 | 0.0191 | 0.0161 | 0.0280 | -38.6% (-48.2% to -27.9%) | | | 0.0 |
| MostPop | | 1 | 0.0161 | 0.0125 | 0.0246 | -52.3% (-60.6% to -42.8%) | | | 0.0 |


Each loss kept the settings that scored highest for it, on seed 1:

| Validation NDCG@10 | MovieLens-1M | Steam | Video_Games |
|---|---|---|---|
| SASRec-CE | 0.0296 | 0.0295 | 0.0281 |
| SASRec-SS | 0.0292 | 0.0278 | 0.0298 |
| SASRec-BCE | 0.0232 (20 of 80) | 0.0244 | 0.0253 |


In brackets, for a run that stopped at a limit and not by patience: its best epoch and its last. Where the two are close, more epochs may raise the score.

BM25 item-item kept the setting that scored highest for it on validation, NDCG@10: 0.0270 with K1 100, B 0.25, all neighbours; 0.0312 with K1 1.2, B 0, all neighbours.

ALS kept the setting that scored highest for it on validation, NDCG@10: 0.0312 with 256 factors, regularization 200, alpha 100, 15 rounds; 0.0298 with 256 factors, regularization 50, alpha 10, 5 rounds.

No other settings than these were tried on your file.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 305,297 in milliseconds, 2020-01-05 to 2020-08-25.
- 305,297 rows read; skipped: none.
- 35,972 repeats of a user and an item removed, 11.8% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 121,492 of 129,757 users (93.6%), 12,525 of 16,265 items (77.0%) and 207,169 of 269,325 interactions (76.9%).
- Left: 8,265 users, 3,740 items, 62,156 interactions.
