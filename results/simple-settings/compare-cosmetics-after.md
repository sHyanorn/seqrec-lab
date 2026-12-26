With one seed, the best trained network does not beat the best simple model on this file: SASRec-CE scores 27.5% lower in NDCG@10 than BM25 item-item, which is fitted in minutes (95% interval -40.6% to -11.8%), on the test items of 3,091 users. The comparison speaks of 3,091 of the 58,298 customers in the file, 5.3%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

So use BM25 item-item: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate BM25 item-item from ALS: on the test items of 3,091 users BM25 item-item scores 6.4% higher in NDCG@10 (95% interval -10.8% to +26.8%).

BM25 item-item goes by which items the same customers bought. Validation chose K1 1.2, B 0, all neighbours. `uv run seqrec lists cosmetics.csv.gz --model bm25` fits it to all rows, with the setting that it chooses in the same way, and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. To serve them live, build the default bundle of recserve, which needs no training: it joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-CE was ahead on validation. This file does not separate SASRec-CE from SASRec-SS: on the test items of 3,091 users SASRec-CE scores 18.5% higher in NDCG@10 (95% interval -1.9% to +44.9%).

The intervals hold for these trained models: they draw the 3,091 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 3,091 of 33,975 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against BM25 item-item (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| BM25 item-item | K1 1.2, B 0, all neighbours | 1 | 0.0291 | 0.0262 | 0.0485 | reference | | | 0.1 |
| ALS | 256 factors, regularization 200, alpha 100, 15 rounds | 1 | 0.0274 | 0.0246 | 0.0440 | -6.0% (-21.1% to +12.1%) | | | 0.0 |
| SASRec-CE | Video_Games | 1 | 0.0229 | 0.0190 | 0.0372 | -27.5% (-40.6% to -11.8%) | 65 of 80 | no_start | 146.6 |
| SASRec-BCE | Video_Games | 1 | 0.0224 | 0.0154 | 0.0275 | -41.3% (-53.3% to -27.8%) | 30 of 80 | no_start | 88.0 |
| SASRec-SS | Video_Games | 1 | 0.0223 | 0.0160 | 0.0304 | -38.9% (-51.4% to -24.3%) | 9 of 80 | no_start | 158.8 |
| MostPop | | 1 | 0.0176 | 0.0183 | 0.0336 | -30.1% (-41.2% to -18.1%) | | | 0.0 |
| Transition | | 1 | 0.0134 | 0.0119 | 0.0230 | -54.6% (-65.4% to -42.0%) | | | 0.0 |

SASRec-CE, SASRec-SS and SASRec-BCE stopped at a limit, not by patience, which counts once a run beats MostPop by half. Where the best epoch is near the last one, more epochs may raise the score: `--max-epochs` sets the limit, in another `--dir`.

BM25 item-item kept the setting that scored highest for it on validation, NDCG@10: 0.0218 with K1 100, B 0.25, all neighbours; 0.0291 with K1 1.2, B 0, all neighbours.

ALS kept the setting that scored highest for it on validation, NDCG@10: 0.0274 with 256 factors, regularization 200, alpha 100, 15 rounds; 0.0264 with 256 factors, regularization 50, alpha 10, 5 rounds.

The networks' settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: none of them was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 635,827 in milliseconds, 2019-10-01 to 2019-12-09.
- 635,827 rows read; skipped: none.
- 21,079 repeats of a user and an item removed, 3.3% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 24,323 of 58,298 users (41.7%), 16,447 of 34,259 items (48.0%) and 94,568 of 614,748 interactions (15.4%).
- Left: 33,975 users, 17,812 items, 520,180 interactions.
