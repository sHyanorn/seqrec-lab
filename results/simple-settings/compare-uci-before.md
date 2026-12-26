With one seed, the best trained network does not beat the best simple model on this file: SASRec-CE scores 21.3% lower in NDCG@10 than ALS, which is fitted in seconds (95% interval -38.0% to -0.4%), on the test items of 1,623 users. The comparison speaks of 1,623 of the 3,861 customers in the file.

So use ALS: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate ALS from BM25 item-item: on the test items of 1,623 users ALS scores 0.0% lower in NDCG@10 (95% interval -18.9% to +23.3%).

ALS goes by a vector for each item and each customer, fitted to who bought what. `uv run seqrec lists uci.csv.gz --model als` fits it to all rows and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. To serve them live, build the default bundle of recserve, which needs no training: it joins ALS with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-CE was ahead on validation. This file does not separate SASRec-CE from SASRec-SS: on the test items of 1,623 users SASRec-CE scores 6.4% lower in NDCG@10 (95% interval -23.6% to +14.1%).

The intervals hold for these trained models: they draw the 1,623 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 1,623 of 3,615 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against ALS (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| ALS | | 1 | 0.0386 | 0.0358 | 0.0641 | reference | | | 0.0 |
| BM25 item-item | | 1 | 0.0352 | 0.0358 | 0.0678 | +0.0% (-18.9% to +23.3%) | | | 0.0 |
| SASRec-CE | Video_Games | 1 | 0.0306 | 0.0282 | 0.0530 | -21.3% (-38.0% to -0.4%) | 62 of 92 | patience | 23.3 |
| SASRec-SS | Video_Games | 1 | 0.0297 | 0.0301 | 0.0591 | -15.9% (-34.1% to +7.4%) | 69 of 129 | patience | 37.3 |
| SASRec-BCE | Video_Games | 1 | 0.0280 | 0.0268 | 0.0493 | -25.1% (-41.3% to -5.2%) | 146 of 176 | patience | 24.5 |
| Transition | | 1 | 0.0118 | 0.0142 | 0.0277 | -60.4% (-72.4% to -45.8%) | | | 0.0 |
| MostPop | | 1 | 0.0114 | 0.0115 | 0.0271 | -67.8% (-77.9% to -54.7%) | | | 0.0 |

The settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: nothing was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 314,907 in milliseconds, 2009-12-01 to 2010-10-26.
- 314,907 rows read; skipped: none.
- 89,462 repeats of a user and an item removed, 28.4% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 246 of 3,861 users (6.4%), 608 of 3,936 items (15.4%) and 1,962 of 225,445 interactions (0.9%).
- Left: 3,615 users, 3,328 items, 223,483 interactions.
