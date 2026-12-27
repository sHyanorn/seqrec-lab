With one seed, the best trained network does not beat the best simple model on this file: SASRec-CE scores 36.5% lower in NDCG@10 than EASE, which is fitted in minutes (95% interval -49.4% to -21.1%), on the test items of 1,623 users. The comparison speaks of 1,623 of the 3,861 customers in the file.

So use EASE: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate EASE from BM25 item-item: on the test items of 1,623 users EASE scores 9.8% higher in NDCG@10 (95% interval -1.7% to +23.7%).

EASE goes by a weight for each pair of items, fitted to who bought what. Validation chose lambda 200. `uv run seqrec lists uci.csv.gz --model ease` fits it to all rows, with the setting that it chooses in the same way, and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. recserve serves lists live, and they differ from these: its default bundle needs no training and joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-CE was ahead on validation. This file does not separate SASRec-CE from SASRec-SS: on the test items of 1,623 users SASRec-CE scores 1.3% higher in NDCG@10 (95% interval -16.8% to +24.2%).

The intervals hold for these trained models: they draw the 1,623 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 1,623 of 3,615 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id. The models have also learned from what other customers bought after that order, which nobody has yet on the day the lists are written.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against EASE (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| EASE | lambda 200 | 1 | 0.0474 | 0.0444 | 0.0826 | reference | | | 0.0 |
| ALS | 256 factors, regularization 50, alpha 10, 5 rounds | 1 | 0.0432 | 0.0402 | 0.0727 | -9.4% (-19.7% to +2.2%) | | | 0.3 |
| BM25 item-item | K1 100, B 0.25, all neighbours | 1 | 0.0429 | 0.0404 | 0.0709 | -8.9% (-19.1% to +1.8%) | | | 0.1 |
| SASRec-CE | Video_Games | 1 | 0.0306 | 0.0282 | 0.0530 | -36.5% (-49.4% to -21.1%) | 62 of 92 | patience | 13.4 |
| SASRec-SS | Video_Games | 1 | 0.0299 | 0.0278 | 0.0536 | -37.3% (-49.9% to -22.4%) | 61 of 121 | patience | 26.5 |
| SASRec-BCE | Video_Games | 1 | 0.0282 | 0.0278 | 0.0524 | -37.4% (-50.2% to -22.8%) | 158 of 188 | patience | 20.5 |
| Transition | | 1 | 0.0118 | 0.0142 | 0.0277 | -68.0% (-77.7% to -56.7%) | | | 0.0 |
| MostPop | | 1 | 0.0114 | 0.0115 | 0.0271 | -74.0% (-82.1% to -64.2%) | | | 0.0 |


BM25 item-item kept the setting that scored highest for it on validation, NDCG@10: 0.0429 with K1 100, B 0.25, all neighbours; 0.0264 with K1 1.2, B 0, all neighbours.

ALS kept the setting that scored highest for it on validation, NDCG@10: 0.0404 with 256 factors, regularization 200, alpha 100, 15 rounds; 0.0432 with 256 factors, regularization 50, alpha 10, 5 rounds.

EASE kept the setting that scored highest for it on validation, NDCG@10: 0.0474 with lambda 200; 0.0461 with lambda 50.

The networks' settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: none of them was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 314,907 in milliseconds, 2009-12-01 to 2010-10-26.
- 314,907 rows read; skipped: none.
- 89,462 repeats of a user and an item removed, 28.4% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 246 of 3,861 users (6.4%), 608 of 3,936 items (15.4%) and 1,962 of 225,445 interactions (0.9%).
- Left: 3,615 users, 3,328 items, 223,483 interactions.
