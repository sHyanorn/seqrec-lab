With one seed, the best trained network is not shown to beat the best simple model on this file: SASRec-SS scores 6.4% lower in NDCG@10 than EASE, which is fitted in minutes (95% interval -17.0% to +5.3%), on the test items of 6,216 users. The comparison speaks of 6,216 of the 129,757 customers in the file, 4.8%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

Until it is, use EASE: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate EASE from ALS: on the test items of 6,216 users EASE scores 4.1% higher in NDCG@10 (95% interval -3.7% to +12.4%).

EASE goes by a weight for each pair of items, fitted to who bought what. Validation chose lambda 50. `uv run seqrec lists electronics.csv.gz --model ease` fits it to all rows, with the setting that it chooses in the same way, and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. recserve serves lists live, and they differ from these: its default bundle needs no training and joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-SS was ahead on validation. This file does not separate SASRec-SS from SASRec-CE: on the test items of 6,216 users SASRec-SS scores 0.5% lower in NDCG@10 (95% interval -7.2% to +6.8%).

The intervals hold for these trained models: they draw the 6,216 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 6,216 of 8,265 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id. The models have also learned from what other customers bought after that order, which nobody has yet on the day the lists are written.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against EASE (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| EASE | lambda 50 | 1 | 0.0314 | 0.0275 | 0.0479 | reference | | | 0.1 |
| BM25 item-item | K1 1.2, B 0, all neighbours | 1 | 0.0312 | 0.0262 | 0.0475 | -4.7% (-10.1% to +0.9%) | | | 0.0 |
| ALS | 256 factors, regularization 200, alpha 100, 15 rounds | 1 | 0.0312 | 0.0264 | 0.0495 | -4.0% (-11.0% to +3.9%) | | | 0.1 |
| SASRec-SS | Video_Games | 1 | 0.0299 | 0.0257 | 0.0478 | -6.4% (-17.0% to +5.3%) | 19 of 79 | patience | 37.7 |
| SASRec-CE | Video_Games | 1 | 0.0281 | 0.0258 | 0.0481 | -6.0% (-16.6% to +6.2%) | 39 of 69 | patience | 20.2 |
| SASRec-BCE | Video_Games | 1 | 0.0253 | 0.0214 | 0.0412 | -22.1% (-32.0% to -10.8%) | 47 of 77 | patience | 25.0 |
| Transition | | 1 | 0.0191 | 0.0161 | 0.0280 | -41.5% (-50.5% to -31.4%) | | | 0.0 |
| MostPop | | 1 | 0.0161 | 0.0125 | 0.0246 | -54.5% (-62.7% to -45.0%) | | | 0.0 |


BM25 item-item kept the setting that scored highest for it on validation, NDCG@10: 0.0270 with K1 100, B 0.25, all neighbours; 0.0312 with K1 1.2, B 0, all neighbours.

ALS kept the setting that scored highest for it on validation, NDCG@10: 0.0312 with 256 factors, regularization 200, alpha 100, 15 rounds; 0.0298 with 256 factors, regularization 50, alpha 10, 5 rounds.

EASE kept the setting that scored highest for it on validation, NDCG@10: 0.0311 with lambda 200; 0.0314 with lambda 50.

The networks' settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: none of them was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 305,297 in milliseconds, 2020-01-05 to 2020-08-25.
- 305,297 rows read; skipped: none.
- 35,972 repeats of a user and an item removed, 11.8% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 121,492 of 129,757 users (93.6%), 12,525 of 16,265 items (77.0%) and 207,169 of 269,325 interactions (76.9%).
- Left: 8,265 users, 3,740 items, 62,156 interactions.
