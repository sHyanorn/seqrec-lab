Use EASE: it was ahead on validation, the order before each customer's last. On the test items of 94,253 users EASE scores 6.8% higher in NDCG@10 than ALS (95% interval +5.0% to +8.6%), so they bear the choice out. The comparison speaks of 94,253 of the 2,762,476 customers in the file, 3.4%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

EASE goes by a weight for each pair of items, fitted to who bought what. Validation chose lambda 50. `uv run seqrec lists video-games.csv.gz --model ease` fits it to all rows, with the setting that it chooses in the same way, and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. recserve serves lists live, and they differ from these: its default bundle needs no training and joins ALS, in a setting of its own, with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

The intervals draw the 94,253 test users anew.

The question is what a user's next order holds. 94,253 of 94,253 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id. The models have also learned from what other customers bought after that order, which nobody has yet on the day the lists are written.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against EASE (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| EASE | lambda 50 | 1 | 0.0548 | 0.0476 | 0.0835 | reference | | | 1.7 |
| ALS | 256 factors, regularization 200, alpha 100, 15 rounds | 1 | 0.0532 | 0.0446 | 0.0809 | -6.3% (-7.9% to -4.7%) | | | 3.1 |
| BM25 item-item | K1 1.2, B 0, all neighbours | 1 | 0.0473 | 0.0403 | 0.0723 | -15.4% (-16.8% to -13.9%) | | | 1.9 |
| Transition | | 1 | 0.0464 | 0.0405 | 0.0663 | -15.0% (-17.1% to -12.9%) | | | 2.1 |
| MostPop | | 1 | 0.0136 | 0.0126 | 0.0250 | -73.5% (-74.7% to -72.2%) | | | 0.7 |


BM25 item-item kept the setting that scored highest for it on validation, NDCG@10: 0.0428 with K1 100, B 0.25, all neighbours; 0.0473 with K1 1.2, B 0, all neighbours.

ALS kept the setting that scored highest for it on validation, NDCG@10: 0.0532 with 256 factors, regularization 200, alpha 100, 15 rounds; 0.0447 with 256 factors, regularization 50, alpha 10, 5 rounds.

EASE kept the setting that scored highest for it on validation, NDCG@10: 0.0540 with lambda 200; 0.0548 with lambda 50.


What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 4,544,191 in milliseconds, 2001-09-09 to 2023-09-12.
- 4,555,500 rows read; skipped: unusable time 11,309.
- Unusable time: line 94, 95, 236, 3197, 5208, ....
- Every such row is in bad-rows.csv.
- 0 repeats of a user and an item removed, 0.0% of the rows; the earliest of each stays.
- The 5-core drops 2,668,223 of 2,762,476 users (96.6%), 111,640 of 137,013 items (81.5%) and 3,734,929 of 4,544,191 interactions (82.2%).
- Left: 94,253 users, 25,373 items, 809,262 interactions.
