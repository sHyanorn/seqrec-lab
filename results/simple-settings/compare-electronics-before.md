With one seed, the best trained network beats the best simple model on this file: SASRec-SS scores 36.4% higher in NDCG@10 than ALS, which is fitted in seconds (95% interval +17.1% to +60.0%), on the test items of 6,216 users. The comparison speaks of 6,216 of the 129,757 customers in the file, 4.8%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

So use SASRec-SS: of the trained networks it was ahead on validation, the order before each customer's last. This file does not separate SASRec-SS from SASRec-CE: on the test items of 6,216 users SASRec-SS scores 3.0% higher in NDCG@10 (95% interval -4.0% to +10.9%).

The intervals hold for these trained models: they draw the 6,216 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 6,216 of 8,265 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against ALS (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| SASRec-SS | Video_Games | 1 | 0.0298 | 0.0259 | 0.0484 | +36.4% (+17.1% to +60.0%) | 19 of 79 | patience | 33.3 |
| SASRec-CE | Video_Games | 1 | 0.0281 | 0.0251 | 0.0467 | +32.5% (+13.2% to +55.8%) | 47 of 77 | patience | 31.0 |
| SASRec-BCE | Video_Games | 1 | 0.0253 | 0.0215 | 0.0413 | +13.2% (-4.0% to +34.3%) | 47 of 77 | patience | 20.0 |
| ALS | | 1 | 0.0200 | 0.0190 | 0.0357 | reference | | | 0.0 |
| BM25 item-item | | 1 | 0.0199 | 0.0178 | 0.0306 | -6.3% (-21.8% to +12.1%) | | | 0.0 |
| Transition | | 1 | 0.0191 | 0.0161 | 0.0280 | -15.4% (-29.9% to +2.1%) | | | 0.0 |
| MostPop | | 1 | 0.0161 | 0.0125 | 0.0246 | -34.2% (-47.6% to -17.9%) | | | 0.0 |

The settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: nothing was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 305,297 in milliseconds, 2020-01-05 to 2020-08-25.
- 305,297 rows read; skipped: none.
- 35,972 repeats of a user and an item removed, 11.8% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 121,492 of 129,757 users (93.6%), 12,525 of 16,265 items (77.0%) and 207,169 of 269,325 interactions (76.9%).
- Left: 8,265 users, 3,740 items, 62,156 interactions.
