With one seed, the best trained network is not shown to beat the best simple model on this file: SASRec-CE scores 3.7% higher in NDCG@10 than MostPop, which is fitted in seconds (95% interval -18.8% to +33.6%), on the test items of 3,091 users. The comparison speaks of 3,091 of the 58,298 customers in the file, 5.3%: the regulars, each with three orders and five different items or more. `--core 2` lets the models learn from more customers and asks about the same regulars.

Until it is, use MostPop: of the simple models it was ahead on validation, the order before each customer's last. This file does not separate MostPop from BM25 item-item: on the test items of 3,091 users MostPop scores 31.7% higher in NDCG@10 (95% interval -4.9% to +82.4%).

MostPop goes by the best sellers. `uv run seqrec lists cosmetics.csv.gz --model mostpop` fits it to all rows and writes ten items for each customer. `--for-sale FILE` keeps the lists to what you still sell. To serve them live, build the default bundle of recserve, which needs no training: it joins ALS with counts of items bought close together and with best sellers. In a clone of https://github.com/sHyanorn/recserve, `make split CSV=orders.csv DATA=shop` prints the commands that build and serve it. Its lists were not scored here. From recserve 0.4.0 on, its `compare-bundles` says whether they beat the best sellers on your orders: https://github.com/sHyanorn/recserve/blob/main/tools/bundle/README.md.

Of the trained networks SASRec-CE was ahead on validation. This file does not separate SASRec-CE from SASRec-SS: on the test items of 3,091 users SASRec-CE scores 18.5% higher in NDCG@10 (95% interval -1.9% to +44.9%).

The intervals hold for these trained models: they draw the 3,091 test users anew and know one seed per arm. Whether the loss makes the difference with these settings takes 5 seeds: --seeds 1 2 3 4 5.

The question is what a user's next order holds. 3,091 of 33,975 users have the three orders it takes: the last is the test, the one before it validation, and the history is all rows from before the order. Rows of one user and time are one order. The item asked for is one of the order that the user had not bought before, the first by event id.

| Arm | Settings | Seeds | Validation NDCG@10 | Test NDCG@10 | Test HR@10 | Against MostPop (95% interval) | Best epoch | Stopped by | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| SASRec-CE | Video_Games | 1 | 0.0229 | 0.0190 | 0.0372 | +3.7% (-18.8% to +33.6%) | 65 of 80 | no_start | 146.6 |
| SASRec-BCE | Video_Games | 1 | 0.0224 | 0.0154 | 0.0275 | -16.0% (-34.2% to +6.8%) | 30 of 80 | no_start | 88.0 |
| SASRec-SS | Video_Games | 1 | 0.0223 | 0.0160 | 0.0304 | -12.5% (-32.9% to +14.1%) | 9 of 80 | no_start | 158.8 |
| MostPop | | 1 | 0.0176 | 0.0183 | 0.0336 | reference | | | 0.0 |
| BM25 item-item | | 1 | 0.0175 | 0.0139 | 0.0259 | -24.0% (-45.2% to +5.2%) | | | 0.0 |
| Transition | | 1 | 0.0134 | 0.0119 | 0.0230 | -35.0% (-50.8% to -15.8%) | | | 0.0 |
| ALS | | 1 | 0.0122 | 0.0111 | 0.0210 | -39.4% (-57.4% to -14.9%) | | | 0.0 |

SASRec-CE, SASRec-SS and SASRec-BCE stopped at a limit, not by patience, which counts once a run beats MostPop by half. Where the best epoch is near the last one, more epochs may raise the score: `--max-epochs` sets the limit, in another `--dir`.
The settings are those the study tuned on Video_Games, which every file gets without --settings. That they suit your file is a guess: nothing was tuned on it.
Every loss had the settings of this one dataset. On some of the four shops' files this was measured on, another choice turned the order of full cross-entropy and sampled softmax round. `--settings all` gives each loss its own best of the study's three on validation, and trains the first seed three times for it.

What was read:

- User from 'user_id', item from 'parent_asin', time from 'timestamp'; times: 635,827 in milliseconds, 2019-10-01 to 2019-12-09.
- 635,827 rows read; skipped: none.
- 21,079 repeats of a user and an item removed, 3.3% of the rows; the earliest of each stays.
- A repeat is a customer coming back to an item. The study recommends only items new to the customer, so this comparison says nothing about repeat purchases.
- The 5-core drops 24,323 of 58,298 users (41.7%), 16,447 of 34,259 items (48.0%) and 94,568 of 614,748 interactions (15.4%).
- Left: 33,975 users, 17,812 items, 520,180 interactions.
