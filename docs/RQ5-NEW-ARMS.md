# RQ5, HSTU and eSASRec against SASRec-CE: registration

Status: registration of RQ5 (D087), recorded in D089 with this file's SHA-256. Written on 2026-12-12, before any run of A6 or A7 on real data: so far the two arms have run only on generated data in the tests (D088). No run of them starts before this file is committed and released. A later change is a dated amendment in D089 that says whether any result of A6 or A7 on real data had been seen. Sections of [SPEC.md](SPEC.md) and [METHODS.md](METHODS.md) are cited by number.

## 1. Question

- **RQ5.** Does HSTU (A6) or eSASRec (A7) reach a higher test NDCG@10 than SASRec trained with full cross-entropy (A2) by more than the smallest effect size of interest, δ = log 1.02 (SPEC 3, METHODS 7.2), when it gets A2's tuning budget and A2's number of seeds? Asked per new arm and per dataset, on MovieLens-1M, Video_Games and Steam with the leave-one-out split.
- Both models are published as improvements over SASRec: HSTU in arXiv:2402.17152, eSASRec in arXiv:2508.06450, with its LiGR blocks from arXiv:2502.03417. The hypothesis is that direction: each beats A2 by more than δ. Section 5 fixes its tests and readings.
- These results enter no family of METHODS 7.4 and no conclusion of RQ1 to RQ4 (section 6).

## 2. Arms

- A6 `hstu` and A7 `esasrec`, in plain PyTorch, as D088 defines them. On small inputs each network agrees with its authors' code within 1e-5 in fp32 (D088): generative-recommenders at `b15aabb` for HSTU; transformer_benchmark at `2b03992` with RecTools v0.13.0 for eSASRec.
- **Objective: full softmax cross-entropy over all items**, the objective of A2. HSTU keeps its L2-normalised vectors and its temperature of 0.05. The question is the architecture. In this study sampled softmax scored below full cross-entropy on all three datasets (`results/analysis/arms.csv`: −4.1%, −4.8% and −1.8% in mean test NDCG@10) and was not shown equivalent to it, so giving the papers' sampled softmax to the new arms would compare architectures under unequal objectives. At 3,416 to 25,612 items full cross-entropy is affordable. The papers' sampled softmax runs only in the anchors (section 4.2).
- **Time (A6 only).** In the relative bias of a position, key j gets the bucket of ts_i − ts_j, where ts_i is the time of the position's own item and the bucket is floor(ln(max(|Δ|, 1)) / 0.301) with Δ in seconds, as in the authors' code. The authors' code instead uses the time of the next item (generative-recommenders `generative_recommenders/research/modeling/sequential/hstu.py`: "Bucketizes timespans based on ts(next-item) - ts(current-item)"). At the last position the next item is the target, whose time A2 never sees, and MovieLens-1M makes that time informative: of all pairs of consecutive interactions of one user there, 53.2% share a second (`same_timestamp_share` in `results/data/stats.csv`). No model here reads a target's time.
- Units: timestamps are converted to whole seconds per dataset (MovieLens-1M as given, Steam days × 86,400, Video_Games milliseconds // 1000). A gap of 0 s and a gap of 1 s fall in the same bucket, so interactions with the same timestamp carry no order through the time bias; their order is the row order of METHODS 2, carried by the positions.
- Fixed, not tuned: HSTU's temperature, its time buckets (129, numbered 0 to 128) and position buckets (one per distance, L of them), and its query, key and value widths (d / heads, as in both of its MovieLens-1M configurations); each model's own initialisation; the input length L of each dataset (METHODS 2: 200, 50, 50).
- Training as METHODS 5.1 (Adam, batch 128, gradient clipping at 5, bf16 autocast); HSTU's network casts its outputs to fp32 before their L2 normalisation, and its scaled logits and its loss are computed in fp32 outside autocast (D088). Evaluation as METHODS 6: fp32, every item scored, history masked.

## 3. Data

- MovieLens-1M, Video_Games and Steam as prepared for M3 (METHODS 1 and 2), leave-one-out (METHODS 3.1). No download beyond the pinned sources of the registry, no new preprocessing: the timestamps are those the prepared logs already hold.
- The setup job prepares the three datasets on the new volume. Every run's manifest must carry the leave-one-out fingerprints of `results/data/stats.csv` (`cef268e2c2b01e98`, `75d6517e6d2ea176`, `80b6e78d66883bf4`); another fingerprint stops the part.
- Every arm reads the sequences of this study's preprocessing. The eSASRec authors report that the MovieLens preprocessing of the HSTU repository does not keep the original order of a user's interactions when timestamps collide, which changed the order of training sequences and 25% of the test set (transformer_benchmark README).
- Not run: the temporal split, the shuffled-order controls, Toys_and_Games (the run configuration refuses both arms on it) and MovieLens-20M (D070).

## 4. Runs

The machine is an RTX 4090 in Runpod's Secure Cloud, data centre EU-RO-1 (D047), a new Pod for every batch (D046), started through the `batch` workflow (D045) with its CPU check (METHODS 9.4), on a new network volume of 30 GB.

Order: the setup job; the pilot (4.1); the anchors with all their reads (4.2); then the datasets one after another, MovieLens-1M, Video_Games, Steam, each with its tuning (4.3), its final runs and its test reads (4.4) before the next dataset starts. Section 7 puts a re-projection of the cost before each dataset's tuning and before its final runs.

### 4.1 Pilot

Batch `rq5-pilot`: on each of the three datasets, for A6, A7 and A2, the two timing runs of the M2 pilot with the parameters `configs/plans/m2-pilot.toml` gives A2 (`time-small`: d 64, 2 blocks, 1 head, shared output; `time-large`: d 256, 3 blocks, 2 heads, separate output; dropout 0.1, learning rate 1e-3, weight decay 0), eSASRec with feed-forward multiplier 4 in both. Seed 0, phase `tune`, 3 epochs each with full validation: 18 runs on one Pod. They read no test data and are not tuning trials. Their epoch times feed the re-projections of section 7; A2 is timed again here, and for nothing else, because times from different Pods are not compared (METHODS 9.4).

### 4.2 Anchors

Batch `rq5-anchor`, as METHODS 11.5: MovieLens-1M, leave-one-out, phase `anchor`, seed 0, each arm with its source's published configuration and objective, evaluated as METHODS 6.

| Arm | Configuration from | Values | Published NDCG@10 | Band, ends included |
|---|---|---|---|---|
| A6 HSTU | `configs/ml-1m/hstu-sampled-softmax-n128-final.gin`, generative-recommenders `b15aabb` | d 50, 2 blocks, 1 head, dropout 0.2, learning rate 1e-3, weight decay 0, L 200, sampled softmax with 128 negatives, temperature 0.05, 101 epochs | 0.1720 (its README) | 0.1620 to 0.1820 |
| A7 eSASRec | `configs/paper/loo/ml_1m.yaml` and the README's hyperparameter table, transformer_benchmark `2b03992` | d 64, 2 blocks, 1 head, dropout 0.1, feed-forward multiplier 4, learning rate 1e-3, weight decay 0, L 200, sampled softmax with 256 negatives, at most 100 epochs, patience 50 | 0.1772 (its README, "Calculated") | 0.1672 to 0.1872 |

- Everything the table leaves out is this study's: Adam, batch 128, gradient clipping at 5, bf16 autocast, the output table shared with the input table, each arm's initialisation of D088, the 8 h guard, and the restored checkpoint with the best validation NDCG@10 (METHODS 5.1, 5.2). d 50 lies outside the search space of section 4.3; an anchor runs its source's configuration.
- The HSTU run has patience 101, so it trains its source's 101 epochs. Both runs have start limit 0, which turns the start rule off, as for the M2 anchors (D040); the sources have no such rule.
- Each source's sampled softmax is used only here. It enters through a parameter that is in no search space. Before the batch it is checked against the source's loss at the pinned commit: on the same inputs and the same drawn negatives the two losses agree within 1e-5 in fp32 (section 9).
- Reads: one read per arm. A second or third read of an arm follows only a change to its code that comes with a test failing before it and an entry in DECISIONS; no arm has a fourth (METHODS 11.5). A value above its band is treated first as leakage: every assertion and every break of `docs/MUTATIONS.md` is run again and the path of the data is inspected by hand. A value below is treated as a problem of the implementation. Where neither finds a fault in the code, the arm has no further read.
- An arm outside its band after its last read is flagged "anchor not reproduced". The flag is a label: it is printed with every result of that arm in section 5 and changes no test, threshold or reading. It does not stop the part.
- All anchor reads, and any code change that follows one, are finished before the first tuning trial.
- Known differences from the sources, kept: this study's preprocessing, split and evaluation; for HSTU the time convention of section 2 and the divisor of D088. HSTU's 0.1720 was computed with the next item's time, on sequences ordered as section 3 describes, with every item but a user's last in training and no validation split, and with only the items of the input window removed from the ranking. The eSASRec authors' recalculation of HSTU on their data gives 0.1719.
- These reads touch the MovieLens-1M test targets that the comparisons of section 5 also use, as the M2 anchors did (METHODS 11.5).

### 4.3 Tuning

Batches `rq5-tune-ml-1m`, `rq5-tune-video-games` and `rq5-tune-steam`: one Optuna study per new arm and dataset on leave-one-out, as A2 had it (METHODS 5.4, D028): **20 trials per study**; TPE with sampler seed 0, its first 5 trials random; the median pruner after 5 complete trials with a warm-up of 10% of the epoch cap, steps counted as D044 states; training seed 0; the objective is the validation NDCG@10 of the restored checkpoint. Failed and pruned trials count toward the 20. Limits of METHODS 5.2 for A1 to A4 (300 epochs, patience 30, 8 h guard) and the start limit of D035.

Search spaces: the shared dimensions of METHODS 5.3 (learning rate log-uniform [1e-4, 1e-2]; d in {64, 128, 256}; blocks in {1, 2, 3}; heads in {1, 2}; dropout uniform [0.1, 0.6]; weight decay in {0, 1e-4, 1e-2}) and output embeddings {shared, separate}, which is A2's space. HSTU adds nothing. eSASRec adds the feed-forward multiplier in {1, 2, 4}, its authors' grid.

A2 is not tuned again and its final runs are not trained again: the comparator is its committed M3 final runs (section 5).

### 4.4 Final runs and test reads

- Batches `rq5-final-ml-1m`, `rq5-final-video-games` and `rq5-final-steam`: each new arm's best trial (D028: the best that finished without pruning, ties to the earlier trial) trained again on leave-one-out with seeds 1 to n, where n is the number of A2's final seeds on that dataset: **10 on MovieLens-1M, 6 on Video_Games, 5 on Steam** (D053, D062, D067). 20, 12 and 10 runs. The seed rule of METHODS 7.5 is not applied again.
- An arm whose study has `truncated_share` above 0.2 has its limits doubled in its final runs: epoch cap, patience, start limit and guard (METHODS 5.2, D030, D035). The share counts trials stopped by the epoch cap, the guard or the start rule, as it did for A2, whose own Steam final runs had doubled limits under this rule (D066).
- Order: seeds as rounds, the two arms in an order drawn within each seed from a generator seeded by the batch's name; 180 s of GPU load before the first run (METHODS 5.5).
- A run that fails is retried once and given up after a second failure (D031). A given-up run is not replaced.
- Test reads: once every run of a batch is trained or given up, `seqrec test` reads the test split of each trained final run once, through the logged reader of METHODS 11.6. The read is refused unless the plan's final runs are exactly one run for each seed 1 to n of each of the two arms, on leave-one-out without shuffling: a missing seed, a second final run of a seed (a tag does not make it another seed) and a final run of any other arm, split, order or dataset each refuse it. The export recounts every read.
- Before the volume is deleted, the final run directories are copied to an archive folder outside the repository, with SHA-256 sums that are checked once after the copy and once more before the deletion.

## 5. Tests and readings

For a new arm X (A6 or A7) and a dataset:

- Unit and scale as METHODS 7.1: one final run, y = log(test NDCG@10 averaged over users). μ_X is the mean of y over X's tested final runs of section 4.4. μ_A2 is the mean of y over A2's final runs on that dataset, leave-one-out and unshuffled, as `results/runs/m3-final-ml-1m.csv`, `m3-final-video-games.csv` and `m3-final-steam.csv` hold them at commit `edcc08c`: 10, 6 and 5 runs.
- Tests: Welch t-tests on y, as METHODS 7.3 and `seqrec/analysis/inference.py` compute them, at α = 0.05 after Holm's correction within the family. Every decision uses unrounded values.

| Family | Test of X against A2 | Count |
|---|---|---|
| F7-ME | minimum effect, one-sided, H0: μ_X − μ_A2 ≤ δ | 2 arms × 3 datasets = 6 |
| F7-D | directional, two-sided, H0: μ_X = μ_A2 | 6 |
| F7-EQ | equivalence, TOST against −δ and +δ; the p-value is the larger of the two | 6 |

- **RQ5 holds for X on a dataset when its F7-ME test is rejected.** It is decided per arm and dataset, by that test alone; the report gives, for each arm, the number of datasets out of 3 on which it holds. A test that is not rejected is never read as absence of an effect (METHODS 7.5).
- Class: each pair of arm and dataset also gets the first class of METHODS 7.3 that applies, from its F7-D and F7-EQ tests, with "the published sign" read as "X ahead of A2": reversed below SESOI, reversed, confirmed below SESOI, confirmed, equivalent, inconclusive. The class is reported beside RQ5's answer and does not change it: "confirmed" says that X is ahead of A2, and RQ5 holds only where X is shown to be ahead by more than δ.
- Incomplete families (D051): Holm's correction uses the size 6 however many datasets have run. A comparison with a p-value is rejected if Holm rejects it with every missing p-value set to 1, not rejected if Holm does not reject it with every missing p-value set to 0, and pending otherwise; nothing pending is reported as a result. A dataset that this part gives up (sections 7 and 8) is recorded in a dated amendment in D089, and from then its tests count as not rejected with p = 1, as D070 did. The part ends when every dataset has its test reads or is given up, so nothing stays pending.
- An arm with fewer than 2 tested runs on a dataset has no test there; its three tests count as not rejected with p = 1.
- Power: each F7-D test reports the directional power function of METHODS 7.5 at δ with α' = 0.05/6, the strictest Holm step of its family; each F7-EQ test reports the equivalence function. Both take n as the smaller of the two arms' numbers of tested runs and σ as the standard deviation of log validation NDCG@10 pooled within the two arms compared: every tested final run of X and every final run of A2 on that dataset. This differs from D051, whose σ is pooled over the five arms of M3 from their first five seeds: that estimate holds neither new arm. A comparison with power below 0.8 is labelled underpowered. METHODS 7.5 defines no power function for the minimum-effect test, which reports none.
- Every difference carries a two-sided 95% Welch interval, which is descriptive.
- The two new arms are not tested against each other, nor against A1, A3, A4 or A5.

## 6. What else is reported, and what does not count

- Descriptive, per new arm and dataset: mean and SD over seeds of test NDCG@10, HR@10, NDCG@20 and HR@20 and of validation NDCG@10; the test-only shuffle that every final read computes (METHODS 3.3); tie rate, truncation, epochs, epoch times, GPU hours and peak memory; the tuned configuration; the anchor values and flags.
- These runs enter no family of METHODS 7.4, no test of RQ1 or RQ2, no conclusion in `results/analysis/conclusions.csv`, no M3 table and nothing of RQ4. `seqrec analyze` refuses an exported batch file that holds their runs, and `seqrec bootstrap` refuses a batch directory that holds a run of either arm.
- Training time is not tested. The time-to-target comparison of METHODS 8 rests on one group of runs on one Pod (METHODS 9.4), which the new arms are not part of.
- No bootstrap over users (METHODS 7.6): the per-user ranks of A2's runs are not in the repository.

## 7. Cost, cap and re-projections

- Prices, read 2026-12-10 at runpod.io/pricing ("Updated December 3, 2026"): RTX 4090 Secure Cloud 0.89 USD per hour, billed per second; network storage 0.07 USD per GB and month, so 2.10 USD per month for 30 GB. Billing as realised for Steam (D070): 0.8969 USD per Pod hour and 1.062 Pod hours per GPU hour of the runs, so 0.9525 USD per GPU hour.
- Base: A2's GPU hours in `results/runs/overview.csv`, tuning (20 trials) plus the leave-one-out final runs without shuffling: B = 0.340 + 0.370 = 0.710 on MovieLens-1M, 1.332 + 0.344 = 1.676 on Video_Games, 6.078 + 1.340 = 7.418 on Steam; 19.61 GPU hours for two arms.
- Estimate before any run. No epoch time of the new arms on this GPU exists, so the base is multiplied by a factor f for both arms: 1.5 low, 2.5 central, 4 worst. HSTU's pointwise attention with its bias has no fused kernel; eSASRec has a feed-forward part up to 4d wide and two gates per block. The table splits the estimate in two: MovieLens-1M with Video_Games, and Steam. Each half adds 1.0 GPU hour, an allowance for the setup job, the pilot, the anchors, the test reads and the export, not a measurement. A half costs 2 · f · ΣB + 1.0 GPU hours, with ΣB over its datasets; the worst case is (2 · 4 · ΣB + 1.0) · 1.1, the factor 1.1 for failed runs and lost Pods. The first two rows hold no storage.

| | GPU hours low / central / worst | USD low / central / worst |
|---|---|---|
| MovieLens-1M and Video_Games | 8.2 / 12.9 / 22.1 | 7.8 / 12.3 / 21.0 |
| Steam | 23.3 / 38.1 / 66.4 | 22.1 / 36.3 / 63.2 |
| Both, with one month of the volume (two in the worst case) | 31.4 / 51.0 / 88.5 | 32.0 / 50.7 / 88.5 |

- **Cap: 88.47 USD** of Runpod charges for this part (Pods, volume, every attempt and loss), the worst case above, 88.4726 USD, rounded to the cent. No money is approved for this part at the time of writing: the owner decides with this estimate (D087), after the price is read again. If he sets a lower amount, that amount is the cap, recorded in a dated amendment in D089 before any run. Each Pod starts only under a written go-ahead kept outside the repository (the price read just before, the worst case, the steps that delete it), after the owner has been told that it starts and has given his word.
- Re-projections. One is made after the pilot, one before each dataset's tuning batch and one before each dataset's final batch. Each reads, just before:
  - C, the charges of this part so far, Pods and volume, from Runpod's billing;
  - g = 0.9525 · p USD per GPU hour, with p the RTX 4090 Secure Cloud price over 0.89;
  - V, one month of the 30 GB volume at the storage price (two months in the worst case). V is added in full although C may already hold part of it, which errs upward.
- What is left, in GPU hours:
  - For a dataset d not yet tuned. For arm X and each timing size, the ratio of X's epoch time to A2's on d at that size, both from `rq5-pilot`, an epoch time being `epoch_train_s_median + epoch_eval_s_median + checkpoint_s / epochs` (as `seqrec budget` reads them). r(X, d) is the mean of the two sizes' ratios and r'(X, d) the larger. H(d) = Σ_X r(X, d) · B(d), and H'(d) the same with r'. The central case counts H(d); the worst case 1.5 · H'(d), since the ratio measures the time of an epoch and not how many epochs a study or a run takes.
  - For a dataset d that is tuned and whose final runs have not run. G(X) is the GPU hours of X's best trial in d's tuning batch file and n its seed count. The central case counts n · Σ_X G(X); the worst case n · Σ_X e(X) · G(X), with e = 1.5, or 2 for an arm whose limits are doubled.
  - An allowance A: 0.5 GPU hours for each dataset whose test reads are still to come (warm-up, test reads, export), and 0.5 more while the anchors have not run.
- Central USD = C + g · (the central counts + A) + V. Worst USD = C + 1.1 · g · (the worst counts + A) + V. The central figure is reported and decides nothing.
- Rule. If the worst figure is above the cap, datasets whose final runs have not started are given up from the end of the order, Steam first, then Video_Games, then MovieLens-1M, each time computing the worst figure again without the dataset, until it is at or below the cap. The work then goes on with what is left. A dataset given up after its tuning keeps its tuning results as description, and its tests count as section 5 states. What is given up stays given up, unless the owner sets a higher cap in a dated amendment in D089 that states which results of the part were known to him then.
- Billing is read before each batch and after it. Charges that reach the cap during a batch stop the batch; its runs that have not finished are given up as section 4.4 states, and the part stops (section 8).

## 8. Stop conditions

Each stops this part until the PM and, where money or scope is concerned, the owner decide:

1. A Pod before this file's release on GitHub, the owner's word on the money and that Pod's written go-ahead (section 7); another GPU type or data centre; capacity refused three times for one batch; three Pods with another CPU in one batch (METHODS 9.4).
2. A manifest whose fingerprint differs from `results/data/stats.csv`; a source whose SHA-256 differs from the pinned one.
3. A pilot run that runs out of GPU memory or fails twice. Batch size, objective, time convention and arms stay as registered.
4. A study with no complete trial or no stopped trial, which leaves no best trial or no truncation share.
5. Charges of this part that reach the cap. A re-projection above the cap is settled by the rule of section 7 and reported to the PM; it needs no decision.
6. Anything that would read test data other than the one logged read per final run and the anchor reads of section 4.2; a fourth anchor read of an arm.
7. A change to METHODS, to sections 2 to 5 of this file or to a committed result of RQ1 to RQ4; a change to the code of A1 to A5 that fails `tests/test_golden.py`; after the first tuning trial, a change to `seqrec/models/hstu.py` or `esasrec.py` or to the way timestamps reach a model.
8. Any outward step other than this file's release on GitHub (a tag, a posting).

## 9. Code

At this file's commit:

- `hstu` and `esasrec` are registered arms with the search spaces of section 4.3 (`seqrec/models/hstu.py`, `esasrec.py`, `seqrec/runner/tune.py`); the authors' code is vendored under `tests/reference/` for the agreement tests (D088, THIRD_PARTY_NOTICES).
- Training batches and the evaluator carry the input items' times to a model that reads them; a target's time reaches no model (D088).
- A run configuration of either arm on Toys_and_Games is refused; `seqrec analyze` refuses an exported batch file that holds their runs and `seqrec bootstrap` a batch directory that holds a run of either; `seqrec test` refuses a final plan that holds either arm unless it meets the rule of section 4.4.
- A1 to A5 are unchanged: `tests/test_golden.py` trains each for two epochs on generated data and compares its losses, validation and test metrics and scores with values recorded at `edcc08c`, as D088 states.

Added later, each with tests on generated data and a dated amendment in D089; none changes a rule of this file:

- before the pilot: the plans of section 4 (`configs/plans/rq5-*.toml`) and their writer, and the re-projections of section 7;
- before the anchors: each source's sampled softmax, checked against the source's code;
- before the first test read of a final run: the analysis of section 5, committed with its tests.

## 10. Limits

- This file was written after every M3 result was public, A2's test values among them. The objective, the tuning budget, the seed counts and the search space of the new arms were fixed with those values known; the choice of full cross-entropy cites them (section 2). No result of A6 or A7 on real data existed.
- A2's runs are those of M3, trained earlier on other Pods of the same GPU type and data centre and on earlier commits. The golden test compares, on a CPU and on generated data, two epochs of each of A1 to A5 with values recorded at `edcc08c`: metrics exactly on a machine with the record's torch build and CPU instruction set and within 1e-6 on any other, losses and scores within 1e-5. D088 states what that lets through. It does not rerun a GPU result. Kernels are not deterministic (METHODS 5.1), which the seeds cover.
- The search space is METHODS 5.3's. HSTU-large's 8 blocks and the 4 blocks and 4 or 8 heads of the eSASRec authors' grid lie outside it, as does the d 50 of HSTU's published MovieLens-1M configurations, and L is fixed per dataset. A result is one about these architectures at this study's sizes and sequence lengths, not about the long-sequence settings HSTU was built for (D087).
- Full cross-entropy replaces the papers' sampled softmax, and HSTU reads its own item's time where its authors' code reads the next item's. A difference from a published number can come from either.
- Steam's timestamps are days, so every gap inside a sequence is 0 or a whole number of days (0 for 19.2% of consecutive pairs) and the time bias has less to read there.
- One tuning seed; 20 trials; 5 runs per arm on Steam. Power is reported per comparison.
- Whether a dataset is given up for cost is settled by a rule (section 7), and for the later datasets it is settled after the earlier ones' results are known. A given-up dataset counts as not rejected, so giving one up can remove a rejection and cannot add one.
- The MovieLens-1M test targets have been read by the M2 anchors and the M3 runs, and are read by the anchor runs here.
- Six tests per family, corrected within the family and not across the three families.
