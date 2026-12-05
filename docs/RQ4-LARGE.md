# RQ4 on a large catalogue: registration

Status: registration of the second part of D083, recorded in D085 with this file's SHA-256. Written on 2026-12-05, before any Toys_and_Games file was downloaded and before any run on it. A later change is a dated amendment in D085 that says whether any Toys_and_Games result had been seen. Reference numbers point to [SPEC.md](SPEC.md#12-references).

## 1. Questions

- **RQ4 at a size where approximate search is used in practice (D015).** For item embeddings trained with each of A1 to A4, how do faiss HNSW and IVF-Flat compare with exact search on recall@10, NDCG@10 and per-query latency on a catalogue above 100k items? Exploratory hypothesis (SPEC 3, METHODS 10): at fixed index parameters, recall@10 differs across training objectives by more than 0.02. Its readings are fixed in section 5.
- **Descriptive only:** test NDCG@10 of A1 to A4 on this catalogue, and their training time, epochs, GPU hours and peak memory.

These results enter no family of METHODS 7.4 and no conclusion of RQ1 or RQ2 (section 6).

## 2. Data

- Source: Amazon Reviews 2023 [19], category Toys_and_Games, the 0-core `rating_only` file of the official benchmark release, https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only/Toys_and_Games.csv.gz: 386,536,494 bytes by an HTTP HEAD request on 2026-12-05T12:22:46Z (Last-Modified 2025-01-16). It has the columns of Video_Games' file and is read by the same reader (METHODS 1).
- Published sizes (amazon-reviews-2023.github.io, read 2026-12-05): 8.1M users, 890.7K items and 16.1M ratings in the 0-core file; 432.3K users, 162.0K items and 3.9M ratings in the official 5-core table.
- Integrity: the site states no checksum. `seqrec data prepare` records the file's SHA-256 at the first download (`results/data/sources.csv`), and the registry pins that value in D086 before any run.
- Terms: the site states no licence or terms of use, shows "Copyright © 2024, McAuley Lab" and asks for citation of [19]. This is the reading D005 accepted for Video_Games of the same release. Nothing is redistributed (SPEC 4).
- Preprocessing: METHODS 2 with L = 50, as for Video_Games. Only the leave-one-out split (METHODS 3.1) is built; the temporal split is not.
- Statistics: users, items and interactions after preprocessing are compared with the official 5-core table (METHODS 2). A difference above 1% that the table's rounding does not cover (a row with `needs_explanation` in `results/data/published_comparison.csv`) is explained in D086 before any run.
- Size: about 162,000 items, above the 100k of D015, and about 432,300 users, each with one validation query.

## 3. Runs

Arms A1 SASRec-BCE, A2 SASRec-CE, A3 SASRec-SS and A4 gSASRec (METHODS 4.1, 4.3), trained by the code of the M3 runs: batch 128, bf16 autocast with TF32 allowed (METHODS 5.1), evaluation in fp32 over every item with the history masked (METHODS 6). BERT4Rec, the floor baselines, the temporal split and the shuffled-order controls are not run. The machine is an RTX 4090 in Runpod's Secure Cloud, data centre EU-RO-1 (D047), a new Pod for every batch (D046), started through the `batch` workflow (D045) with its CPU check (METHODS 9.4), on a new network volume of 30 GB.

### 3.1 Pilot

Batch `rq4-pilot-toys-and-games`: the eight timing runs of the M2 pilot for A1 to A4 (`time-small` and `time-large`, with the parameters `configs/plans/m2-pilot.toml` gives them), on Toys_and_Games, seed 0, phase `tune`, 3 epochs each with full validation. They read no test data and are not tuning trials. Their epoch times feed the re-projection of section 7.

### 3.2 Tuning

Batch `rq4-tune-toys-and-games`: one Optuna study per arm on leave-one-out, as METHODS 5.4 and D028 state, with **10 trials per study**, the budget METHODS 5.4 gives MovieLens-20M, the dataset with the most interactions. METHODS 5.3's search spaces; TPE with a fixed seed, its first 5 trials random; the median pruner after 5 complete trials with a warm-up of 10% of the epoch cap, steps counted as D044 states; training seed 0; the objective is the validation NDCG@10 of the restored checkpoint. Failed and pruned trials count toward the 10. Limits of METHODS 5.2 (300 epochs, patience 30, 8 h guard) and the start limit of D035. Jobs last at most 22 h each.

### 3.3 Final runs and test reads

- Batch `rq4-final-toys-and-games`: each arm's best trial (D028: the best that finished without pruning, ties to the earlier trial) trained again with seeds 1 to 5 on leave-one-out, 20 runs in all.
- Five seeds, fixed. The rule of METHODS 7.5 sets the seed count for the confirmatory families, which these runs do not enter.
- An arm whose study has `truncated_share` above 0.2 in `tuning_best.csv` (METHODS 5.2; D030: the share among the trials that stopped by patience, the epoch cap, the guard or the start limit of D035) has its limits doubled in its final runs, as `seqrec final-plan` doubles them: epoch cap, patience, start limit and guard.
- Order: seeds as rounds, the four arms in an order drawn within each seed from a generator seeded by the dataset's name, as for the time-to-target group of METHODS 9.4; 180 s of GPU load before the first run (METHODS 5.5). `seqrec final-plan` writes the plan from `tuning_best.csv`.
- A run that fails is retried once and given up after a second failure (D031). A given-up run is not replaced.
- Test reads: once every run is trained or given up, `seqrec test` reads the test split of each trained final run once, through the logged reader of METHODS 11.6. That read computes test NDCG@10, HR@10, NDCG@20, HR@20 and the test-only shuffle (METHODS 3.3). The export recounts every read. No seed record (D064) is used: the read is refused unless the plan holds seeds 1 to 5 of each of the four arms.
- Before the volume is deleted, the final run directories are copied to a new archive folder with SHA-256 sums, verified twice.

## 4. RQ4 measures

As D084 states them for the three studied datasets, with the values below for this catalogue.

- Runs: every final run of section 3.3 with a checkpoint.
- Reproduction before any measure, as in D084: each `best.pt` hashes to its `checkpoint_hash`; the manifest's fingerprints equal those of the data prepared on the laptop; validation NDCG@10 recomputed on CPU lies within 1e-3 of the run's `summary.json`. A run that fails any of these stops RQ4 on this catalogue until the cause is known.
- Test isolation, as in D084: only `best.pt`, `config.json`, `manifest.json` and `summary.json` of each run are copied from the archive; RQ4 uses the stand-in that raises on any access to the test split; the NDCG change uses the validation targets.
- Items, queries, the exact reference, recall@10, ΔNDCG@10 (validation queries and targets, history masked, k' = min(N, 10 + h)) and the checks on every run: as D084.
- Indexes (faiss-cpu 1.16.1, inner product): `IndexFlatIP`; `IndexHNSWFlat` with M = 32 and efConstruction = 40; `IndexIVFFlat` with an `IndexFlatIP` quantizer and nlist = round(√N), trained with faiss's k-means settings as in D084. Those settings train on at most 256 × nlist item vectors, sampled with faiss's fixed seed when N is larger: here about 102,900 of about 162,000, while the studied catalogues are all below that size and train on every item. Each index is built on one thread with items added in id order.
- Search points: efSearch in {16, 32, 64, 128, 256}; nprobe in {1, 2, 4, 8, 16, 32, 64} up to nlist, plus the primary point. Primary points: efSearch 16 and nprobe = round(nlist / 10). At N = 162,000 these give nlist 402 and nprobe 40; the values follow the N that preprocessing gives.
- Latency: as D084, at the primary points, in an exclusive slot under WSL2 on the laptop (Intel Core Ultra 7 256V).

## 5. Hypothesis and readings

For HNSW and for IVF-Flat, each at its primary point of section 4 (efSearch 16; nprobe = round(nlist / 10), with Python's `round`), separately; the two indexes get separate readings and no joint one:

- recall@10 of a user: the share of the index's top 10, without history masking, whose exact score is at least the 10th largest exact score over all items, so a tie at rank 10 counts as found; a place the index leaves empty counts as a miss (D084). A run's recall@10 is the mean over all its validation users.
- Unit: one final run (METHODS 7.1): 5 per arm (seeds 1 to 5), fewer if runs were given up (section 3.3). Only runs that pass every check of section 4 count; a run that fails one and cannot be repaired stays out, and the report names it.
- For each of the 6 pairs of arms (a, b), the Welch 95% interval of mean recall@10 of a minus that of b: diff ± t(0.975, df) · se, where se = √(s_a²/n_a + s_b²/n_b) with sample variances, df is the Welch-Satterthwaite value (not rounded) and t is the Student t quantile at that df, as `welch` of `seqrec/analysis/inference.py` computes them. A pair has no interval when one of its arms has fewer than 2 runs, or when both sample variances are exactly 0. Values are compared with the thresholds unrounded.
- **Holds** for that index when at least one pair's interval lies wholly above 0.02 or wholly below −0.02 (lower end > 0.02, or upper end < −0.02).
- **Does not hold** when all 6 pairs have an interval and each lies within [−0.02, 0.02] (lower end ≥ −0.02 and upper end ≤ 0.02).
- **Not decided** otherwise: no interval lies wholly beyond ±0.02, and at least one pair has no interval or an interval that reaches past −0.02 or 0.02.
- D084 defines the same three readings, "holds", "does not hold" and "not decided", with the same conditions, for the three studied datasets.
- No multiplicity correction across the 12 intervals; all of it is exploratory (METHODS 10). The readings on this catalogue are reported beside those of the studied datasets and are not pooled with them.

## 6. What else is reported, and what does not count

- Descriptive: recall@10 and ΔNDCG@10 at every search point; the share of users whose list holds fewer than 10 items after the history is dropped; latency with its spread; test NDCG@10, HR@10, NDCG@20 and HR@20 per arm (mean and SD over the 5 seeds); training time, epochs, truncation, GPU hours and peak memory per arm.
- These runs enter no family of METHODS 7.4, no test of RQ1 or RQ2, no conclusion in `results/analysis/conclusions.csv` and no M3 table of the report. Their test NDCG@10 is not tested against the studied datasets' values: the tuning budget differs (10 trials against 20) and so does the data.

## 7. Cost, cap and re-projections

- Prices, read 2026-12-05 at runpod.io/pricing ("Updated December 3, 2026"): RTX 4090 Secure Cloud 0.89 USD per hour, billed per second; network storage 0.07 USD per GB and month below 1 TB, so 2.10 USD per month for 30 GB. Billing as realised for Steam (D070): 0.8969 USD per Pod hour and 1.062 Pod hours per GPU hour of the runs, 0.9525 USD per GPU hour.
- Estimate before any run. Base: Video_Games' GPU hours per arm in `results/runs/overview.csv` (tuning, 20 trials: A1 1.548, A2 1.332, A3 1.966, A4 2.064; final runs, 6 seeds: 0.336, 0.344, 0.538, 0.781), taken at 10/20 and 5/6. Epoch times of Video_Games: per arm, the median over its 6 leave-one-out final runs without shuffling of each run's `epoch_train_s_median` and `epoch_eval_s_median` in `results/runs/m3-final-video-games.csv` (training A1 2.48, A2 2.85, A3 3.29, A4 3.45 s; evaluation 0.89, 0.88, 1.12, 0.60 s). From the published 5-core sizes, Toys_and_Games has 4.56 times the users (432.3K against 94.8K) and 6.33 times the items (162.0K against 25.6K). Time per epoch relative to Video_Games: low, every part scales with users and A2's training step 1.5 times more; high, training scales with users and A2's step 2.5 times more, and evaluation with users times items (28.9). Ratios: A2 6.3 to 15.5, A1 4.6 to 11.0, A3 4.6 to 10.7, A4 4.6 to 8.2. With S the sum over arms of ratio times scaled GPU hours: low = 0.75 · S_low + 2.3; central = S_mean + 2.3, with the mean of each arm's two ratios; worst = (1.5 · S_high + 2.3) × 1.1. The 2.3 GPU hours are an allowance for the setup job (tests, preparation, environment check), the pilot and the test reads, not a measurement; the factor 1.1 allows for failed runs and lost Pods. Result: 21.1, 42.5 and 94.0 GPU hours; at 0.9525 USD per GPU hour plus one month of the volume (two in the worst case), 22.2, 42.6 and 93.7 USD (worst case unrounded 93.73).
- **Cap: 93.73 USD** of Runpod charges for this part (Pods, volume, every attempt and loss), the worst case above. The owner approved a top-up of 100 USD on 2026-12-05 for this part and M4's RQ3 sessions (about 14.3 USD). Each Pod starts only under a written release kept outside the repository (the price read just before, the worst case, the steps that delete it), after the owner has been told that it starts and has given his word.
- Price factor p: the RTX 4090 Secure Cloud price read just before a re-projection, over 0.89. A GPU hour costs 0.9525 · p USD.
- Re-projection after the pilot, before any tuning trial. For arm a and each timing size, the ratio of the Toys_and_Games epoch time to Video_Games' at the same size in `results/runs/m2-pilot.csv`, an epoch time being `epoch_train_s_median + epoch_eval_s_median + checkpoint_s / epochs` (as `seqrec budget` reads them). Central r_a is the mean of the two sizes' ratios, worst r_a the larger. With H = Σ_a r_a · (T_a / 2 + 5 F_a / 6), T_a and F_a Video_Games' tuning and final GPU hours above: central GPU hours = H + 2.3, worst = (1.5 · H + 2.3) × 1.1. USD = GPU hours × 0.9525 · p, plus 2.10 USD of volume (4.20 in the worst case). A worst case above the cap stops the part.
- Re-projection after tuning, before any final run. C is the charges of this part so far, Pods and volume, read from Runpod's billing. G_a is the GPU hours of arm a's best trial in the tuning batch file. Central USD = C + (5 · Σ_a G_a + 0.5) × 0.9525 · p + 2.10; worst USD = C + (5 · Σ_a e_a · G_a + 0.5) × 1.1 × 0.9525 · p + 4.20, with e_a = 1.5, or 2 for an arm whose limits are doubled. The 0.5 GPU hours cover the test reads and the export. A worst case above the cap stops the part.

## 8. Stop conditions

Each stops this part until the PM and, where money or scope is concerned, the owner decide:

1. Preparation on the laptop with a peak resident memory above 9 GiB; a `needs_explanation` row for Toys_and_Games in `results/data/published_comparison.csv` without a known cause; 100,000 items or fewer after preprocessing; a later download whose size or SHA-256 differs from the pinned one.
2. A Pod before the top-up, the owner's word and a written release; another GPU type or data centre; capacity refused three times for one batch; three Pods with another CPU in one batch (METHODS 9.4).
3. A pilot run that runs out of GPU memory or fails twice. Batch size, loss implementation and arms stay as registered.
4. A study with no complete trial or no stopped trial, which leaves `seqrec final-plan` without a best trial or a truncation share.
5. A re-projection whose worst case exceeds the cap; charges of this part that reach the cap.
6. Anything that would read test data other than the one logged read per final run; a change to METHODS, to the readings of section 5 or to the measures of D084 after any Toys_and_Games result.
7. A checkpoint, hash or fingerprint that does not reproduce on the laptop (section 4).
8. Any outward step (a tag, a release, a posting).

## 9. Code

- `toys-and-games` in the dataset registry (URL, L = 50, SHA-256 pinned after the first download). It is prepared only when named (`seqrec data prepare --datasets toys-and-games`, or the `datasets` input of the batch workflow's setup), with the leave-one-out split only.
- A run configuration on it is refused unless it is on leave-one-out, unshuffled and one of A1 to A4.
- `seqrec final-plan` writes the plan of section 3.3; `seqrec test` checks its seeds without a seed record; `seqrec analyze` and `seqrec bootstrap` refuse its runs.
- `configs/published_stats.csv` holds the official 5-core sizes; `DATASETS` in `scripts/cloud/batch_steps.sh` names it.
- The RQ4 code is that of the first part (D084).

## 10. Limits

- Ten tuning trials per arm, half of the studied datasets' budget: the configurations are tuned less.
- One dataset and 5 runs per arm; 12 intervals without correction; exploratory.
- The arms keep their tuned sizes (d from 64 to 256), so a difference is one between tuned configurations; latency is not attributed to the objective.
- The validation targets chose each run's checkpoint, so NDCG levels run high; the change an index makes is what is measured.
- The official 5-core has about 9.0 ratings per user, so few histories should exceed L = 50; the length quantiles in `results/data/stats.csv` will show how many do.
