# Report: RQ1, RQ2 and RQ4

seqrec-lab compares SASRec trained with four objectives, BCE with one negative (SASRec-BCE), full softmax cross-entropy (SASRec-CE), sampled softmax (SASRec-SS) and gBCE (gSASRec), with BERT4Rec on MovieLens-1M, Video_Games and Steam. Every neural arm was tuned with the same trial budget, trained with five to ten seeds on a rented RTX 4090 and evaluated against the full catalogue. The methods were registered at commit 569676f, before any model was trained on real data (D014), and the tests below are the registered ones. This report covers RQ1, whether published quality gaps hold, RQ2, what the training objectives cost, and the first part of RQ4, approximate search on the learned item vectors (section 8). RQ3 did not run, and the large-catalogue part of RQ4 ended after its pilot (sections 3 and 12).

<!-- BEGIN generated:results-table -->
| | MovieLens-1M | Video_Games | Steam |
|---|---|---|---|
| Final runs | 99 in the batch, 2.88 GPU hours; ten seeds per neural arm in leave-one-out | 65 in the batch, 28.50 GPU hours; six seeds per neural arm in leave-one-out | 59 in the batch, 50.56 GPU hours; five seeds per neural arm in leave-one-out |
| SASRec-CE over SASRec-BCE | +34.3% (+32.4% to +36.2%) | +39.7% (+38.2% to +41.3%) | +26.5% (+25.5% to +27.4%) |
| SASRec-CE over BERT4Rec | +19.5% (+9.6% to +30.3%) | +22.8% (+21.3% to +24.3%) | +2.9% (+2.1% to +3.7%) |
| gSASRec against SASRec-CE | -4.1% (-5.0% to -3.1%) | -8.0% (-8.4% to -7.5%) | -1.3% (-2.0% to -0.7%) |
| H1a: SASRec-CE is not below BERT4Rec by more than the SESOI | supported | not registered | not registered |
| H1b: SASRec-CE, gSASRec and BERT4Rec are each above SASRec-BCE by more than the SESOI | not supported | supported | supported |
| H2a: SASRec-CE reaches the target sooner than SASRec-BCE, SASRec-SS and gSASRec, on seeds 1 to 5 trained on one Pod | supported, resting on censored runs: 14 of the 15 runs of the other arms never reach the target | not supported | supported; the five SASRec-BCE runs never reach the target |
| H2b: sampled softmax and gBCE are equivalent to full cross-entropy within the SESOI | not supported | not supported | not supported |
| H2b: BCE with one negative is worse than full cross-entropy by more than the SESOI | supported | supported | supported |
<!-- END generated:results-table -->

A difference compares two arms' means over runs of log NDCG@10 on leave-one-out and is shown as a relative difference, exp(difference) − 1, with a descriptive 95% Welch interval; the smallest effect of interest (SESOI) is 2%. A batch also holds the temporal-split runs, the floor baselines and the shuffled-order controls. The target of H2a is 95% of the highest mean best validation NDCG@10 among the four SASRec-backbone arms, which is SASRec-CE's on every dataset. [4] is the gSASRec paper and [5] Klenitskiy and Vasilev (2023); references are listed in [SPEC section 12](SPEC.md#12-references).

- **SASRec-CE has the highest mean NDCG@10 on every dataset.** It is above SASRec-BCE by 26.5% to 39.7% and above BERT4Rec by 2.9% to 22.8%, and gSASRec is 1.3% to 8.0% below it; each of these directional tests rejects on all three datasets (section 4). BCE with one negative is worse than full cross-entropy by more than the SESOI on all three; sampled softmax and gBCE are shown equivalent to it on none, and sampled softmax has no registered test for a difference from it.
- **On Steam, both published gaps over BERT4Rec reverse.** SASRec-CE scores 2.9% above BERT4Rec, against the order [5] reports, and gSASRec scores 1.5% above BERT4Rec where [4] has it 1.5% below; both directional tests reject and neither equivalence test does (section 4). gSASRec's gap, like [4]'s, is under the 2% SESOI. Our BERT4Rec on Steam scores 0.0718, between the values of [5] (0.0662) and [4] (0.0746); a BERT4Rec at [4]'s value would be above our SASRec-CE (0.0739) and gSASRec (0.0730) (Limits).
- **On MovieLens-1M the published gaps of SASRec-CE and gSASRec over BERT4Rec are confirmed** (section 4), with two qualifications: every directional and equivalence comparison there is underpowered, and its test targets were read for anchor checks before the final runs. H1b is not supported there because the minimum-effect test of BERT4Rec against SASRec-BCE is not rejected.
- **SASRec-CE reaches the validation target sooner** than SASRec-BCE, sampled softmax and gSASRec on MovieLens-1M and Steam (H2a); on MovieLens-1M 14 of the 15 runs of the other arms never reach it. On Video_Games the test against sampled softmax is not rejected (p = 0.21).

## 1. Question and position

BERT4Rec [2] was reported to beat SASRec [1]. Later work traced most of that gap to SASRec's original objective, BCE with one sampled negative, and to training length: with the original code, [3] reproduces BERT4Rec's reported quality only after training up to 30 times longer than its default configuration, and its own implementation reproduces it on 3 of 4 datasets with up to 95% less training time; [4] attributes the gap to overconfidence under negative sampling, and [5] finds SASRec with full cross-entropy ahead of BERT4Rec on most datasets, Steam excepted. These studies tune with unequal or unstated budgets and do not state how many training runs stand behind a reported Transformer result (SPEC 2). The direction of RQ1 and the ordering of RQ2 were therefore largely known; what this study adds is the size of each effect with run-to-run uncertainty, under equal tuning and the registered tests.

## 2. Methods and registration

The methods, hypotheses, tests and families are in [METHODS.md](METHODS.md), frozen at 569676f (D014); section 9.4, the timing protocol, was added in 50f0df7, the only later change. In brief:

- **Data and splits.** 5-core filtering; leave-one-out is primary, a global temporal split secondary (METHODS 2, 3). Statistics are in `results/data/stats.csv`.
- **Arms.** SASRec with BCE and one negative (SASRec-BCE), full softmax cross-entropy (SASRec-CE), sampled softmax (SASRec-SS) and gBCE (gSASRec); BERT4Rec with the Cloze objective; MostPop and a first-order transition model as floors (SPEC 6).
- **Tuning.** One Optuna TPE study of 20 trials per arm and dataset, on validation data only, with median pruning (METHODS 5.4). An arm whose study has more than 20% truncated trials doubles the limits of its final runs (METHODS 5.2).
- **Final runs.** The best trial of each study, with five to ten seeds on leave-one-out as the power rule of METHODS 7.5 sets them from the first five seeds, and five on the temporal split. Each final run reads the test data once, through a logged reader.
- **Evaluation.** NDCG@10 over the full catalogue, history items excluded, ties counted pessimistically (METHODS 6).
- **Tests.** Welch t-tests on the log of each run's NDCG@10: directional, non-inferiority (H1a), minimum effect (H1b, BCE in H2b, shuffled order), and TOST equivalence (sampled softmax and gBCE in H2b, published gaps). Holm's correction within each registered family at α = 0.05 (METHODS 7.3, 7.4). H2a uses one-sided exact Mann-Whitney tests on time to target (METHODS 8).
- **Checks.** CI recomputes the four analysis tables and the run summaries from the committed batch files, checks the bootstrap tables against them, and regenerates every table in this report (D081, D082). The silent-error and whole-diff reviews of METHODS 11.7 led to two code fixes and one test fix, none of which changed a committed number (D080).

## 3. Deviations from the registration

The analysis is that of METHODS 7 to 10 apart from the deviations below. Each names the registered item, what was done instead or not done, and the decision that made the change, with when it was made relative to the first test read of a final run, MovieLens-1M's on 2026-11-11 (D054). Choices that fill what METHODS 7 and 8 leave open change no registered rule: Holm keeps the registered family sizes, power uses the σ re-estimated from the first five final seeds, times to target come from each run's record of new best epochs, and Welch intervals are descriptive (D051, before any M3 run); the bootstrap draws the test users once for all arms and each arm's runs with replacement (D056, after MovieLens-1M's test reads, before any Video_Games run).

- **METHODS 7.3 to 7.5, MovieLens-20M: not run.** It was dropped for cost before any tuning trial or final run on it, so RQ1 and RQ2 rest on three datasets and H1a on MovieLens-1M alone. Its tests count as not rejected, with p = 1, in families that keep their registered sizes. D070, 2026-11-29, after the test reads and analyses of the three other datasets; at the registered sizes this treatment cannot add a rejection.
- **METHODS 7.6, timing repeat without flagged runs: not run on Steam.** All five SASRec-BCE runs of Steam's time-to-target group are flagged for a low SM clock, which would leave that arm no time; the repeat's comparisons there count as not rejected, as MovieLens-20M's do. D068, 2026-11-21, after Steam's test reads and after an analysis outside the repository had shown its primary results, before the tables were committed; no conclusion reads the repeat.
- **METHODS 8, plain against chunked cross-entropy: not measured.** Their peak memory and step time per dataset are not reported (D054, D063, D069). METHODS 9.4 times this comparison with the protocol of RQ3, whose timing sessions were not run. D094, 2026-12-18, after every result of RQ1 and RQ2.
- **METHODS 9 and family F3, RQ3: not run.** No timing session, clock-lock attempt or strict-fp32 quality run was made, so H3a, H3b and H3c are untested. The harness and the choices that fill METHODS 9 are committed (D071 to D079), with two deviations from 9.2 decided before any measurement: the rented machine in place of the laptop's conditions (D045) and descriptive cells measured in the steady state only (D079). D094, 2026-12-18, after every result of RQ1 and RQ2 and before any RQ3 measurement.
- **METHODS 10, runs.** RQ4 reads the 84 leave-one-out final runs of A1 to A4; the temporal-split runs and the shuffled-order controls are left out. D084, 2026-12-05, before any RQ4 code or result.
- **METHODS 10, larger catalogue: not answered.** The part was registered on Toys_and_Games with ten tuning trials per arm and five fixed seeds in place of METHODS 5.4 and 7.5 (D083, D085), and ended after its timing pilot, before any tuning trial, when the projected cost exceeded its cap, so RQ4 has no answer above 100k items. D085, amendment of 2026-12-18.
- **Added to METHODS 7.5: supplementary power.** Each directional and equivalence comparison also reports power at the σ of its own two arms; it enters no status, label or seed count. D055, 2026-11-11, after MovieLens-1M's analysis and before any result on another dataset.
- **Added to METHODS 10: a post hoc check of gSASRec's recall,** made after RQ4's results were seen; it decides nothing (section 8, D090).
- **METHODS 5.4, pruning from the start epoch.** A trial reports to the pruner only once it has passed the start threshold of D035, so it cannot be pruned before it starts. D044, 2026-11-10, before any tuning run.
- **Other sections of METHODS.** Their deviations are marked in their decision entries: 4.1 and 4.3 (D025), 5.2 (D026, D035), 11.2 (D027), 11.7 (D092) and 12 (D045).

## 4. RQ1: differences between arms

Test NDCG@10 per arm on leave-one-out, mean over seeds (standard deviation):

<!-- BEGIN generated:arms -->
| Arm | MovieLens-1M | Video_Games | Steam |
|---|---|---|---|
| SASRec-BCE | 0.1425 (0.0025) | 0.0440 (0.0005) | 0.0585 (0.0003) |
| SASRec-CE | 0.1913 (0.0024) | 0.0615 (0.0002) | 0.0739 (0.0004) |
| SASRec-SS | 0.1834 (0.0020) | 0.0585 (0.0005) | 0.0726 (0.0002) |
| gSASRec | 0.1836 (0.0016) | 0.0566 (0.0002) | 0.0730 (0.0003) |
| BERT4Rec | 0.1611 (0.0167) | 0.0501 (0.0006) | 0.0718 (0.0004) |
| MostPop | 0.0180 | 0.0126 | 0.0265 |
| Transition | 0.1259 | 0.0405 | 0.0422 |
<!-- END generated:arms -->

![Relative differences of the F1 and F2 comparisons with their 95% Welch intervals; the grey band is the SESOI](../results/report/differences.svg)

![Test NDCG@10 of each final run on leave-one-out](../results/report/ndcg_per_seed.svg)

Every registered hypothesis and published gap, per dataset:

<!-- BEGIN generated:conclusions -->
| | MovieLens-1M | Video_Games | Steam |
|---|---|---|---|
| H1a | supported | not registered | not registered |
| H1b | not supported | supported | supported |
| H2a | supported | not supported | supported |
| H2b BCE | supported | supported | supported |
| H2b gBCE | not supported | not supported | not supported |
| H2b sampled softmax | not supported | not supported | not supported |
| shuffle control bert4rec | supported | not registered | not registered |
| shuffle control sasrec-ce | supported | supported | supported |
| G1 | inconclusive | not registered | confirmed |
| G2 | confirmed | not registered | reversed |
| G3 | confirmed | not registered | reversed |
<!-- END generated:conclusions -->

"Not registered": METHODS 7.4 registers H1a and the BERT4Rec shuffle control on the two MovieLens datasets only, and METHODS 7.3 gives a published sign for a gap only where its sources report one. H1b holds on Video_Games and Steam. On MovieLens-1M its minimum-effect test of BERT4Rec against SASRec-BCE is not rejected (p = 0.0158 against a Holm threshold of 0.0125). METHODS 7.5 gives no power function for that test; the directional test of the same pair has a power of 0.005 at the SESOI, so the non-rejection does not show the absence of a difference.

The tests of each dataset follow (families: F1 directional, F1-NI non-inferiority, F1-ME minimum effect, F5 equivalence of published gaps, F2 equivalence of objectives, F4 shuffled order; C1 marks an arm trained and evaluated on shuffled order).

### MovieLens-1M

<!-- BEGIN generated:tests-ml-1m -->
| Family | Test | A | B | n | A − B, relative (95% interval) | p | Status |
|---|---|---|---|---|---|---|---|
| F1 | directional | SASRec-CE | SASRec-BCE | 10, 10 | +34.3% (+32.4% to +36.2%) | 2.7e-18 | rejected |
| F1 | directional | gSASRec | SASRec-BCE | 10, 10 | +28.8% (+27.1% to +30.5%) | 2.9e-15 | rejected |
| F1 | directional | BERT4Rec | SASRec-BCE | 10, 10 | +12.4% (+3.1% to +22.6%) | 0.0134 | not rejected |
| F1 | directional | gSASRec | SASRec-CE | 10, 10 | -4.1% (-5.0% to -3.1%) | 1.7e-07 | rejected |
| F1 | directional | SASRec-CE | BERT4Rec | 10, 10 | +19.5% (+9.6% to +30.3%) | 0.00114 | rejected |
| F1 | directional | gSASRec | BERT4Rec | 10, 10 | +14.6% (+5.1% to +24.9%) | 0.0059 | rejected |
| F1-NI | non-inferiority | SASRec-CE | BERT4Rec | 10, 10 | +19.5% (+9.6% to +30.3%) | 2.8e-04 | rejected |
| F1-ME | minimum effect | SASRec-CE | SASRec-BCE | 10, 10 | +34.3% (+32.4% to +36.2%) | 4.2e-18 | rejected |
| F1-ME | minimum effect | gSASRec | SASRec-BCE | 10, 10 | +28.8% (+27.1% to +30.5%) | 4.1e-15 | rejected |
| F1-ME | minimum effect | BERT4Rec | SASRec-BCE | 10, 10 | +12.4% (+3.1% to +22.6%) | 0.0158 | not rejected |
| F5 | equivalence | BERT4Rec | SASRec-BCE | 10, 10 | +12.4% (+3.1% to +22.6%) | 0.984 | not rejected |
| F5 | equivalence | gSASRec | BERT4Rec | 10, 10 | +14.6% (+5.1% to +24.9%) | 0.993 | not rejected |
| F5 | equivalence | SASRec-CE | BERT4Rec | 10, 10 | +19.5% (+9.6% to +30.3%) | 0.999 | not rejected |
| F2 | equivalence | SASRec-SS | SASRec-CE | 10, 10 | -4.1% (-5.2% to -3.1%) | 1 | not rejected |
| F2 | equivalence | gSASRec | SASRec-CE | 10, 10 | -4.1% (-5.0% to -3.1%) | 1 | not rejected |
| F4 | minimum effect | SASRec-CE | C1 SASRec-CE | 10, 10 | +428.2% (+415.4% to +441.3%) | 2.1e-20 | rejected |
| F4 | minimum effect | BERT4Rec | C1 BERT4Rec | 10, 10 | +390.4% (+348.7% to +435.9%) | 1.3e-13 | rejected |
<!-- END generated:tests-ml-1m -->

Ten seeds per neural arm. Every directional and equivalence comparison is underpowered: the pooled σ of 0.07703, 98.9% of whose variance comes from BERT4Rec, gives a directional power of 0.005 and an equivalence power of 0.000 at the SESOI. BERT4Rec's seed 2 scores 0.1138 on test data; its other nine runs lie between 0.1632 and 0.1695.

### Video_Games

<!-- BEGIN generated:tests-video-games -->
| Family | Test | A | B | n | A − B, relative (95% interval) | p | Status |
|---|---|---|---|---|---|---|---|
| F1 | directional | SASRec-CE | SASRec-BCE | 6, 6 | +39.7% (+38.2% to +41.3%) | 3.3e-10 | rejected |
| F1 | directional | gSASRec | SASRec-BCE | 6, 6 | +28.6% (+27.1% to +30.0%) | 5.5e-10 | rejected |
| F1 | directional | BERT4Rec | SASRec-BCE | 6, 6 | +13.8% (+12.2% to +15.5%) | 2.4e-09 | rejected |
| F1 | directional | gSASRec | SASRec-CE | 6, 6 | -8.0% (-8.4% to -7.5%) | 1.5e-11 | rejected |
| F1 | directional | SASRec-CE | BERT4Rec | 6, 6 | +22.8% (+21.3% to +24.3%) | 1.6e-08 | rejected |
| F1 | directional | gSASRec | BERT4Rec | 6, 6 | +13.0% (+11.6% to +14.4%) | 1.7e-07 | rejected |
| F1-ME | minimum effect | SASRec-CE | SASRec-BCE | 6, 6 | +39.7% (+38.2% to +41.3%) | 2.4e-10 | rejected |
| F1-ME | minimum effect | gSASRec | SASRec-BCE | 6, 6 | +28.6% (+27.1% to +30.0%) | 4.7e-10 | rejected |
| F1-ME | minimum effect | BERT4Rec | SASRec-BCE | 6, 6 | +13.8% (+12.2% to +15.5%) | 6.1e-09 | rejected |
| F2 | equivalence | SASRec-SS | SASRec-CE | 6, 6 | -4.8% (-5.7% to -4.0%) | 1 | not rejected |
| F2 | equivalence | gSASRec | SASRec-CE | 6, 6 | -8.0% (-8.4% to -7.5%) | 1 | not rejected |
| F4 | minimum effect | SASRec-CE | C1 SASRec-CE | 6, 6 | +67.8% (+66.7% to +68.9%) | 8.1e-16 | rejected |
<!-- END generated:tests-video-games -->

Six seeds per neural arm; no leave-one-out comparison is underpowered. The six directional tests order the arms SASRec-CE, gSASRec, BERT4Rec, SASRec-BCE.

### Steam

<!-- BEGIN generated:tests-steam -->
| Family | Test | A | B | n | A − B, relative (95% interval) | p | Status |
|---|---|---|---|---|---|---|---|
| F1 | directional | SASRec-CE | SASRec-BCE | 5, 5 | +26.5% (+25.5% to +27.4%) | 1.3e-12 | rejected |
| F1 | directional | gSASRec | SASRec-BCE | 5, 5 | +24.8% (+24.0% to +25.6%) | 4.7e-12 | rejected |
| F1 | directional | BERT4Rec | SASRec-BCE | 5, 5 | +22.9% (+21.9% to +23.9%) | 1.4e-11 | rejected |
| F1 | directional | gSASRec | SASRec-CE | 5, 5 | -1.3% (-2.0% to -0.7%) | 0.00195 | rejected |
| F1 | directional | SASRec-CE | BERT4Rec | 5, 5 | +2.9% (+2.1% to +3.7%) | 4.4e-05 | rejected |
| F1 | directional | gSASRec | BERT4Rec | 5, 5 | +1.5% (+0.8% to +2.3%) | 0.00205 | rejected |
| F1-ME | minimum effect | SASRec-CE | SASRec-BCE | 5, 5 | +26.5% (+25.5% to +27.4%) | 1.3e-12 | rejected |
| F1-ME | minimum effect | gSASRec | SASRec-BCE | 5, 5 | +24.8% (+24.0% to +25.6%) | 4.7e-12 | rejected |
| F1-ME | minimum effect | BERT4Rec | SASRec-BCE | 5, 5 | +22.9% (+21.9% to +23.9%) | 1.5e-11 | rejected |
| F5 | equivalence | BERT4Rec | SASRec-BCE | 5, 5 | +22.9% (+21.9% to +23.9%) | 1 | not rejected |
| F5 | equivalence | gSASRec | BERT4Rec | 5, 5 | +1.5% (+0.8% to +2.3%) | 0.1 | not rejected |
| F5 | equivalence | SASRec-CE | BERT4Rec | 5, 5 | +2.9% (+2.1% to +3.7%) | 0.981 | not rejected |
| F2 | equivalence | SASRec-SS | SASRec-CE | 5, 5 | -1.8% (-2.5% to -1.2%) | 0.321 | not rejected |
| F2 | equivalence | gSASRec | SASRec-CE | 5, 5 | -1.3% (-2.0% to -0.7%) | 0.0258 | not rejected |
| F4 | minimum effect | SASRec-CE | C1 SASRec-CE | 5, 5 | +75.4% (+73.7% to +77.2%) | 3.7e-13 | rejected |
<!-- END generated:tests-steam -->

Five seeds per neural arm; no comparison is underpowered. The directional tests give the same order as on Video_Games. G2 and G3 have a published negative sign on Steam, BERT4Rec ahead; both observed differences are positive and both directional tests reject, so both gaps are reversed. Their F5 equivalence tests are not rejected, so neither is classed "reversed below SESOI" (METHODS 7.3).

## 5. RQ2: training objectives

**Quality (H2b).** BCE with one negative is worse than full cross-entropy by more than the SESOI on all three datasets (F1-ME). Sampled softmax and gBCE are not shown equivalent to full cross-entropy on any (F2). Sampled softmax is below SASRec-CE by 4.1% on MovieLens-1M, 4.8% on Video_Games and 1.8% on Steam; gSASRec by 4.1%, 8.0% and 1.3%.

**Time to target (H2a).** The group is seeds 1 to 5 of the four SASRec-backbone arms, trained on one Pod per dataset (METHODS 9.4). The target is 0.95 times the highest mean best validation NDCG@10 among the four arms, SASRec-CE's on every dataset; a run that never reaches it is censored.

<!-- BEGIN generated:times -->
| Dataset (target) | A | B | Runs reaching the target, A and B | Median A (s) | Median B (s) | p | Status |
|---|---|---|---|---|---|---|---|
| MovieLens-1M (0.1960) | SASRec-CE | SASRec-BCE | 5 of 5, 0 of 5 | 34.5 | censored | 0.00397 | rejected |
| MovieLens-1M (0.1960) | SASRec-CE | SASRec-SS | 5 of 5, 0 of 5 | 34.5 | censored | 0.00397 | rejected |
| MovieLens-1M (0.1960) | SASRec-CE | gSASRec | 5 of 5, 1 of 5 | 34.5 | censored | 0.00397 | rejected |
| Video_Games (0.0670) | SASRec-CE | SASRec-BCE | 5 of 5, 0 of 5 | 29.7 | censored | 0.00397 | rejected |
| Video_Games (0.0670) | SASRec-CE | SASRec-SS | 5 of 5, 4 of 5 | 29.7 | 33.9 | 0.21 | not rejected |
| Video_Games (0.0670) | SASRec-CE | gSASRec | 5 of 5, 0 of 5 | 29.7 | censored | 0.00397 | rejected |
| Steam (0.0736) | SASRec-CE | SASRec-BCE | 5 of 5, 0 of 5 | 56.8 | censored | 0.00397 | rejected |
| Steam (0.0736) | SASRec-CE | SASRec-SS | 5 of 5, 5 of 5 | 56.8 | 127.3 | 0.00397 | rejected |
| Steam (0.0736) | SASRec-CE | gSASRec | 5 of 5, 5 of 5 | 56.8 | 168.1 | 0.00397 | rejected |
<!-- END generated:times -->

![Best validation NDCG@10 so far against training time, seeds 1 to 5 of the four SASRec-backbone arms; the dashed line is the target](../results/report/validation_curves.svg)

- With five runs per arm the smallest attainable p is 1/252, about 0.0040, which only complete separation reaches.
- On MovieLens-1M the tests rest on censored runs: 14 of the 15 runs of the other arms never reach the target.
- On Steam the tests against sampled softmax and gSASRec rest on measured times; the medians are 2.24 and 2.96 times SASRec-CE's.
- On Video_Games four of five sampled-softmax runs reach the target, with a median of 33.9 s against 29.7 s, and the test is not rejected (p = 0.21), so H2a is not supported there.
- These are times on one kind of host, a Ryzen 9 7950X with 14 CPUs, and on small configurations they mostly measure kernel-launch overhead (D048).

Peak memory and step time of plain against chunked cross-entropy (METHODS 8) are not reported (D094).

## 6. Published figures

Full-ranking NDCG@10 values from [3], [4], [5] and HSTU, next to our leave-one-out arm means (`results/data/published_quality.csv`, D082). The comparison is descriptive and decides nothing. A row is "comparable" when its source states a leave-one-out split and full ranking and its catalogue is within 1% of ours; every Steam row is context, because [3], [4] and [5] use 13,044 items against our 11,961. eSASRec's only MovieLens-1M value is left out by the rule of D082: the source does not state that it ranks the full catalogue.

<!-- BEGIN generated:published -->
| Dataset | Arm | Model as printed | Published | Ours | Role | Source | Split | History masking | Items | Training negatives | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MovieLens-1M | SASRec-BCE | SASRec | 0.1078 | 0.1425 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| MovieLens-1M | BERT4Rec | Original | 0.0806 | 0.1611 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| MovieLens-1M | BERT4Rec | RecBole | 0.0546 | 0.1611 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| MovieLens-1M | BERT4Rec | BERT4Rec-VAE | 0.1314 | 0.1611 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| MovieLens-1M | BERT4Rec | Ours | 0.1392 | 0.1611 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| MovieLens-1M | BERT4Rec | Ours (longer seq) | 0.1516 | 0.1611 | comparable | [3] arXiv 2207.07483v1, Table 5a | leave-one-out | not stated | 3416 | not stated | not stated |
| Steam | SASRec-BCE | SASRec | 0.0482 | 0.0585 | context | [3] arXiv 2207.07483v1, Table 5b | leave-one-out | not stated | 13044 | not stated | not stated |
| Steam | BERT4Rec | Original | 0.0375 | 0.0718 | context | [3] arXiv 2207.07483v1, Table 5b | leave-one-out | not stated | 13044 | not stated | not stated |
| Steam | BERT4Rec | RecBole | 0.0377 | 0.0718 | context | [3] arXiv 2207.07483v1, Table 5b | leave-one-out | not stated | 13044 | not stated | not stated |
| Steam | BERT4Rec | BERT4Rec-VAE | 0.0526 | 0.0718 | context | [3] arXiv 2207.07483v1, Table 5b | leave-one-out | not stated | 13044 | not stated | not stated |
| Steam | BERT4Rec | Ours | 0.0734 | 0.0718 | context | [3] arXiv 2207.07483v1, Table 5b | leave-one-out | not stated | 13044 | not stated | not stated |
| MovieLens-1M | MostPop | Popularity | 0.017 | 0.0180 | comparable | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 3416 | N/A | not stated |
| MovieLens-1M | BERT4Rec | BERT4Rec | 0.161 | 0.1611 | comparable | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 3416 | none (full softmax) | not stated |
| MovieLens-1M | SASRec-CE | SASRec-Softmax | 0.169 | 0.1913 | comparable | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 3416 | none (full softmax) | not stated |
| MovieLens-1M | SASRec-BCE | SASRec | 0.131 | 0.1425 | comparable | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 3416 | 1 | not stated |
| MovieLens-1M | gSASRec | gSASRec | 0.176 | 0.1836 | comparable | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 3416 | 256 | not stated |
| Steam | MostPop | Popularity | 0.0268 | 0.0265 | context | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 13044 | N/A | not stated |
| Steam | BERT4Rec | BERT4Rec | 0.0746 | 0.0718 | context | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 13044 | none (full softmax) | not stated |
| Steam | SASRec-CE | SASRec-Softmax | 0.0721 | 0.0739 | context | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 13044 | none (full softmax) | not stated |
| Steam | SASRec-BCE | SASRec | 0.0581 | 0.0585 | context | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 13044 | 1 | not stated |
| Steam | gSASRec | gSASRec | 0.0735 | 0.0730 | context | [4] arXiv 2308.07192v1, Table 3 | leave-one-out | not stated | 13044 | 128 | not stated |
| MovieLens-1M | BERT4Rec | BERT4Rec | 0.1537 | 0.1611 | comparable | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 3416 | none (full softmax) | not stated |
| MovieLens-1M | SASRec-BCE | SASRec | 0.1341 | 0.1425 | comparable | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 3416 | 1 | not stated |
| MovieLens-1M | SASRec-CE | SASRec+ (our) | 0.1821 | 0.1913 | comparable | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 3416 | none (full softmax) | not stated |
| MovieLens-1M | SASRec-SS | SASRec+ 3000 (our) | 0.1857 | 0.1834 | comparable | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 3416 | 3000 | not stated |
| Steam | BERT4Rec | BERT4Rec | 0.0662 | 0.0718 | context | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 13044 | none (full softmax) | not stated |
| Steam | SASRec-BCE | SASRec | 0.0506 | 0.0585 | context | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 13044 | 1 | not stated |
| Steam | SASRec-CE | SASRec+ (our) | 0.0641 | 0.0739 | context | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 13044 | none (full softmax) | not stated |
| Steam | SASRec-SS | SASRec+ 3000 (our) | 0.0652 | 0.0726 | context | [5] arXiv 2309.07602v1, Table 2 | leave-one-out | not stated | 13044 | 3000 | not stated |
| MovieLens-1M | SASRec-SS | SASRec (2023) | 0.1603 | 0.1834 | context | HSTU arXiv 2402.17152v3, Table 4 | not stated | not stated | not stated | 128 | not stated |
<!-- END generated:published -->

- On MovieLens-1M our SASRec-CE (0.1913) and gSASRec (0.1836) are above every published value for those arms; so is our SASRec-BCE (0.1425) for its arm. Our BERT4Rec's mean (0.1611) equals [4]'s 0.161, but nine of its ten runs score 0.1632 to 0.1695 and seed 2 scores 0.1138.
- On Steam, against [4], the source of G2, our gSASRec (0.0730) is 0.7% below its 0.0735 and our BERT4Rec (0.0718) 3.7% below its 0.0746, so the G2 reversal comes from the BERT4Rec arm. Against [5], the source of G3, our SASRec-CE (0.0739) is 15.3% above its 0.0641 and our BERT4Rec 8.5% above its 0.0662, so the G3 reversal comes mostly from SASRec-CE. These are context rows: our catalogue is 8% smaller than theirs.

## 7. Robustness

Each F1 and F2 comparison beside its temporal-split and HR@10 repeats and its bootstrap interval. Only the primary column decides anything; each repeat is corrected within its own families (METHODS 7.6, D051).

### MovieLens-1M

<!-- BEGIN generated:robustness-ml-1m -->
| Family | A | B | Primary | Temporal split | HR@10 | Bootstrap, 95% interval |
|---|---|---|---|---|---|---|
| F1 | SASRec-CE | SASRec-BCE | +34.3%, rejected | +15.0%, rejected | +24.9%, rejected | +29.9% to +38.9% |
| F1 | gSASRec | SASRec-BCE | +28.8%, rejected | +12.3%, rejected | +21.4%, rejected | +25.0% to +32.9% |
| F1 | BERT4Rec | SASRec-BCE | +12.4%, not rejected | +4.5%, not rejected | +9.9%, not rejected | +2.8% to +19.9% |
| F1 | gSASRec | SASRec-CE | -4.1%, rejected | -2.3%, not rejected | -2.8%, rejected | -5.8% to -2.3% |
| F1 | SASRec-CE | BERT4Rec | +19.5%, rejected | +10.1%, not rejected | +13.7%, rejected | +12.7% to +30.3% |
| F1 | gSASRec | BERT4Rec | +14.6%, rejected | +7.5%, not rejected | +10.5%, not rejected | +8.2% to +25.0% |
| F2 | SASRec-SS | SASRec-CE | -4.1%, not rejected | +1.9%, not rejected | -3.7%, not rejected | -5.9% to -2.4% |
| F2 | gSASRec | SASRec-CE | -4.1%, not rejected | -2.3%, not rejected | -2.8%, not rejected | -5.8% to -2.3% |
<!-- END generated:robustness-ml-1m -->

### Video_Games

<!-- BEGIN generated:robustness-video-games -->
| Family | A | B | Primary | Temporal split | HR@10 | Bootstrap, 95% interval |
|---|---|---|---|---|---|---|
| F1 | SASRec-CE | SASRec-BCE | +39.7%, rejected | +49.4%, rejected | +35.1%, rejected | +37.5% to +42.0% |
| F1 | gSASRec | SASRec-BCE | +28.6%, rejected | +43.2%, rejected | +26.4%, rejected | +26.5% to +30.6% |
| F1 | BERT4Rec | SASRec-BCE | +13.8%, rejected | +29.9%, rejected | +16.4%, rejected | +11.5% to +16.2% |
| F1 | gSASRec | SASRec-CE | -8.0%, rejected | -4.2%, not rejected | -6.5%, rejected | -8.8% to -7.1% |
| F1 | SASRec-CE | BERT4Rec | +22.8%, rejected | +15.1%, rejected | +16.1%, rejected | +20.7% to +24.9% |
| F1 | gSASRec | BERT4Rec | +13.0%, rejected | +10.3%, rejected | +8.6%, rejected | +11.2% to +14.8% |
| F2 | SASRec-SS | SASRec-CE | -4.8%, not rejected | -4.5%, not rejected | -3.8%, not rejected | -5.7% to -3.9% |
| F2 | gSASRec | SASRec-CE | -8.0%, not rejected | -4.2%, not rejected | -6.5%, not rejected | -8.8% to -7.1% |
<!-- END generated:robustness-video-games -->

### Steam

<!-- BEGIN generated:robustness-steam -->
| Family | A | B | Primary | Temporal split | HR@10 | Bootstrap, 95% interval |
|---|---|---|---|---|---|---|
| F1 | SASRec-CE | SASRec-BCE | +26.5%, rejected | +15.0%, rejected | +19.9%, rejected | +25.3% to +27.6% |
| F1 | gSASRec | SASRec-BCE | +24.8%, rejected | +14.9%, rejected | +18.7%, rejected | +23.7% to +25.8% |
| F1 | BERT4Rec | SASRec-BCE | +22.9%, rejected | +17.1%, rejected | +17.8%, rejected | +21.7% to +24.0% |
| F1 | gSASRec | SASRec-CE | -1.3%, rejected | -0.2%, not rejected | -1.0%, not rejected | -1.9% to -0.7% |
| F1 | SASRec-CE | BERT4Rec | +2.9%, rejected | -1.7%, not rejected | +1.8%, rejected | +2.1% to +3.7% |
| F1 | gSASRec | BERT4Rec | +1.5%, rejected | -1.9%, not rejected | +0.8%, not rejected | +0.8% to +2.3% |
| F2 | SASRec-SS | SASRec-CE | -1.8%, not rejected | -1.4%, not rejected | -1.6%, not rejected | -2.4% to -1.3% |
| F2 | gSASRec | SASRec-CE | -1.3%, not rejected | -0.2%, not rejected | -1.0%, not rejected | -1.9% to -0.7% |
<!-- END generated:robustness-steam -->

- **Temporal split.** Kendall's τ between the leave-one-out and temporal rankings of the five neural arms is 0.60 on MovieLens-1M, 0.80 on Video_Games and 0.40 on Steam. On Steam BERT4Rec is first on the temporal split, and SASRec-CE and gSASRec are not separated from it.

<!-- BEGIN generated:temporal-targets -->
Of the temporal split's test targets, 1.2% on MovieLens-1M, 48.2% on Video_Games and 13.3% on Steam are outside the vocabulary of the training period and count as misses.
<!-- END generated:temporal-targets -->

- **HR@10.** Seven of eight statuses match the primary analysis on MovieLens-1M, all eight on Video_Games and six of eight on Steam.
- **Bootstrap.** Every interval excludes zero and has the sign of its primary estimate. Resampling five to ten seeds with replacement understates the variation between runs (D056).
- **Shuffled order (F4).** Shuffling the item order within each sequence, in training and evaluation, lowers SASRec-CE by more than the SESOI on every dataset and BERT4Rec on MovieLens-1M (tests above), so both models use the order.

## 8. RQ4: approximate search on the item vectors

RQ4 asks whether approximate nearest-neighbour search finds the exact top 10 equally well on the item vectors that each objective trains (METHODS 10). Its first part (D083) reuses the leave-one-out final runs of SASRec-BCE, SASRec-CE, SASRec-SS and gSASRec on the three studied datasets, without new training and on CPU, under the protocol of D084, committed before any checkpoint was opened. The item vectors are the rows of each run's output table; a user's query is the hidden state at the last position of the validation input, the vector the model scores items with. Each run gets three faiss 1.16.1 indexes with inner product: exact search (IndexFlatIP), HNSW (M 32, efConstruction 40) and IVF-Flat (nlist = round(√N): 58 on MovieLens-1M, 160 on Video_Games, 109 on Steam). recall@10 is the share of an index's top 10 whose exact score reaches the tenth highest exact score, without history masking. ΔNDCG@10 is the index's validation NDCG@10, history masked as in METHODS 6, minus the exact value. The primary points are efSearch 16 and nprobe = round(nlist / 10): 6, 16 and 11. Only validation queries and targets are used; the test split is not opened. All of RQ4 is exploratory and enters no family or conclusion of RQ1 or RQ2.

<!-- BEGIN generated:rq4-summary -->
On the item vectors of the 84 leave-one-out final runs of the four SASRec-backbone arms, HNSW at efSearch 16 finds 0.039 (gSASRec on Steam) to 0.980 (SASRec-CE on MovieLens-1M) of the exact top 10 (recall@10, arm means), and IVF-Flat at its primary nprobe 0.731 (gSASRec on Steam) to 0.979 (SASRec-SS on Video_Games). Validation NDCG@10 changes by -0.0650 to -0.0001 with HNSW and -0.0330 to +0.0001 with IVF-Flat. The exploratory hypothesis that recall@10 differs across objectives by more than 0.02 holds for HNSW and IVF-Flat on all three datasets, each reading on its own.
<!-- END generated:rq4-summary -->

<!-- BEGIN generated:rq4-checks -->
84 runs count. Each checkpoint hashes to its training record, the data and split fingerprints match, and validation NDCG@10 recomputed on CPU differs from the record by 0 on MovieLens-1M, at most 3.1e-06 on Video_Games and at most 2.5e-07 on Steam (`results/rq4/reproduction.csv`). On every run IndexFlatIP's NDCG@10 lies within 3.1e-06 of the exact value and its recall@10 is at least 0.999983. On the first 1,024 validation users of every run (D084), the query vectors give the model's own scores within 7.0e-07 of the largest absolute score, as a share of it. No run is left out.
<!-- END generated:rq4-checks -->

### Recall@10 and ΔNDCG@10 at the primary points

Mean over runs, standard deviation in brackets; d is the arm's tuned embedding size.

<!-- BEGIN generated:rq4-primary -->
| Dataset | Arm | d | Runs | Recall@10, HNSW | Recall@10, IVF-Flat | ΔNDCG@10, HNSW | ΔNDCG@10, IVF-Flat | Exact validation NDCG@10 |
|---|---|---|---|---|---|---|---|---|
| MovieLens-1M | SASRec-BCE | 128 | 10 | 0.9402 (0.0109) | 0.8118 (0.0059) | -0.0009 (0.0011) | -0.0198 (0.0023) | 0.1517 |
| MovieLens-1M | SASRec-CE | 256 | 10 | 0.9798 (0.0016) | 0.8031 (0.0074) | -0.0006 (0.0005) | -0.0290 (0.0018) | 0.2062 |
| MovieLens-1M | SASRec-SS | 256 | 10 | 0.9790 (0.0022) | 0.8252 (0.0119) | -0.0001 (0.0003) | -0.0235 (0.0023) | 0.1937 |
| MovieLens-1M | gSASRec | 128 | 10 | 0.9016 (0.0190) | 0.7731 (0.0090) | -0.0041 (0.0018) | -0.0330 (0.0029) | 0.1950 |
| Video_Games | SASRec-BCE | 256 | 6 | 0.8180 (0.0244) | 0.9517 (0.0124) | -0.0010 (0.0002) | -0.0006 (0.0005) | 0.0494 |
| Video_Games | SASRec-CE | 256 | 6 | 0.8326 (0.0099) | 0.9769 (0.0023) | -0.0028 (0.0003) | -0.0001 (0.0001) | 0.0705 |
| Video_Games | SASRec-SS | 256 | 6 | 0.9344 (0.0072) | 0.9791 (0.0017) | -0.0007 (0.0001) | -0.0003 (0.0001) | 0.0673 |
| Video_Games | gSASRec | 64 | 6 | 0.2718 (0.0113) | 0.9544 (0.0041) | -0.0323 (0.0013) | -0.0007 (0.0002) | 0.0651 |
| Steam | SASRec-BCE | 64 | 5 | 0.8321 (0.0103) | 0.9588 (0.0034) | -0.0018 (0.0003) | +0.0001 (0.0002) | 0.0597 |
| Steam | SASRec-CE | 256 | 5 | 0.9064 (0.0086) | 0.9266 (0.0109) | -0.0022 (0.0002) | -0.0022 (0.0003) | 0.0775 |
| Steam | SASRec-SS | 256 | 5 | 0.9146 (0.0038) | 0.9400 (0.0029) | -0.0017 (0.0001) | -0.0017 (0.0002) | 0.0760 |
| Steam | gSASRec | 128 | 5 | 0.0389 (0.0064) | 0.7306 (0.0136) | -0.0650 (0.0012) | -0.0088 (0.0003) | 0.0766 |
<!-- END generated:rq4-primary -->

### The hypothesis

At fixed index parameters, recall@10 differs across training objectives by more than 0.02 (METHODS 10). For each dataset and index at its primary point, runs are the unit, and each of the six pairs of arms gets the Welch 95% interval of the difference in mean recall@10. The hypothesis holds there when an interval lies wholly beyond ±0.02, does not hold when all six lie within ±0.02, and is not decided otherwise (D084). The 36 intervals have no multiplicity correction.

<!-- BEGIN generated:rq4-readings -->
| Dataset | Index | Point | Runs per arm | Beyond ±0.02 | Within ±0.02 | Crossing ±0.02 | No interval | Reading | Runs left out |
|---|---|---|---|---|---|---|---|---|---|
| MovieLens-1M | HNSW | efSearch 16 | 10, 10, 10, 10 | 5 | 1 | 0 | 0 | holds | none |
| MovieLens-1M | IVF-Flat | nprobe 6 | 10, 10, 10, 10 | 3 | 1 | 2 | 0 | holds | none |
| Video_Games | HNSW | efSearch 16 | 6, 6, 6, 6 | 5 | 0 | 1 | 0 | holds | none |
| Video_Games | IVF-Flat | nprobe 16 | 6, 6, 6, 6 | 1 | 2 | 3 | 0 | holds | none |
| Steam | HNSW | efSearch 16 | 5, 5, 5, 5 | 5 | 1 | 0 | 0 | holds | none |
| Steam | IVF-Flat | nprobe 11 | 5, 5, 5, 5 | 3 | 0 | 3 | 0 | holds | none |
<!-- END generated:rq4-readings -->

<!-- BEGIN generated:rq4-intervals -->
| Dataset | Index | A | B | n | A − B, recall@10 (95% interval) | Against ±0.02 |
|---|---|---|---|---|---|---|
| MovieLens-1M | HNSW | SASRec-BCE | SASRec-CE | 10, 10 | -0.0396 (-0.0474 to -0.0318) | below |
| MovieLens-1M | HNSW | SASRec-BCE | SASRec-SS | 10, 10 | -0.0388 (-0.0467 to -0.0309) | below |
| MovieLens-1M | HNSW | SASRec-BCE | gSASRec | 10, 10 | +0.0386 (+0.0238 to +0.0534) | above |
| MovieLens-1M | HNSW | SASRec-CE | SASRec-SS | 10, 10 | +0.0008 (-0.0010 to +0.0026) | within |
| MovieLens-1M | HNSW | SASRec-CE | gSASRec | 10, 10 | +0.0782 (+0.0646 to +0.0918) | above |
| MovieLens-1M | HNSW | SASRec-SS | gSASRec | 10, 10 | +0.0774 (+0.0638 to +0.0910) | above |
| MovieLens-1M | IVF-Flat | SASRec-BCE | SASRec-CE | 10, 10 | +0.0087 (+0.0024 to +0.0151) | within |
| MovieLens-1M | IVF-Flat | SASRec-BCE | SASRec-SS | 10, 10 | -0.0134 (-0.0225 to -0.0043) | crosses |
| MovieLens-1M | IVF-Flat | SASRec-BCE | gSASRec | 10, 10 | +0.0387 (+0.0315 to +0.0459) | above |
| MovieLens-1M | IVF-Flat | SASRec-CE | SASRec-SS | 10, 10 | -0.0221 (-0.0316 to -0.0127) | crosses |
| MovieLens-1M | IVF-Flat | SASRec-CE | gSASRec | 10, 10 | +0.0300 (+0.0222 to +0.0377) | above |
| MovieLens-1M | IVF-Flat | SASRec-SS | gSASRec | 10, 10 | +0.0521 (+0.0421 to +0.0621) | above |
| Video_Games | HNSW | SASRec-BCE | SASRec-CE | 6, 6 | -0.0146 (-0.0403 to +0.0111) | crosses |
| Video_Games | HNSW | SASRec-BCE | SASRec-SS | 6, 6 | -0.1164 (-0.1419 to -0.0909) | below |
| Video_Games | HNSW | SASRec-BCE | gSASRec | 6, 6 | +0.5463 (+0.5204 to +0.5722) | above |
| Video_Games | HNSW | SASRec-CE | SASRec-SS | 6, 6 | -0.1018 (-0.1131 to -0.0906) | below |
| Video_Games | HNSW | SASRec-CE | gSASRec | 6, 6 | +0.5608 (+0.5471 to +0.5745) | above |
| Video_Games | HNSW | SASRec-SS | gSASRec | 6, 6 | +0.6627 (+0.6501 to +0.6752) | above |
| Video_Games | IVF-Flat | SASRec-BCE | SASRec-CE | 6, 6 | -0.0252 (-0.0381 to -0.0122) | crosses |
| Video_Games | IVF-Flat | SASRec-BCE | SASRec-SS | 6, 6 | -0.0274 (-0.0403 to -0.0144) | crosses |
| Video_Games | IVF-Flat | SASRec-BCE | gSASRec | 6, 6 | -0.0027 (-0.0157 to +0.0103) | within |
| Video_Games | IVF-Flat | SASRec-CE | SASRec-SS | 6, 6 | -0.0022 (-0.0048 to +0.0004) | within |
| Video_Games | IVF-Flat | SASRec-CE | gSASRec | 6, 6 | +0.0225 (+0.0181 to +0.0269) | crosses |
| Video_Games | IVF-Flat | SASRec-SS | gSASRec | 6, 6 | +0.0247 (+0.0204 to +0.0289) | above |
| Steam | HNSW | SASRec-BCE | SASRec-CE | 5, 5 | -0.0742 (-0.0881 to -0.0604) | below |
| Steam | HNSW | SASRec-BCE | SASRec-SS | 5, 5 | -0.0825 (-0.0950 to -0.0699) | below |
| Steam | HNSW | SASRec-BCE | gSASRec | 5, 5 | +0.7932 (+0.7803 to +0.8061) | above |
| Steam | HNSW | SASRec-CE | SASRec-SS | 5, 5 | -0.0082 (-0.0187 to +0.0023) | within |
| Steam | HNSW | SASRec-CE | gSASRec | 5, 5 | +0.8674 (+0.8563 to +0.8786) | above |
| Steam | HNSW | SASRec-SS | gSASRec | 5, 5 | +0.8756 (+0.8677 to +0.8836) | above |
| Steam | IVF-Flat | SASRec-BCE | SASRec-CE | 5, 5 | +0.0323 (+0.0189 to +0.0456) | crosses |
| Steam | IVF-Flat | SASRec-BCE | SASRec-SS | 5, 5 | +0.0188 (+0.0142 to +0.0235) | crosses |
| Steam | IVF-Flat | SASRec-BCE | gSASRec | 5, 5 | +0.2282 (+0.2115 to +0.2449) | above |
| Steam | IVF-Flat | SASRec-CE | SASRec-SS | 5, 5 | -0.0134 (-0.0268 to -0.0000) | crosses |
| Steam | IVF-Flat | SASRec-CE | gSASRec | 5, 5 | +0.1960 (+0.1778 to +0.2141) | above |
| Steam | IVF-Flat | SASRec-SS | gSASRec | 5, 5 | +0.2094 (+0.1926 to +0.2261) | above |
<!-- END generated:rq4-intervals -->

### Every search point

Recall@10 and ΔNDCG@10 at each point of the grid of D084, as the lowest and highest of the four arm means. A short list holds fewer than 10 items once the history is dropped.

<!-- BEGIN generated:rq4-grid -->
| Dataset | Index | Point | Recall@10, arm means | ΔNDCG@10, arm means | Short lists, largest share |
|---|---|---|---|---|---|
| MovieLens-1M | HNSW | efSearch 16 (primary) | 0.9016 to 0.9798 | -0.0041 to -0.0001 | 0.0000 |
| MovieLens-1M | HNSW | efSearch 32 | 0.9564 to 0.9947 | -0.0011 to +0.0000 | 0.0000 |
| MovieLens-1M | HNSW | efSearch 64 | 0.9839 to 0.9989 | -0.0005 to +0.0000 | 0.0000 |
| MovieLens-1M | HNSW | efSearch 128 | 0.9957 to 0.9998 | -0.0002 to +0.0000 | 0.0000 |
| MovieLens-1M | HNSW | efSearch 256 | 0.9993 to 1.0000 | -0.0000 to +0.0000 | 0.0000 |
| MovieLens-1M | IVF-Flat | nprobe 1 | 0.4006 to 0.4388 | -0.0894 to -0.0574 | 0.0475 |
| MovieLens-1M | IVF-Flat | nprobe 2 | 0.5538 to 0.6113 | -0.0662 to -0.0385 | 0.0003 |
| MovieLens-1M | IVF-Flat | nprobe 4 | 0.6975 to 0.7542 | -0.0444 to -0.0260 | 0.0000 |
| MovieLens-1M | IVF-Flat | nprobe 6 (primary) | 0.7731 to 0.8252 | -0.0330 to -0.0198 | 0.0000 |
| MovieLens-1M | IVF-Flat | nprobe 8 | 0.8212 to 0.8698 | -0.0267 to -0.0153 | 0.0000 |
| MovieLens-1M | IVF-Flat | nprobe 16 | 0.9166 to 0.9525 | -0.0123 to -0.0050 | 0.0000 |
| MovieLens-1M | IVF-Flat | nprobe 32 | 0.9792 to 0.9929 | -0.0029 to -0.0005 | 0.0000 |
| Video_Games | HNSW | efSearch 16 (primary) | 0.2718 to 0.9344 | -0.0323 to -0.0007 | 0.0000 |
| Video_Games | HNSW | efSearch 32 | 0.3664 to 0.9542 | -0.0244 to -0.0003 | 0.0000 |
| Video_Games | HNSW | efSearch 64 | 0.4692 to 0.9634 | -0.0175 to -0.0001 | 0.0000 |
| Video_Games | HNSW | efSearch 128 | 0.5795 to 0.9684 | -0.0120 to -0.0001 | 0.0000 |
| Video_Games | HNSW | efSearch 256 | 0.6948 to 0.9795 | -0.0076 to -0.0001 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 1 | 0.4352 to 0.4871 | -0.0196 to -0.0138 | 0.0002 |
| Video_Games | IVF-Flat | nprobe 2 | 0.6087 to 0.6816 | -0.0101 to -0.0074 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 4 | 0.7658 to 0.8402 | -0.0050 to -0.0031 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 8 | 0.8833 to 0.9347 | -0.0021 to -0.0007 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 16 (primary) | 0.9517 to 0.9791 | -0.0007 to -0.0001 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 32 | 0.9812 to 0.9952 | -0.0002 to +0.0000 | 0.0000 |
| Video_Games | IVF-Flat | nprobe 64 | 0.9959 to 0.9995 | -0.0000 to +0.0000 | 0.0000 |
| Steam | HNSW | efSearch 16 (primary) | 0.0389 to 0.9146 | -0.0650 to -0.0017 | 0.0000 |
| Steam | HNSW | efSearch 32 | 0.0727 to 0.9409 | -0.0585 to -0.0011 | 0.0000 |
| Steam | HNSW | efSearch 64 | 0.1410 to 0.9564 | -0.0479 to -0.0008 | 0.0000 |
| Steam | HNSW | efSearch 128 | 0.2507 to 0.9669 | -0.0352 to -0.0006 | 0.0000 |
| Steam | HNSW | efSearch 256 | 0.3859 to 0.9748 | -0.0243 to -0.0004 | 0.0000 |
| Steam | IVF-Flat | nprobe 1 | 0.2368 to 0.3833 | -0.0389 to -0.0168 | 0.0250 |
| Steam | IVF-Flat | nprobe 2 | 0.3600 to 0.5992 | -0.0283 to -0.0078 | 0.0000 |
| Steam | IVF-Flat | nprobe 4 | 0.5037 to 0.8132 | -0.0192 to -0.0022 | 0.0000 |
| Steam | IVF-Flat | nprobe 8 | 0.6608 to 0.9362 | -0.0116 to -0.0001 | 0.0000 |
| Steam | IVF-Flat | nprobe 11 (primary) | 0.7306 to 0.9588 | -0.0088 to +0.0001 | 0.0000 |
| Steam | IVF-Flat | nprobe 16 | 0.8055 to 0.9759 | -0.0061 to +0.0001 | 0.0000 |
| Steam | IVF-Flat | nprobe 32 | 0.9101 to 0.9937 | -0.0026 to +0.0000 | 0.0000 |
| Steam | IVF-Flat | nprobe 64 | 0.9771 to 0.9995 | -0.0005 to +0.0000 | 0.0000 |
<!-- END generated:rq4-grid -->

### Latency

Descriptive (D084), measured in one exclusive slot on the laptop. Only faiss's search call is timed, on query vectors computed beforehand, for the unmasked top 10 at the primary points. Single queries: 2,000 fixed users per dataset, the first 200 untimed, then each of the 2,000 timed alone. Batches: one untimed batch, then 100 timed batches of 256 users. Each run's value is the median over three rounds. The table gives the median over the dataset's runs, the lowest and highest run in brackets, and the largest spread, (max − min) / median over rounds, of any run and measure.

<!-- BEGIN generated:rq4-machine -->
Machine: Intel(R) Core(TM) Ultra 7 256V, 8 CPUs, under WSL2; faiss 1.16.1 (OPTIMIZE DD AVX2), numpy 2.5.4; single queries on 1 thread, batches on 4 threads; measured from 2026-12-06T12:50:02Z to 2026-12-06T12:59:51Z.
<!-- END generated:rq4-machine -->

<!-- BEGIN generated:rq4-latency -->
| Dataset | Index | Point | d | Runs | Single query, median (µs) | Single query, 95th percentile (µs) | Batch of 256, median (ms) | Largest spread |
|---|---|---|---|---|---|---|---|---|
| MovieLens-1M | IndexFlatIP | exact | 128 to 256 | 40 | 54.6 (31.0 to 80.0) | 77.4 (37.6 to 122.8) | 3.58 (2.01 to 5.61) | 102% |
| MovieLens-1M | HNSW | efSearch 16 | 128 to 256 | 40 | 21.4 (18.2 to 24.6) | 29.7 (23.6 to 41.3) | 1.21 (0.98 to 1.40) | 102% |
| MovieLens-1M | IVF-Flat | nprobe 6 | 128 to 256 | 40 | 13.4 (10.6 to 16.2) | 17.0 (12.8 to 23.3) | 1.13 (0.97 to 1.62) | 207% |
| Video_Games | IndexFlatIP | exact | 64 to 256 | 24 | 937.5 (143.1 to 996.0) | 1129.9 (211.4 to 1267.9) | 26.42 (7.85 to 28.71) | 57% |
| Video_Games | HNSW | efSearch 16 | 64 to 256 | 24 | 31.0 (19.2 to 41.2) | 53.4 (28.0 to 71.9) | 2.11 (1.07 to 2.87) | 64% |
| Video_Games | IVF-Flat | nprobe 16 | 64 to 256 | 24 | 79.1 (27.8 to 90.4) | 127.4 (39.1 to 155.1) | 5.53 (1.58 to 6.12) | 70% |
| Steam | IndexFlatIP | exact | 64 to 256 | 20 | 240.5 (69.7 to 391.2) | 345.7 (96.1 to 610.6) | 9.00 (3.83 to 12.62) | 55% |
| Steam | HNSW | efSearch 16 | 64 to 256 | 20 | 20.5 (11.0 to 27.3) | 33.0 (22.7 to 47.3) | 1.18 (0.70 to 1.73) | 73% |
| Steam | IVF-Flat | nprobe 11 | 64 to 256 | 20 | 24.5 (14.4 to 28.9) | 35.1 (18.3 to 45.1) | 1.57 (0.91 to 2.06) | 94% |
<!-- END generated:rq4-latency -->

### Post hoc check of gSASRec's recall

<!-- BEGIN generated:rq4-post-hoc -->
Made after the results above were seen, this check decides nothing. It covers seed 1 of each arm on each dataset and seeds 1 to 5 of gSASRec on Steam, with the 27,856 validation query vectors of the latency measure per run (`results/rq4/post-hoc/`). On all 16 checkpoints, rows 1 to N of the output table equal the vectors of the saved IndexFlatIP bit for bit, and HNSW and IVF-Flat indexes rebuilt from them as D084 builds them return the saved indexes' 10 items for every query at efSearch 16, 64 and 256 and at the primary nprobe. With the items added in shuffled order, HNSW at efSearch 16 still finds 0.295 on Video_Games and 0.055 to 0.097 on Steam of gSASRec's exact top 10. On Video_Games and Steam, gSASRec's item vectors share a large common component: the norm of their mean is 0.82 on Video_Games and 0.72 to 0.75 on Steam of the mean item norm, against 0.33 to 0.51 for the other arms, and the queries point away from it (mean cosine -0.51 on Video_Games and -0.51 to -0.46 on Steam, against -0.48 to -0.28 for the other arms). For seed 1, an item of gSASRec's exact top 10 has on average 10.8 in-links in the HNSW graph on Video_Games and 7.3 on Steam, against 40.5 and 40.7 for all items. After the standard reduction of inner-product search to nearest-neighbour search, which adds one coordinate so that every item has the same norm, HNSW at efSearch 16 finds 0.937 on Video_Games and 0.906 to 0.934 on Steam of gSASRec's exact top 10, against 0.862 to 0.961 for the other arms, and IVF-Flat at nprobe 11 on Steam finds 0.981 to 0.985, against 0.982 to 0.985.
<!-- END generated:rq4-post-hoc -->

## 9. Limits

- **Steam BERT4Rec.** Its test NDCG@10 of 0.0718 lies between the values of [5] (0.0662) and [4] (0.0746). A BERT4Rec at [4]'s value would be above our SASRec-CE (0.0739) and gSASRec (0.0730), so both Steam reversals would change sign. In its tuning study 5 of the 15 trials that stopped were truncated, 5 of 20 trials in all (`results/volume-g2f1edjgjj/tuning_best.csv`): each ran 300 epochs without passing the start threshold (D066). The other Steam studies had 4 or 5 such trials each, and every Steam arm doubled the limits of its final runs, so truncation does not single out this arm; its position between the two published values does.
- **Steam catalogue.** Our Steam has 11,961 items against 13,044 in [3], [4] and [5] (D022), so the Steam published gaps compare signs across differently filtered data.
- **MovieLens-1M** has every directional and equivalence comparison underpowered, and its test targets were read for anchor checks (D032). A non-rejection there does not show the absence of an effect.
- **MovieLens-1M gSASRec tuning.** 11 of its 13 stopped trials were truncated: 8 never passed the start threshold and 3 stopped at the epoch cap (D052), so its tuning explored fewer working configurations than the other arms'.
- **One BERT4Rec run on MovieLens-1M.** Seed 2 set its best validation value at epoch 22 and scores 0.1138 on test data, against 0.1632 to 0.1695 for the other nine. It stays in by the registered rule (D053); without it H1b on MovieLens-1M would be supported and G1 confirmed.
- **Three datasets.** MovieLens-20M was dropped (D070); H1a rests on MovieLens-1M alone.
- **Seeds.** Five to ten seeds per arm; the bootstrap's seed resampling understates the variation between runs (D056).
- **Time to target** is measured on one host type and mostly measures launch overhead on small configurations (D048). On Steam the repeat without flagged runs is not run (D068).
- **Secondary analyses** disagree with the primary one in places (Robustness); they support no confirmatory claim.
- **Memory.** Peak memory and step time of plain against chunked cross-entropy are not reported (D094).
- **RQ4, tuned configurations.** The arms keep their tuned embedding sizes, so a difference in recall@10 is one between tuned configurations; latency depends on d and is not attributed to the objective (D084).
- **RQ4, NDCG levels.** The validation targets chose each run's checkpoint, so validation NDCG@10 runs high; ΔNDCG@10 measures the change an index makes (D084).
- **RQ4, catalogue size.** The three studied catalogues are below 100k items, where an exact top 10 over every item is the practical choice (D015, D083).
- **RQ4, latency** comes from one laptop, one faiss build and one exclusive slot.

## 10. All runs

Every M3 run, tuning and final, as `results/volume-g2f1edjgjj/overview.csv` groups them (METHODS 7.7). No run failed or was left unfinished; ten tuning trials diverged, and no final run diverged or was truncated.

<!-- BEGIN generated:runs -->
| Batch | Split | Order | Arm | Runs | Unfinished or failed | Pruned | Truncated | GPU hours |
|---|---|---|---|---|---|---|---|---|
| m3-final-ml-1m | gts | none | BERT4Rec | 5 | 0 | 0 | 0 | 0.16 |
| m3-final-ml-1m | gts | none | gSASRec | 5 | 0 | 0 | 0 | 0.081 |
| m3-final-ml-1m | gts | none | MostPop | 1 | 0 | 0 | 0 | 0 |
| m3-final-ml-1m | gts | none | SASRec-BCE | 5 | 0 | 0 | 0 | 0.031 |
| m3-final-ml-1m | gts | none | SASRec-CE | 5 | 0 | 0 | 0 | 0.116 |
| m3-final-ml-1m | gts | none | SASRec-SS | 5 | 0 | 0 | 0 | 0.063 |
| m3-final-ml-1m | gts | none | Transition | 1 | 0 | 0 | 0 | 0 |
| m3-final-ml-1m | loo | none | BERT4Rec | 10 | 0 | 0 | 0 | 0.48 |
| m3-final-ml-1m | loo | none | gSASRec | 10 | 0 | 0 | 0 | 0.26 |
| m3-final-ml-1m | loo | none | MostPop | 1 | 0 | 0 | 0 | 0 |
| m3-final-ml-1m | loo | none | SASRec-BCE | 10 | 0 | 0 | 0 | 0.117 |
| m3-final-ml-1m | loo | none | SASRec-CE | 10 | 0 | 0 | 0 | 0.37 |
| m3-final-ml-1m | loo | none | SASRec-SS | 10 | 0 | 0 | 0 | 0.311 |
| m3-final-ml-1m | loo | none | Transition | 1 | 0 | 0 | 0 | 0 |
| m3-final-ml-1m | loo | train_eval | BERT4Rec | 10 | 0 | 0 | 0 | 0.579 |
| m3-final-ml-1m | loo | train_eval | SASRec-CE | 10 | 0 | 0 | 0 | 0.311 |
| m3-final-steam | gts | none | BERT4Rec | 5 | 0 | 0 | 0 | 16.334 |
| m3-final-steam | gts | none | gSASRec | 5 | 0 | 0 | 0 | 2.307 |
| m3-final-steam | gts | none | MostPop | 1 | 0 | 0 | 0 | 0.0 |
| m3-final-steam | gts | none | SASRec-BCE | 5 | 0 | 0 | 0 | 4.155 |
| m3-final-steam | gts | none | SASRec-CE | 5 | 0 | 0 | 0 | 2.5 |
| m3-final-steam | gts | none | SASRec-SS | 5 | 0 | 0 | 0 | 2.305 |
| m3-final-steam | gts | none | Transition | 1 | 0 | 0 | 0 | 0.001 |
| m3-final-steam | loo | none | BERT4Rec | 5 | 0 | 0 | 0 | 14.646 |
| m3-final-steam | loo | none | gSASRec | 5 | 0 | 0 | 0 | 1.415 |
| m3-final-steam | loo | none | MostPop | 1 | 0 | 0 | 0 | 0.0 |
| m3-final-steam | loo | none | SASRec-BCE | 5 | 0 | 0 | 0 | 2.866 |
| m3-final-steam | loo | none | SASRec-CE | 5 | 0 | 0 | 0 | 1.34 |
| m3-final-steam | loo | none | SASRec-SS | 5 | 0 | 0 | 0 | 1.262 |
| m3-final-steam | loo | none | Transition | 1 | 0 | 0 | 0 | 0.001 |
| m3-final-steam | loo | train_eval | SASRec-CE | 5 | 0 | 0 | 0 | 1.43 |
| m3-final-video-games | gts | none | BERT4Rec | 5 | 0 | 0 | 0 | 15.091 |
| m3-final-video-games | gts | none | gSASRec | 5 | 0 | 0 | 0 | 3.68 |
| m3-final-video-games | gts | none | MostPop | 1 | 0 | 0 | 0 | 0.0 |
| m3-final-video-games | gts | none | SASRec-BCE | 5 | 0 | 0 | 0 | 0.905 |
| m3-final-video-games | gts | none | SASRec-CE | 5 | 0 | 0 | 0 | 0.939 |
| m3-final-video-games | gts | none | SASRec-SS | 5 | 0 | 0 | 0 | 1.744 |
| m3-final-video-games | gts | none | Transition | 1 | 0 | 0 | 0 | 0.001 |
| m3-final-video-games | loo | none | BERT4Rec | 6 | 0 | 0 | 0 | 3.792 |
| m3-final-video-games | loo | none | gSASRec | 6 | 0 | 0 | 0 | 0.781 |
| m3-final-video-games | loo | none | MostPop | 1 | 0 | 0 | 0 | 0.0 |
| m3-final-video-games | loo | none | SASRec-BCE | 6 | 0 | 0 | 0 | 0.336 |
| m3-final-video-games | loo | none | SASRec-CE | 6 | 0 | 0 | 0 | 0.344 |
| m3-final-video-games | loo | none | SASRec-SS | 6 | 0 | 0 | 0 | 0.538 |
| m3-final-video-games | loo | none | Transition | 1 | 0 | 0 | 0 | 0.001 |
| m3-final-video-games | loo | train_eval | SASRec-CE | 6 | 0 | 0 | 0 | 0.35 |
| m3-tune-ml-1m | loo | none | BERT4Rec | 20 | 0 | 5 | 7 | 0.689 |
| m3-tune-ml-1m | loo | none | gSASRec | 20 | 0 | 7 | 11 | 0.416 |
| m3-tune-ml-1m | loo | none | SASRec-BCE | 20 | 0 | 11 | 3 | 0.141 |
| m3-tune-ml-1m | loo | none | SASRec-CE | 20 | 0 | 8 | 1 | 0.34 |
| m3-tune-ml-1m | loo | none | SASRec-SS | 20 | 0 | 9 | 1 | 0.221 |
| m3-tune-steam | loo | none | BERT4Rec | 20 | 0 | 4 | 5 | 17.253 |
| m3-tune-steam | loo | none | gSASRec | 20 | 0 | 7 | 4 | 5.551 |
| m3-tune-steam | loo | none | SASRec-BCE | 20 | 0 | 8 | 4 | 5.867 |
| m3-tune-steam | loo | none | SASRec-CE | 20 | 0 | 3 | 5 | 6.078 |
| m3-tune-steam | loo | none | SASRec-SS | 20 | 0 | 6 | 5 | 6.524 |
| m3-tune-video-games | loo | none | BERT4Rec | 20 | 0 | 10 | 6 | 3.689 |
| m3-tune-video-games | loo | none | gSASRec | 20 | 0 | 5 | 5 | 2.064 |
| m3-tune-video-games | loo | none | SASRec-BCE | 20 | 0 | 6 | 2 | 1.548 |
| m3-tune-video-games | loo | none | SASRec-CE | 20 | 0 | 4 | 2 | 1.332 |
| m3-tune-video-games | loo | none | SASRec-SS | 20 | 0 | 7 | 4 | 1.966 |
<!-- END generated:runs -->

## 11. Reproduction

```
uv sync --locked --extra cpu
uv run seqrec analyze results/volume-g2f1edjgjj/m3-tune-ml-1m.csv results/volume-g2f1edjgjj/m3-final-ml-1m.csv results/volume-g2f1edjgjj/m3-tune-video-games.csv results/volume-g2f1edjgjj/m3-final-video-games.csv results/volume-g2f1edjgjj/m3-tune-steam.csv results/volume-g2f1edjgjj/m3-final-steam.csv --out-dir results/analysis
uv run seqrec rq4 analyze      # the RQ4 tables of results/rq4 from runs.csv, reproduction.csv and latency.csv
uv run seqrec report           # rewrite the tables of this report, the figure data and the figures
uv run seqrec report --check   # as CI runs it: fail if a table or figure data file differs
uv run --no-sync pytest -q
```

`seqrec bootstrap runs/<batch> --out results/analysis/bootstrap-<batch>.csv` needs the per-user ranks, which stay with the run directories and are not committed (SPEC 4); on 2026-12-05 it reproduced the three committed bootstrap tables byte for byte from the archived runs (D081).

## 12. Ended

- **RQ3**, where training time goes: the harness and its decisions D071 to D079 are committed. The owner ended RQ3 on 2026-12-18 before any timing session or strict-fp32 quality run of H3c, so it has no answer (D094).
- **RQ4 on a large catalogue**: registered on Toys_and_Games (D085, [RQ4-LARGE.md](RQ4-LARGE.md)). The timing pilot ran on 2026-12-18: A1 to A4's epoch times on Toys_and_Games were 6.68 to 14.05 times Video_Games' at the same timing sizes (`results/runs/rq4-pilot-toys-and-games.csv`), above the registration's high estimates for A4 and, at the larger size, for A1 and A3. The cost projected from these times was 56.83 USD centrally and 105.21 USD in the worst case, above the cap of 22.20 USD and above the 93.73 USD the registration allows. The owner ended the part on 2026-12-18 before any tuning trial, so RQ4 has no answer on a large catalogue (D085).
- **RQ5**, HSTU and eSASRec against SASRec-CE: registered, and the registration released, before any run of either arm on real data (D087, D089, [RQ5-NEW-ARMS.md](RQ5-NEW-ARMS.md)). Both arms are implemented and agree with their authors' code on small inputs (D088). The timing pilot ran on 2026-12-14: at the anchor size and at the most expensive point of the search space, HSTU's epoch time was 35.00 and 20.54 times SASRec-CE's on MovieLens-1M and 7.78 and 8.03 times on Video_Games, and eSASRec's 1.56 and 1.72 times on MovieLens-1M and 1.18 and 1.58 times on Video_Games. The cost projected from these times put the worst case at 74.9950 USD with both datasets and 49.1460 USD with MovieLens-1M alone, above the cap of 26.45 USD, so both datasets were given up (Steam had been given up before the pilot). RQ5 was ended on 2026-12-15 with no comparison, so it has no answer (D089).

References are numbered as in [SPEC section 12](SPEC.md#12-references); HSTU is [38], arXiv 2402.17152v3, and eSASRec [39], arXiv 2508.06450v1.
