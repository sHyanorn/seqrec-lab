# Tasks

Milestones and checklists. Estimates: development hours / GPU hours / owner time.

## M0 Research, specification and feasibility (8 h / under 0.5 h / 15 min)

- [x] Literature, reference code, dataset terms and platform research
- [x] `docs/SPEC.md`, `docs/METHODS.md` (draft), `docs/TASKS.md`, `docs/DECISIONS.md` (D001 to D018)
- [x] uv project with locked PyTorch 2.15 (`cu132` on Windows; `cpu` and `cu132` extras on Linux)
- [x] `scripts/check_env.py` with CPU tests
- [x] Owner runs `scripts/check_env.py` on the laptop; JSON and summary committed under `results/env/`
- [x] Review the check results: SDPA backend availability and accuracy, `torch.compile`, memory per catalogue size, thermal behaviour; update D002, D003, D011 or the budget if they contradict assumptions

## M1 Data, evaluation and runner (18 h / 0 h / 30 min)

Data
- [x] Download scripts with SHA-256 records for the four datasets
- [x] Preprocessing (METHODS 2) and statistics table in `results/data/`
- [x] Compare statistics with published ones; explain differences above 1% in DECISIONS
- [x] Leave-one-out and temporal splits as typed split objects (METHODS 3)
- [x] Shuffled-order transform (METHODS 3.3)

Evaluation
- [x] Vectorised full-ranking evaluator with history masking and pessimistic ties
- [x] Single logged test reader (phases `final` and `anchor`, `test_access.jsonl`)

Correctness (METHODS 11)
- [x] Invariant assertions for preprocessing, both splits, training-only statistics and evaluation inputs; results stored in the run manifest
- [x] Known-answer tests: random scorer expectation, tie handling, hand-computed cases
- [x] Naive reference metrics and ranx cross-check (confirm ranx licence first)
- [x] Mutation tests for every data and evaluation mutation in 11.3 that does not need a model; mutation-to-detector table

Runner
- [x] Config schema and run directory layout (config, metrics, logs, NVML trace, manifest)
- [x] Batch runner: one command per batch, resumable, skips finished runs
- [x] Export command: aggregated CSV, test-access counts, truncation and GPU-hour summaries
- [x] NVML sampler shared with `scripts/check_env.py`

Freeze
- [x] Close METHODS section 13 open items
- [x] Silent-error review (independent, code and data flow only) and whole-diff review; fixes
- [x] Freeze METHODS (D014) before any model is trained on real data

## M2 Models, objectives and pilot (19 h / 10 h / 30 min)

- [x] SASRec backbone with causal and padding masks
- [x] BERT4Rec with Cloze training and mask-token inference
- [x] Objectives: full CE, chunked CE, sampled softmax, BCE, gBCE
- [x] Floor baselines: MostPop, first-order transition
- [x] Causality perturbation test; planted-rule test (NDCG@10 at least 0.95); shuffled-label and shuffled-order known-answer tests (D027)
- [x] Remaining mutation tests (label shift, causal mask removed, test read during tuning)
- [x] Tuning harness: Optuna TPE studies in SQLite, pruning, caps and truncation records (D028)
- [x] Pilot on the laptop: anchors on MovieLens-1M (METHODS 11.5), 3 seeds per arm for σ (validation only), epoch-time measurements on all datasets
- [x] Rented machine (D045, D046): runner set up, `check_env` report committed. The admission test was not passed; run times are compared only within one Pod (D046)
- [x] Pilot, anchors and the gSASRec rerun of D035 on the rented machine (all 64 runs trained; the anchors' test reads were made on the four existing runs before M3, D048; all four inside their bands, D032)
- [x] Anchors inside their bands within three anchor reads per arm, or the arm flagged as in METHODS 11.5 (D032: all four inside after one read)
- [x] Seed count from METHODS 7.5 (rule implemented: `seqrec seeds`); updated GPU projection from the rerun; descoping decisions if needed
- [x] Diagnostic measurement of step-time spread against the length of the timed window, on one Pod (D046)
- [x] Timing protocol written into METHODS (9.4) from its result (repeats per comparison, smallest difference reported as a finding, which runs of a comparison share a Pod), before any timing run of RQ2 or RQ3 (D046)
- [x] Silent-error review and whole-diff review; fixes (D049)

Before M3 tuning starts
- [x] CPU continuous integration: tests and lint on every push (`ci.yml`). No test needs prepared data; CI installs the `crosscheck` group, so the cross-check against ranx runs there (D090). Commits pushed by a batch job start no run
- [x] Invariant checks run once per process and are cached with the splits (`load_splits`), so a dataset rebuilt while a batch runs is not checked again; key the cache on the stored file, or rerun the checks per run (left as it is, D049: no job rebuilds data while a batch runs)
- [x] No check that `seqs.items` equals `full.items[seqs.pos]` in every split; add it to the invariants (METHODS 11.1, D049)
- [x] bf16 training is checked only by the output dtype; also check an intermediate activation (`test_training_under_autocast_runs_the_encoder_in_bf16`)
- [x] The known-answer test for the shuffled-order transform (METHODS 3.3) is weak; test exact orders on a hand-made case
- [x] The anchor-read limit is enforced in `test_run`, not in `read_test`; move it into the reader so every caller is bound by it (D049)
- [x] Median pruning counts its steps from a trial's start epoch, so gSASRec trials are not compared inside the plateau before the start rule fires (D044; deviation from METHODS 5.4)
- [x] Execution mode decided before any M3 run: the arm's own step stays in every arm (D048). On small configurations the step is bound by kernel launches, so wall-clock time to target (H2a) mostly measures launch overhead there, and the report says so. The pilot timings and the D034 projection stand

## M3 RQ1 and RQ2 runs (6 h / projection pending the pilot rerun, D045 / no owner time per batch)

- [x] Check whether the negative-sampling comparison announced in the amazon-science/RecArena repository has been published; record its overlap with RQ2 in DECISIONS (D050: announced, not published)
- [x] Tuning plans take a `start_limit` field, doubled together with the caps when a plan is doubled (D035, D049)
- [x] Tuning batches per dataset (leave-one-out): MovieLens-1M (D052), Video_Games (D057) and Steam (D066) done; MovieLens-20M dropped (D070)
- [x] After the first gSASRec study: read the share of trials that start, and decide whether `no_start` trials need another treatment in TPE (D044): 12 of 20 started on MovieLens-1M (D052); the owner kept the rule as it is (D044)
- [x] Truncation check per arm; doubled caps where required (METHODS 5.2): MovieLens-1M done, three arms doubled (D052); Video_Games done, three arms doubled (D057); Steam done, five arms doubled (D066); MovieLens-20M dropped (D070)
- [x] Final runs on leave-one-out and the temporal split, seeds per METHODS 7.5: MovieLens-1M done, 99 runs with ten leave-one-out seeds, each tested once (D053, D054); Video_Games done, 65 runs with six leave-one-out seeds, each tested once (D058, D062, D063); Steam done, 59 runs with five leave-one-out seeds, each tested once (D065, D067, D069); MovieLens-20M dropped (D070)
- [x] Re-estimate σ after 5 seeds per dataset and add seeds if the rule requires: MovieLens-1M done, n = 10 (D053); Video_Games done, n = 6 (D062); Steam done, n = 5 (D067); MovieLens-20M dropped (D070)
- [x] Shuffled-order control runs (D017): MovieLens-1M done (D054); Video_Games done (D063); Steam done (D069); MovieLens-20M dropped (D070)
- [x] Export and push aggregated results: MovieLens-1M done, with its confirmatory analysis (D054, docs/RESULTS.md); Video_Games done, with its confirmatory analysis (D063, docs/RESULTS.md); Steam done, with its confirmatory analysis (D069, docs/RESULTS.md); MovieLens-20M dropped (D070), and the analysis tables apply D070
- [x] Supplementary power per comparison, outside every decision (D055)
- [x] Two-level bootstrap of METHODS 7.6 per dataset, computed on the volume: code done (D056); MovieLens-1M done (`results/analysis/bootstrap-m3-final-ml-1m.csv`, D054); Video_Games done (`results/analysis/bootstrap-m3-final-video-games.csv`, D063); Steam done (`results/analysis/bootstrap-m3-final-steam.csv`, D069); MovieLens-20M dropped (D070)
- [x] Leave-one-out rows compared with the source log (D060)
- [x] Seed count checked against the committed estimate before a final test read (D064)
- [x] Silent-error review and whole-diff review (D080)
- [x] RQ4 go or no-go (D015): RQ4 runs in two parts (D083)

## M4 RQ3 efficiency (10 h / 15 h / 1 h)

- [ ] Benchmark harness: backends, mask forms, precisions, lengths, catalogue sizes, `torch.compile`: code committed (D071 to D079); ended before any session (D094)
- [ ] Component timing with CUDA events and profiler attention share: code committed; ended before any session (D094)
- [ ] Controlled sessions per METHODS 9, D045 and the timing protocol of D046 (2 to 3 sessions on the rented machine, each within one Pod): ended (D094)
- [ ] bf16 vs fp32 quality runs for H3c: ended (D094)
- [ ] Export results: ended (D094)

## M5 RQ4 retrieval, conditional (8 h / 15 h / 15 min)

- [x] Embedding export from final runs: item and query vectors from the checkpoints of the 84 leave-one-out final runs of A1 to A4, each reproducing its training record (D084, `results/rq4/reproduction.csv`)
- [x] faiss exact, HNSW and IVF indices with parameters fixed in advance (D084)
- [x] Recall@10 against exact search, NDCG@10 change, latency (`results/rq4/`, `seqrec rq4 analyze`, REPORT section 8)
- [x] Silent-error review and whole-diff review; fixes (D092)
- [x] Large-catalogue part registered on Toys_and_Games (D085), its statistics checked (D086)
- [ ] Large-catalogue part: training and RQ4 on Toys_and_Games: pilot done; tuning, final runs and RQ4 ended (D085)

## M6 Analysis and report (12 h / 0 h / 0)

- [x] Statistical analysis exactly as in METHODS 7 to 10; deviations listed (REPORT section 3). RQ3 was not run (D094)
- [x] Figures and tables: RQ1 and RQ2 done (`results/report/`, D082); RQ4's first part done (REPORT section 8). RQ3 was not run (D094)
- [x] `docs/REPORT.md` and README: RQ1 and RQ2 done (D082); RQ4's first part done. RQ3 was not run (D094)
- [ ] Checkpoints of the M3 final runs as the release `checkpoints-v1` (D091): the list, `scripts/checkpoints.py` and the recompute test committed; the release is still to be made
- [x] Final whole-repository review (D093)

## M7 RQ5 HSTU and eSASRec (not estimated / 31.4 h low, 51.0 h central, 88.5 h worst case, registration section 7 / the owner's decision on the money)

- [x] Scope: the two models become arms A6 and A7 with a question of their own (D087)
- [x] HSTU and eSASRec in plain PyTorch; each block and network within 1e-5 of its authors' code on small inputs (D088)
- [x] Timestamps carried to a model that reads them; a target's time reaches no model (D088)
- [x] Planted-rule and known-answer tests for both arms; breaks recorded in `docs/MUTATIONS.md`
- [x] A1 to A5 compared with values recorded at `edcc08c` (`tests/test_golden.py`, D088)
- [x] Silent-error review and whole-diff review; fixes (D088)
- [x] Registration `docs/RQ5-NEW-ARMS.md` committed and released before any run of A6 or A7 on real data (D089)
- [x] The owner's decision on the money, with the registration's estimate (D087): a cap of 26.45 USD, then no further money (D089)
- [x] Plans and their writer, and the re-projections, before the pilot (registration, section 9; D089)
- [ ] Each source's sampled softmax for the anchors, checked against the source's code: stopped (D089)
- [ ] Pilot, anchors, then tuning, final runs and test reads per dataset (registration, section 4): pilot done; anchors, tuning, final runs and test reads stopped (D089)
- [ ] Analysis of the registration's section 5, committed with its tests before the first test read of a final run: stopped (D089)
- [ ] Results in `docs/REPORT.md`: stopped (D089)
