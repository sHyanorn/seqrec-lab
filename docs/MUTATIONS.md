# Mutation checks

Each row is a silent bug injected by a test in `tests/test_mutations.py` (METHODS 11.3) and the check that catches it. A mutation without a detector gets a new test before the milestone is delivered.

| Mutation | Test | Caught by |
|---|---|---|
| Validation item placed in the training sequence | `test_validation_item_in_training` | train: no evaluation targets |
| Test item placed in the training sequence | `test_test_item_in_training` | train: no evaluation targets |
| Targets off by one position | `test_targets_off_by_one` | train: no evaluation targets |
| Target included in its own input (evaluation inputs only) | `test_target_inside_its_input` | validation: inputs precede target |
| Evaluation input drops an earlier item | `test_evaluation_input_drops_an_item` | input holds every earlier in-vocabulary item; loo: validation input equals training |
| Training rows out of step with the validation input (reversed, swapped between two users of equal length, shuffled with other keys) | `test_training_rows_out_of_step_with_the_validation_input` | loo: validation input equals training sequence |
| Items of a sequence reordered apart from their log positions | `test_items_detached_from_their_log_positions` | train, validation, test: items match log |
| Popularity computed on all data | `test_statistic_from_all_data` | statistic was not computed from this training split |
| Temporal cutoff off by one at tied timestamps | `test_temporal_cutoff_off_by_one_at_ties` | gts: validation targets inside validation period |
| Temporal vocabulary taken from the whole log | `test_temporal_vocabulary_from_whole_log` | gts: vocabulary is the 5-core of the training period |
| Temporal vocabulary from a single-pass filter, in the split builder and the shared k-core code alike | `test_temporal_vocabulary_from_a_single_pass_filter` | gts: vocabulary is the 5-core of the training period, recomputed by the check's own code |
| Temporal validation target is the first item of the period | `test_temporal_validation_target_first_not_last` | gts: validation target is the last item up to the cutoff |
| Temporal evaluation sets missing half their users, or holding a user twice (validation and test) | `test_temporal_evaluation_users_differ_from_the_registered_ones` | gts: validation target is the last item up to the cutoff, with the users recomputed from the source log |
| Temporal split's times one unit early inside the training period, so an interaction of the validation period enters training | `test_temporal_split_times_one_unit_early_in_the_training_period` | gts: vocabulary is the 5-core of the training period, which compares the split's rows with the log's by user and time |
| Temporal split's user boundary moved by one row between two users in no evaluation set | `test_temporal_split_rows_moved_between_two_training_users` | gts: vocabulary is the 5-core of the training period, which compares the split's rows with the log's by user and time |
| Temporal training sequences missing half their users, or given a user with one vocabulary interaction | `test_temporal_training_users_differ_from_the_registered_ones` | gts: validation target is the last item up to the cutoff, which also compares the training sequences with those of METHODS 3.2 from the source log |
| Leave-one-out user boundary moved by one row, times one unit early, or items numbered against key order | `test_leave_one_out_rows_differ_from_the_log` | loo: sequence lengths, which compares each user's sequence with the rows the 5-core of the whole log keeps |
| Leave-one-out sequences from a 6-core | `test_leave_one_out_rows_from_a_six_core` | loo: sequence lengths, with the 5-core recomputed by the check's own code |
| Leave-one-out sequences from a single-pass filter | `test_leave_one_out_rows_from_a_single_pass_filter` | items meet 5-core |
| History masking removed | `test_history_masking_removed` | candidate count must equal N minus distinct history items |
| History masking limited to the truncated input | `test_history_masking_limited_to_truncated_input` | candidate count must equal N minus distinct history items |
| History masking applied to the target | `test_history_masking_applied_to_target` | target score must stay finite after masking |
| Evaluation scores in bf16 | `test_scores_in_bf16` | evaluation scores must be fp32 |
| Tuning run evaluates on test data | `tests/test_runner.py::test_tuning_run_cannot_reach_test_data` | the sealed stand-in raises in tuning runs |
| Test data opened outside the approved paths | `tests/test_isolation.py` | static scan of `unseal` calls |
| Test read in a tuning run | `tests/test_runner.py::test_batches_through_cli`, `test_test_reader_rejects_other_phases` | reader refuses phase `tune`; export recounts reads |
| A final run read twice, or an anchor run given a final read | `tests/test_runner.py::test_export_reports_a_final_run_that_read_test_data_twice`, `test_export_reports_an_anchor_run_that_used_a_final_read` | export recounts reads |
| A final plan tested with other leave-one-out seeds than METHODS 7.5 gives, or with a seed record of other runs | `tests/test_seed_record.py` | the seed record check before any read (D064) |
| A fourth anchor read for an arm | `tests/test_runner.py::test_anchor_reads_are_capped`, `test_the_reader_itself_refuses_a_fourth_anchor_read` | the reader's own count over all runs and machines |
| Last checkpoint scored instead of the best | `tests/test_runner.py::test_best_checkpoint_is_the_one_scored` | validation score of the restored checkpoint |

Added in M2, with the models:

| Mutation | Test | Caught by |
|---|---|---|
| SASRec labels equal to the inputs (no shift) | `test_sasrec_labels_not_shifted` | batch check: labels are the inputs shifted by one position |
| BCE negatives drawn excluding the full history, test item included | `test_bce_negatives_exclude_the_full_history` | sampler fingerprint differs from the training split |
| SASRec causal mask removed | `test_sasrec_causal_mask_removed` | causality perturbation (`tests/test_sasrec.py::assert_causal`) |
| Softmax over the padding id as well as the items | `test_softmax_includes_the_padding_id` | naive softmax over items 1..N |
| Sampled-softmax negatives equal to the positive kept | `test_sampled_softmax_keeps_collisions` | loss with the colliding column removed |
| BERT4Rec scored without an appended mask token | `tests/test_known_answers.py::test_bert4rec_scored_without_its_mask_token_fails` | planted-rule NDCG@10 below 0.95 |
| Tuning trial evaluates on test data | `tests/test_tune.py::test_trials_cannot_reach_test_data` | the sealed stand-in raises inside a trial, which fails |

Added in M4, with the timing and decision rules of RQ3 (`tests/test_rq3_mutations.py`):

| Mutation | Test | Caught by |
|---|---|---|
| A repeat's step time from the median block instead of the window's time over its steps | `test_step_time_from_the_median_block` | `check_window_step_time`: one slow block in ten |
| Warm-up steps not run, so slow first steps enter the window | `test_warm_up_skipped` | `check_warm_up_is_not_timed`: planted slow warm-up |
| Attention time without the work of an event's children | `test_attention_events_without_their_children` | `check_attention_attribution`: planted profile tree |
| H3a's slowest and fastest backend fixed by their point medians | `test_h3a_backends_fixed_by_their_point_medians` | `check_h3a_reselection`: exact interval of max/min, never below 1 |
| Conditions resampled together | `test_conditions_resampled_together` | `check_h3c_interval`: exact bootstrap of independent medians |
| 90% instead of 95% intervals | `test_ninety_percent_intervals` | `check_h3c_interval` |
| H3b's share over the proxy time instead of the full time | `test_h3b_share_over_the_proxy_time` | `check_h3b_interval` |
| H3c's ratio inverted | `test_h3c_ratio_inverted` | `check_h3c_interval` |
| H3b's or H3c's limit moved | `test_limits_moved` | `check_limits`: a lower bound of exactly 0.5 fails H3b, exactly 1.3 passes H3c |
| Noise as the mean spread instead of the largest | `test_noise_as_the_mean_spread` | `check_noise_and_reading` |
| Noise left out of H3a's verdict | `test_noise_ignored_in_the_h3a_verdict` | `check_h3a_verdicts`: "not decided at this precision" |
| A difference equal to the noise reported as a difference | `test_a_difference_equal_to_the_noise_reported` | `check_noise_and_reading` |
| Clock limit of 10% instead of 5% | `test_clock_limit_of_ten_percent` | `check_exclusion_rule` |
| Power brake events ignored | `test_power_brake_events_ignored` | `check_exclusion_rule` |

Added in S1, with the checks of the committed results and the report (D081, D082). Each break was made once in a copy; `tests/test_report.py` keeps the edited block and the changed figure value as tests:

| Mutation | Test | Caught by |
|---|---|---|
| A cell of `results/volume-g2f1edjgjj/overview.csv` changed | `tests/test_committed_results.py::test_the_run_summaries_follow_from_the_batch_files` | summaries rewritten from the batch files, byte for byte |
| A bootstrap estimate shifted by 1e-6 | `tests/test_committed_results.py::test_each_bootstrap_table_agrees_with_the_tests_and_the_runs` | estimate against `tests.csv` within 1e-9 |
| A number edited inside a generated block | `tests/test_report.py::test_an_edited_number_in_a_block_fails_the_check` | `seqrec report --check` |
| A figure data value changed | `tests/test_report.py::test_a_changed_figure_value_fails_the_check` | `seqrec report --check` |
| An "ours" cell of `published_quality.csv` changed | `tests/test_report.py::test_ours_is_the_committed_arm_mean` | `arms.csv`, unrounded |
| A published row marked comparable with another catalogue size | `tests/test_report.py::test_each_published_row_follows_the_inclusion_rule` | the role rule of D082 |

Added in S1, with the M3 reviews (D080):

| Mutation | Test | Caught by |
|---|---|---|
| A final run whose test read did not complete left out of its arm in the bootstrap or the analysis | `tests/test_bootstrap.py::test_a_run_whose_read_did_not_complete_stops_the_bootstrap`, `tests/test_confirm.py::test_a_final_run_whose_read_did_not_complete_stops_the_analysis` | status `test_failed` stops both, as `trained` does |
| Temporal-split runs taken into the bootstrap | `tests/test_bootstrap.py::test_the_report_reads_the_tested_leave_one_out_runs_of_a_batch` | the arm's run count: the temporal run has a seed the leave-one-out runs lack |

Added in M5, with the RQ4 code (D084), in `tests/test_rq4.py`. The first four tests inject their fault themselves; each break below them was made once in a copy of the code and failed the test named, for the reason given:

| Mutation | Test | Caught by |
|---|---|---|
| Another seed's checkpoint in a run directory, its hash made to match | `test_another_seeds_checkpoint_fails_the_ndcg_check` | validation NDCG@10 against `summary.json`, 1e-3 (on these synthetic runs the seeds differ by more) |
| One flipped byte in `best.pt` | `test_a_flipped_byte_in_the_checkpoint_stops_the_run` | the checkpoint's hash, before it is loaded |
| Other data: log, leave-one-out or training fingerprint | `test_other_data_fail_the_fingerprint_checks` | fingerprints against `stats.csv` and the manifest |
| Test split opened while a run is loaded, verified or measured | `test_rq4_reads_no_test_data` | every opening but the invariant checks' made to fail |
| Item ids shifted by one (faiss id taken as the item id) | `test_exhaustive_settings_return_the_exact_top_10` | exact top 10 at efSearch = N, nprobe = nlist and on the flat index |
| History masking removed from the index lists | `test_the_flat_masked_path_gives_the_exact_validation_ndcg` | `IndexFlatIP`'s NDCG@10 against `evaluate`'s, 1e-4 |
| Query taken at position −2 | `test_query_times_item_table_equals_scores` | query times item table against `scores()` |
| Query vector kept as a view of its batch's hidden states | `test_query_vectors_do_not_keep_each_batchs_hidden_states` | every earlier batch's output freed before the next forward pass |
| A tie at rank 10 counted against the index | `test_a_tie_at_rank_10_counts_against_neither_index` | planted tie at ranks 10 and 11 |
| IVF k-means seeded anew for each build | `test_a_second_build_gives_the_same_index` | two builds compared |
| RQ4 given a test split | `test_rq4_refuses_any_split_but_validation` | the validation phase check |
| Welch interval from the normal quantile | `test_welch_interval_matches_scipy` | scipy's Welch interval |
| Checkpoint loaded without mapping it to the CPU | `test_a_checkpoint_saved_from_the_gpu_loads_on_the_cpu` | a checkpoint whose tensors are tagged as CUDA tensors, as the Pods saved them |
| Every user of a batch searched with the batch's largest k' | `test_each_user_is_searched_with_its_own_k_prime` | each user's k' recorded at every search point |
| Single-query warm-up skipped | `test_latency_warms_up_untimed_and_times_each_search` | the count of searches made |
| A pair without an interval counted as within the margin | `test_a_pair_without_an_interval_leaves_the_hypothesis_not_decided` | the reading "not decided" |

Added with RQ4's large catalogue (D085); tests in `tests/test_extension.py` unless named:

| Mutation | Test | Caught by |
|---|---|---|
| `seqrec data prepare` prepares Toys_and_Games by default | `test_the_extension_is_prepared_only_when_named` | the default list holds the core datasets only |
| The temporal split built for Toys_and_Games | `test_the_extension_is_prepared_without_a_temporal_split` | its rows in `stats.csv` are `log` and `loo` |
| A published Toys_and_Games size changed in `configs/published_stats.csv` | `test_the_extension_is_prepared_without_a_temporal_split` | the official 5-core table's values |
| The run-configuration check removed | `test_a_run_outside_the_registration_is_refused` | temporal split, shuffle, BERT4Rec, Transition and the anchor phase each raise |
| A plan listing MostPop on Toys_and_Games accepted | `test_a_plan_with_a_mostpop_run_is_refused_before_any_training_or_read` | the plan check of `run` and `test` |
| The final plan of Toys_and_Games built by the M3 rule | `test_the_final_plan_is_a1_to_a4_with_seeds_1_to_5_in_seed_rounds` | 20 runs of A1 to A4, seeds 1 to 5 in rounds |
| The final plan of Toys_and_Games accepting 6 or 10 seeds | `test_the_final_plan_has_five_fixed_seeds` | the fixed seeds |
| The test read of Toys_and_Games asking for a seed record | `test_a_final_plan_with_seeds_1_to_5_is_read_without_a_seed_record` | 20 reads without a record |
| The seed check of Toys_and_Games skipped | `test_a_final_plan_with_other_seeds_is_refused_before_any_read` | seeds 1 to 4 or 1 to 6 of one arm refused, no read |
| `seqrec analyze` taking Toys_and_Games runs | `test_the_analysis_and_the_bootstrap_refuse_its_runs` | the refusal before any table is written |
| `seqrec bootstrap` taking Toys_and_Games runs | `test_the_analysis_and_the_bootstrap_refuse_its_runs` | the refusal of its run directories |
| The tuning plan with 20 trials | `test_the_tuning_and_pilot_plans_follow_the_registration`, `tests/test_plans.py::test_every_tuning_plan_has_the_registered_trial_budget` | 10 trials per study |
| A pilot run with another size | `test_the_tuning_and_pilot_plans_follow_the_registration` | the M2 pilot's Video_Games timing runs |
| A core dataset's rows missing from `results/data/stats.csv` | `tests/test_data.py::test_committed_data_files_are_in_registry_order` | every core dataset in registry order |
| The setup task accepting any dataset name | `tests/test_batch_steps.py::test_the_setup_task_rejects_other_datasets` | names from `DATASETS` only |
| Another task accepting the `datasets` input | `tests/test_batch_steps.py::test_only_the_setup_task_takes_datasets` | the check of the inputs |
| `prepare` ignoring the named datasets | `tests/test_batch_steps.py::test_prepare_passes_the_named_datasets` | the command `seqrec data prepare` receives |
| The re-projection without 1.5 times the epochs, or ignoring the price read | `test_the_pilot_re_projection_follows_the_registered_rule` | the values of `docs/RQ4-LARGE.md` section 7 |
| The cap check of the re-projection removed | `test_the_re_projection_stops_above_the_cap_or_without_a_pilot_run` | exit status 1 above 93.73 USD |
| The re-projection without its check of missing runs, or accepting a price of 0 | `test_the_re_projection_stops_above_the_cap_or_without_a_pilot_run` | the named missing run; a positive price |
| A tuning plan with a study its dataset does not allow, loaded | `test_a_tuning_plan_with_another_arm_is_refused_when_loaded` | the check when the plan is loaded, before any warm-up |
| The final plan of Toys_and_Games with seeds 0 to 4 | `test_the_extension_passes_plan_run_test_read_and_export_on_cpu` | the seed check before the test reads |
| Toys_and_Games missing from `DATASETS` in `batch_steps.sh` | `tests/test_batch_steps.py::test_the_setup_task_accepts_registered_datasets` | the check of the inputs |
| `prepare` going on after an unknown dataset | `tests/test_batch_steps.py::test_prepare_stops_before_seqrec_on_an_unknown_dataset` | no `seqrec` call |
| `rq4 analyze` counting a run whose reproduction record failed | `tests/test_rq4_analysis.py::test_a_run_that_fails_a_check_is_left_out_and_named` | the arm's run count and the run named as left out |
| `rq4 analyze` without the check of IndexFlatIP's NDCG@10 against the exact value | `tests/test_rq4_analysis.py::test_a_run_that_fails_a_check_is_left_out_and_named` | the arm's run count and the run named as left out |
| `rq4 analyze` without the check of the query vectors against `scores()` | `tests/test_rq4_analysis.py::test_a_run_that_fails_a_check_is_left_out_and_named` | the arm's run count and the run named as left out |
| `rq4 analyze` counting a run with a search point missing | `tests/test_rq4_analysis.py::test_a_run_that_fails_a_check_is_left_out_and_named` | the arm's run count and the run named as left out |
| RQ4 standard deviations with ddof 0 | `tests/test_rq4_analysis.py::test_the_rq4_tables_follow_from_the_committed_measures` | the committed tables, byte for byte |
| An interval whose lower end equals +0.02 taken as wholly beyond, in `hypothesis.position`, from which `reading` follows | `tests/test_rq4_analysis.py::test_an_interval_that_touches_the_margin_decides_nothing` | the reading at the boundary |
| Shuffled-order runs among the runs RQ4 expects | `tests/test_rq4_analysis.py::test_every_run_of_d084_counts` | 84 runs, none left out |
| The RQ4 summary giving IVF-Flat's recall for HNSW | `tests/test_report.py::test_the_committed_blocks_and_figure_data_follow_from_the_committed_results` | `seqrec report --check` |
| RQ4 arm means taken as medians | `tests/test_rq4_analysis.py::test_the_aggregation_and_the_readings_on_known_values` | the hand-computed mean |
| The RQ4 hypothesis computed on the NDCG change | `tests/test_rq4_analysis.py::test_the_aggregation_and_the_readings_on_known_values` | the known readings |
| An RQ4 pair's difference taken as b minus a | `tests/test_rq4_analysis.py::test_the_aggregation_and_the_readings_on_known_values` | the sign of the hand-computed difference |
| Only each arm's first run aggregated | `tests/test_rq4_analysis.py::test_the_aggregation_and_the_readings_on_known_values` | the hand-computed mean |
| Latency over rounds as a mean (`latency.summarize`) | `tests/test_rq4_analysis.py::test_the_latency_summaries_over_rounds_and_over_runs` | the median of three rounds |
| Latency over runs as a mean (`latency_summary.csv`) | `tests/test_rq4_analysis.py::test_the_latency_summaries_over_rounds_and_over_runs` | the median of three runs |
| nlist rounded down | `tests/test_rq4.py::test_the_search_points_of_d084` | 403 lists for 162,035 items |
| A primary flag in runs.csv against D084 left unchecked | `tests/test_rq4_analysis.py::test_a_primary_flag_against_d084_stops_the_analysis` | the ValueError |
| Left-out runs not named in the report | `tests/test_rq4_analysis.py::test_the_rq4_text_follows_other_readings_and_left_out_runs` | the named run |

Added with the figures as PDF for a document that typesets them, and the figure of recall@10 against efSearch and nprobe. Each break was made once in a copy:

| Mutation | Test | Caught by |
|---|---|---|
| The PDF figures keep their creation date | `tests/test_report.py::test_the_figures_command_draws_the_same_figures_as_pdf` | no `/CreationDate` in the file |
| The format ignored, so SVG is drawn | `tests/test_report.py::test_the_figures_command_draws_the_same_figures_as_pdf` | one PDF per committed figure |
| The exact search drawn among the recall curves | `tests/test_report.py::test_the_recall_figure_draws_every_search_point_of_every_arm` | one row per approximate search point |
| Every second search point left out of the recall figure | `tests/test_report.py::test_the_recall_figure_draws_every_search_point_of_every_arm` | the points of `results/rq4/points.csv` |

Added with A6 `hstu` and A7 `esasrec` and the timestamps they read (D087, D088). Each break was made once in a copy:

| Mutation | Test | Caught by |
|---|---|---|
| A training row's times taken from the next items, so a position's query time is its label's | `tests/test_times.py::test_timed_batch_carries_the_times_of_its_inputs`, `tests/test_times.py::test_the_time_of_a_rows_last_label_is_never_read` | the times of the input items by hand; a changed last label's time changes the batch |
| Times left in the source's unit, days for Steam and milliseconds for Video_Games | `tests/test_rq5_arms.py::test_hstu_reads_every_dataset_in_seconds` | the times the network receives, in training and in scoring |
| HSTU's position distance with its sign flipped | `tests/test_hstu.py::test_network_matches_the_reference` | the authors' network, within 1e-5 |
| HSTU's time bucket without its clamp | `tests/test_hstu.py::test_time_buckets_by_hand` | bucket 128 for a gap of 4e18 seconds |
| HSTU's causal mask removed | `tests/test_hstu.py::test_outputs_are_causal_in_items_and_times` | a later item or time changes an earlier output |
| HSTU's padded keys set to minus infinity before SiLU | `tests/test_hstu.py::test_network_matches_the_reference`, `tests/test_hstu.py::test_padded_positions_do_not_reach_the_outputs` | NaN outputs |
| eSASRec's attention gate computed on the normalised stream | `tests/test_esasrec.py::test_block_matches_the_reference_layer`, `tests/test_esasrec.py::test_network_matches_the_reference_backbone` | the authors' layer, within 1e-5 |
| SwiGLU's two branches swapped | `tests/test_esasrec.py::test_swiglu_by_hand`, `tests/test_esasrec.py::test_swiglu_matches_the_reference` | the hand-computed value |
| HSTU's output vectors not normalised | `tests/test_hstu.py::test_network_matches_the_reference`, `tests/test_rq5_arms.py::test_hstu_scores_and_trains_on_cosines_at_temperature_0_05` | the authors' network; unit norms |
| HSTU's temperature dropped from the loss | `tests/test_rq5_arms.py::test_hstu_scores_and_trains_on_cosines_at_temperature_0_05` | the cross-entropy of the cosines over 0.05 |
| HSTU's temperature dropped from the scores | `tests/test_rq5_arms.py::test_hstu_scores_and_trains_on_cosines_at_temperature_0_05` | the cosines over 0.05 |
| A target's time written over the last input time before scoring | `tests/test_times.py::test_a_targets_time_never_reaches_a_scorer`, `tests/test_isolation.py::test_only_the_split_code_names_a_targets_time` | changed target times change what the scorer receives; `eval/ranking.py` names `target_ts` |
| `analyze` accepting a batch with a new arm's runs | `tests/test_rq5_arms.py::test_the_analysis_and_the_bootstrap_refuse_their_runs` | no ValueError |
| The bootstrap accepting a new arm's runs | `tests/test_rq5_arms.py::test_the_analysis_and_the_bootstrap_refuse_their_runs` | no ValueError |
| HSTU's dropout on a block's gated output removed | `tests/test_rq5_arms.py::test_every_dropout_acts_in_training_and_none_in_evaluation` | one dropout call in a training pass where three are due |
| HSTU's dropout on its inputs removed | `tests/test_rq5_arms.py::test_every_dropout_acts_in_training_and_none_in_evaluation` | the count of dropout calls |
| eSASRec's dropout on the feed-forward branch removed | `tests/test_rq5_arms.py::test_every_dropout_acts_in_training_and_none_in_evaluation` | the count of dropout calls |
| eSASRec's dropout inside SwiGLU removed | `tests/test_rq5_arms.py::test_every_dropout_acts_in_training_and_none_in_evaluation` | the count of dropout calls |
| HSTU scoring and training on the input table when the output table is separate | `tests/test_rq5_arms.py::test_a_separate_output_table_is_the_one_trained_and_scored` | the scores from the output table |
| eSASRec scoring on the input table when the output table is separate | `tests/test_rq5_arms.py::test_a_separate_output_table_is_the_one_trained_and_scored` | the scores from the output table |
| eSASRec training on the input table when the output table is separate | `tests/test_rq5_arms.py::test_a_separate_output_table_is_the_one_trained_and_scored`, `tests/test_esasrec.py::test_item_table_dropout_is_shared_between_inputs_and_outputs` | the cross-entropy over the output table |
| eSASRec's separate output table read without dropout in training | `tests/test_esasrec.py::test_item_table_dropout_is_shared_between_inputs_and_outputs` | the share of zeros in the table the loss reads |
| HSTU's logits computed inside autocast | `tests/test_rq5_arms.py::test_hstu_computes_its_logits_in_fp32_outside_autocast` | autocast is on where the loss is computed |
| A final plan of the new arms passing the seed check unread | `tests/test_rq5_arms.py::test_a_final_plan_of_the_new_arms_needs_the_comparators_seeds` | no refusal for a plan with wrong seeds |
| A position's time taken from the next item in training and in evaluation, the target's at the last position, with the batch check switched off | `tests/test_known_answers.py::test_hstu_cannot_learn_a_rule_decided_by_the_target_items_time` | NDCG@10 of about 0.99 where at most 0.75 is allowed |
| Attention dropout of A1 to A5 removed | `tests/test_golden.py` | each arm's losses and scores beyond 1e-5 and its metrics off the recorded values |
| One evaluated user's rank set to 1 in the evaluator | `tests/test_golden.py`, `tests/test_ranking.py::test_evaluate_masks_full_history_beyond_model_length` | each arm's metrics off the recorded values, by at most 0.0041 (one user of 243), with every loss and score unchanged |
| A second final run of a seed, under a tag, passing the seed check of RQ5's final plans | `tests/test_rq5_arms.py::test_a_final_plan_of_the_new_arms_holds_each_seed_once` | no refusal for a plan with two final runs of one arm and seed |
| The chunked cross-entropy leaving out the last, partial chunk | `tests/test_rq5_arms.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_sasrec.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_losses.py::test_chunked_ce_has_the_same_loss_and_gradients` | the loss of the chunked step, 1 to 1.3 percent below the plain one |
| The chunked cross-entropy cut off from the encoder, its hidden states detached | `tests/test_rq5_arms.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_sasrec.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_losses.py::test_chunked_ce_has_the_same_loss_and_gradients` | the gradients, from the item table on, with the loss unchanged; the test of the loss finds no gradient reaching the hidden states |
| The chunked cross-entropy averaging the means of its chunks | `tests/test_rq5_arms.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_sasrec.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_losses.py::test_chunked_ce_has_the_same_loss_and_gradients` | the loss of the chunked step, off by 2e-3 of itself for HSTU, 6e-5 for SASRec and 3e-5 for eSASRec against an allowance of 1e-5 |
| The chunked cross-entropy returning twice the loss | `tests/test_rq5_arms.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_sasrec.py::test_chunked_ce_trains_like_plain_ce`, `tests/test_losses.py::test_chunked_ce_has_the_same_loss_and_gradients` | the loss; the comparison of weights after the step, made before, passed for HSTU |

Added with the tests of gradient clipping and of each arm's LayerNorm epsilon (D088, amendment of 2026-12-13). Each break was made once in a copy:

| Mutation | Test | Caught by |
|---|---|---|
| Epsilon of SASRec's last LayerNorm doubled | `tests/test_trainer.py::test_each_layer_norm_takes_the_epsilon_of_the_arms_source` | an epsilon of 2e-8 in A1 to A4, where 1e-8 is required |
| Gradient clipping moved after Adam's step | `tests/test_trainer.py::test_adam_steps_on_gradients_clipped_to_norm_5` | a gradient norm of 82 to 61,964 at Adam's step in all seven neural arms, where 5 is required |

Added with the check of the typed numbers (D095). Each break was made once in the repository; `tests/test_report.py::test_an_edited_typed_number_fails` keeps them as tests:

| Mutation | Test | Caught by |
|---|---|---|
| A span of the README's results edited: 39.7% to 37.9%, 22.8% to 28.2% | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the largest value of the results table row |
| gSASRec's gap on Steam in the README edited, 1.5% to 1.9% | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam value of `tests.csv` |
| An end of an interval typed in RESULTS edited | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the rows of `tests.csv` and the bootstrap tables |
| BERT4Rec's Steam NDCG@10 in the README's limits edited, 0.0718 to 0.0781 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam mean of `arms.csv` (D095, amendment of 2026-12-19) |
| SASRec-CE's gap to [5] on Steam in the report edited, 15.3% to 13.5% | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam mean of `arms.csv` against `published_quality.csv` |
| A sentence with a number no results file gives added to the report | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the sweep of four-decimal numbers and of "N% above" or "N% below" |
| The Video_Games p of H2a in the report's summary edited, 0.21 to 0.02 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the p of the row in `tests.csv` (D095, amendment of 2026-12-20) |
| The same p in RESULTS' summary edited, 0.210 to 0.021 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the p of the row in `tests.csv` |
| The two Video_Games medians of H2a in the report swapped | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | `median_a` and `median_b` of `tests.csv` |
| BERT4Rec's truncated Steam tuning trials in the README edited, 5 of its 20 to 3 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam BERT4Rec row of `tuning_best.csv` |
| The p of BERT4Rec against SASRec-BCE in RESULTS' MovieLens-1M F1 table edited, 0.0134 to 0.0314 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the row of `tests.csv` the table row names (D095, amendment of 2026-12-20) |
| The same row's status edited, not rejected to rejected | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the status of that row |
| The gBCE p-value on Steam in RESULTS' prose edited, 0.0258 to 0.0285 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the p of the row in `tests.csv` |
| A p of the Holm table edited, 0.02584 to 0.02854 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the p of the row in `tests.csv` |
| The two comparisons named before the Steam HR@10 p-values in RESULTS swapped | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the words its sentence must name before each p |
| BERT4Rec changed to gSASRec before the MovieLens-1M minimum-effect p in the report | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the words its sentence must name before the p |
| The Video_Games p of H2a in the report written as p = 0 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | p's first nonzero digit must be among the digits shown |
| A MovieLens-1M p in RESULTS written as p = 0.0 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the same |
| The fraction of p = 1/252 = 0.0040 in RESULTS edited to 1/126 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the p of each row the sentence names |
| The one gSASRec time to target on MovieLens-1M in RESULTS edited, 63.5 s to 36.5 s | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | `times.csv` |
| The fastest SASRec-CE time on Steam in RESULTS edited, 54.6 s to 45.6 s | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | `times.csv` |
| A duration in minutes added to the report | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the sweep of durations in seconds and minutes |
| Steam's HR@10 statuses matching the primary analysis in RESULTS edited, Six to Seven | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the HR@10 and primary statuses of `tests.csv` |
| The same count in the report edited, six of eight to seven | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the HR@10 and primary statuses of `tests.csv` |
| The rejected MovieLens-1M directional comparisons in RESULTS edited, Five of the six to Four | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the F1 statuses of `tests.csv` |
| The datasets supporting H1b in RESULTS edited, 2 of 3 to 3 of 3 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | `conclusions.csv` |
| The MovieLens-1M gSASRec trials that never started in the report edited, 8 to 6 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the stop reasons of `m3-tune-ml-1m.csv` |
| The smallest Toys_and_Games epoch-time ratio in the report edited, 6.68 to 6.86 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the epoch times of `rq4-pilot-toys-and-games.csv` and `m2-pilot.csv` |
| The catalogue difference in the README's limits edited, 8% smaller to 18% | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam items row of `published_comparison.csv` (D095, amendment of 2026-12-20 on the README's other numbers) |
| The same in section 6 of the report edited, 8% to 9% | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the Steam items row of `published_comparison.csv` |
| The Steam download in the README edited, 1.33 GB to 1.03 GB | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | `sources.csv` |
| A download size added to the README | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the sweep of sizes in MB and GB |
| The host's CPUs in the README edited, 14 to 16 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the `host` column of the final batch files |
| The slow tests in the README edited, 20 to 12 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the tests that `pytest -m slow` collects |
| SASRec-CE's MovieLens-1M test NDCG@10 in RESULTS' quality table edited, 0.1913 to 0.1931 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the row of `arms.csv` (D095, amendment of 2026-12-20 on RESULTS' tables) |
| Transition's temporal-split test NDCG@10 on MovieLens-1M in RESULTS edited, 0.0739 to 0.0793 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the row of `arms.csv` |
| A row of RESULTS' quality tables removed | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | a row of `arms.csv` with no row in the tables |
| MovieLens-1M's directional power in RESULTS' power table edited, 0.005 to 0.805 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the power of `tests.csv` |
| Video_Games' pooled σ in RESULTS' power table edited, 0.00638 to 0.00683 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the seed record `seeds-video-games.json` |
| Video_Games' underpowered comparisons in RESULTS' power table edited to none | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the underpowered labels of `tests.csv` |
| The GPU hours of `m3-final-ml-1m` in RESULTS edited, 2.88 to 1.88 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the batch file |
| The final runs of `m3-final-video-games` in RESULTS edited, 65 to 56 | `tests/test_report.py::test_the_typed_numbers_follow_from_the_committed_results` | the batch file |

Added with the tests of the bootstrap's percentiles, of uniform negatives and of BERT4Rec's item bias. Each break was made once in a copy; before these tests the first passed every test, and the golden records of `tests/test_golden.py` alone caught the other two:

| Mutation | Test | Caught by |
|---|---|---|
| Bootstrap interval from the 5th to the 95th percentile | `tests/test_bootstrap.py::test_the_interval_runs_from_the_2_5th_to_the_97_5th_percentile_of_the_resamples` | the 11th and 391st of 401 resampled differences, computed again in the test |
| Uniform negatives drawn from 1 to N − 1 | `tests/test_batches.py::test_uniform_negatives_draw_every_item_from_1_to_n_alike` | item N never drawn |
| BERT4Rec scored without its item bias | `tests/test_bert4rec.py::test_scores_read_an_appended_mask_token` | h·Wᵀ + b with a bias drawn away from zero |

Added with D102. Each break was made once in a copy, and the test failed:

| Mutation | Test | Caught by |
|---|---|---|
| The closing lines of a run not printed, or its best epoch counted from 0 | `tests/test_runner.py::test_a_run_ends_with_its_score_its_best_epoch_and_why_it_stopped` | the text against `summary.json` |
| Patience that never counted left unsaid | `tests/test_runner.py::test_a_run_says_when_patience_never_counted` | the last line of a run under 1.5 times MostPop |
| A progress line after every epoch | `tests/test_runner.py::test_a_run_prints_its_progress_at_an_interval` | one line in a run of eight short epochs |
| The time left counted to the epoch cap while the start limit is nearer | `tests/test_runner.py::test_the_time_left_is_the_mean_pace_times_the_epochs_left_within_the_guard` | 80 s for four epochs of 20 s |
| Skipped rows without their reasons, bad rows counted as repeats, users lost to the 5-core miscounted | `tests/test_data.py::test_prepare_says_what_it_dropped` | numbers known from how the file is made |
| H2a of Video_Games set to supported in RESULTS' table | `tests/test_report.py::test_an_edited_verdict_fails_the_check` | `seqrec report --check`, the generated block |
| "confirmed" set to "reversed" in the README | `tests/test_report.py::test_an_edited_verdict_fails_the_check` | `seqrec report --check`, the sentence built from `conclusions.csv` |

Added with D103, in the same way:

| Mutation | Test | Caught by |
|---|---|---|
| Test item placed in the training rows | `tests/test_compare.py::test_a_test_item_among_the_training_rows_stops_the_command` | train: no evaluation targets |
| Popularity counted over all rows | `tests/test_compare.py::test_mostpop_agrees_with_an_independent_count` | MostPop counted again in the test without the package |
| Unusable rows dropped without a word, or named by record where a field spans two lines | `tests/test_compare.py::test_every_bad_row_is_counted_and_named_by_its_line` | the lines of a file made by hand |
| Ids stripped of blanks | `tests/test_compare.py::test_ids_stay_the_text_they_are` | `7` and `7 ` are two users |
| Milliseconds taken for seconds, or times without an offset in another zone | `tests/test_compare.py::test_times_in_seconds_milliseconds_and_iso_are_one_scale` | one instant in seven notations |
| The first of two possible item columns taken | `tests/test_compare.py::test_a_column_that_is_missing_or_doubtful_is_asked_for` | the message names both and the flag |
| The seed record passed over for the study's datasets | `tests/test_compare.py::test_the_studys_datasets_still_need_their_seed_record` | `SeedCountRefused` for each |
| Runs on a reader's file exported, or `results/` taken as their directory | `tests/test_compare.py::test_runs_on_ones_own_data_are_never_exported` | the refusals; the second in `test_the_studys_directory_and_changed_flags_or_rows_are_refused` |
| The file's name written into the plan | `tests/test_compare.py::test_nothing_of_the_file_is_written_outside_its_directory` | a search of every text the command writes |
| `--validation-only` reading test data | `tests/test_compare.py::test_the_command_reads_test_data_once_and_goes_on_where_it_stopped` | no `test_access.jsonl` |
| The nearest dataset taken by items, or by difference instead of ratio | `tests/test_compare.py::test_the_nearest_in_interactions_per_user_is_chosen_and_a_far_catalogue_is_said` | 60 interactions per user are nearer to 165.5 than to 12.4 as a ratio |
| A far catalogue not said | the same test | 300 and 60,000 items |
| Interactions per user printed as items | the same test | 8.6, 12.4 and 165.5 |
| `--settings all` keeping the lowest score, giving one loss's choice to all, reading test data of a run not kept, training a run of the plain command again, or taking a diverged run | `tests/test_compare.py::test_each_loss_keeps_its_own_best_settings_and_only_those_reach_test_data` | scores written into the finished runs, another best for each loss |
| A score of settings not kept shown without a word that its run stopped at a limit, or the word shown where none did | `tests/test_compare.py::test_a_score_that_did_not_decide_says_that_its_run_stopped_at_a_limit` | a summary set to stop at a limit, and set back |
| `--settings all` not named at the end of the plain command, named with `--validation-only` only, or left out of `result.md` | `tests/test_compare.py::test_the_plain_command_ends_with_the_flag_that_tries_the_other_settings` | the last lines, with and without test data |
| A run under 1.5 times MostPop's score left to the study's start limit, or one above it stopped as well | `tests/test_compare.py::test_a_run_that_stays_near_mostpop_stops_early_and_others_go_on` | the stop reason and the epochs of two runs |
| Another start limit than 80, one for gSASRec or BERT4Rec, or `--max-epochs` setting one of the two limits only | `tests/test_compare.py::test_max_epochs_sets_both_limits_and_the_study_gives_the_rest` | the limits of every arm beside the study's |
| A directory begun with another default refused or trained again | `tests/test_compare.py::test_a_directory_begun_with_another_default_goes_on_with_it` | the same command after the default changed |
| Memory checked for one of an arm's settings only | `tests/test_compare.py::test_memory_is_checked_before_training_and_names_the_flag_that_helps` | the first of three needs the most |
| "excludes 0" said of every interval | `tests/test_compare.py::test_the_first_line_says_who_is_ahead_and_whether_the_interval_excludes_0` | two arms of equal skill |
| Three seeds taken for enough | `tests/test_compare.py::test_the_table_says_what_its_seeds_can_carry` | the line under the table |
| Memory not checked before training | `tests/test_compare.py::test_memory_is_checked_before_training_and_names_the_flag_that_helps` | no run directory after the refusal |
| CSV read without `strict` | `tests/test_compare.py::test_a_quote_that_is_not_doubled_stops_the_reading` | the message with the record's line |
| A field too long for the reader called a quote, or a quote called a field too long | `tests/test_compare.py::test_a_field_too_long_for_a_csv_is_told_from_a_stray_quote` | the message with its line |
| The pipe not tried as separator | `tests/test_compare.py::test_the_separator_is_found` | one file with each of four separators |
| Another cutoff than 10 under Test HR@10 | `tests/test_compare.py::test_the_table_gives_the_cutoff_its_header_names` | ranks that fall between the cutoffs |
| Rows that span several lines not counted, or not said | `tests/test_compare.py::test_rows_joined_by_a_stray_pair_of_quotes_are_counted`, `..._are_said` | one row of three lines |
| Equal times looked up one item earlier, counted before the 5-core, said of every file, or left out of `result.md` | `tests/test_compare.py::test_users_whose_last_items_have_equal_times_are_counted` | the users counted again in the test, and a file without equal times |
| The first line without a look at the hits | `tests/test_compare.py::test_the_first_line_says_what_the_table_says_when_there_are_too_few_hits` | an arm without a hit |
| The first line ranked by the validation score | `tests/test_compare.py::test_the_first_line_says_who_is_ahead_and_whether_the_interval_excludes_0` | validation scores in another order |
| A test read that was cut refused on a reader's file | `tests/test_compare.py::test_a_stop_while_test_data_are_read_costs_the_same_command_nothing` | the same command again |
| A test read that was cut made again in the study | `tests/test_runner.py::test_a_final_run_whose_test_read_failed_is_not_read_again` | `TestRefused` |
| `log.npz` written in place | `tests/test_compare.py::test_a_stop_while_the_log_is_written_leaves_no_broken_log` | the same command again |
| Twelve digits read as milliseconds, a time after tomorrow read, or a number that begins with 0 | `tests/test_compare.py::test_a_time_in_no_known_notation_is_not_guessed`, `test_a_time_later_than_tomorrow_is_none` | calendar times of 8 to 14 digits |
| A cut, a damaged or a wrong `.gz` file, or a cut Parquet file, ends in a traceback | `tests/test_compare.py::test_a_cut_gz_file_ends_with_a_message`, `test_a_parquet_file_gives_the_rows_of_the_same_csv` | the message |
| A copy without git not told to clone | `tests/test_compare.py::test_a_copy_without_git_is_told_to_clone` | the message |
| The largest number of seeds taken for all arms | `tests/test_compare.py::test_arms_that_lost_a_seed_are_counted_as_they_are` | five seeds, one of them diverged in one arm |
| Settings or seeds said of floor arms | `tests/test_compare.py::test_floor_arms_alone_are_given_without_settings_or_seeds` | the lines under the table |
| Inputs one item short | `tests/test_compare.py::test_inputs_hold_the_longest_history_before_the_test_item` | the longest history counted in the test |
| `--since` drops a row at its first moment | `tests/test_compare.py::test_rows_before_since_are_counted_apart_from_bad_ones` | a row at midnight |

Added with D104, in the same way:

| Mutation | Test | Caught by |
|---|---|---|
| The README's answer or a time of its table edited, or taken from another arm, or its interactions per user divided by the items | `tests/test_report.py::test_the_committed_blocks_and_figure_data_follow_from_the_committed_results` | `seqrec report --check` |
| A setting of the README's table edited | `tests/test_compare.py::test_the_readme_starts_from_the_settings_the_command_uses` | the plan the command takes its settings from |
| The temporal split's sentence in the README or a share in the report edited | `tests/test_report.py::test_what_the_temporal_split_says_is_generated` | `seqrec report --check` |
| The README's sentence on the temporal split kept although one of its tests rejects | `tests/test_report.py::test_the_readmes_temporal_sentence_needs_two_tests_that_do_not_reject` | `temporal_readme` stops |

Added with D105, in `tests/test_export_model.py`. The first three also make the command keep no files (`test_the_command_keeps_no_files_with_a_fault`):

| Mutation | Test | Caught by |
|---|---|---|
| `items.ids` one row off its vectors | `test_the_files_alone_show_a_fault` | lists in raw ids, from another process without torch, against the network's |
| The encoder's positions one off | the same | the same |
| The encoder keeps the latest of a repeated item | the same | the same |
| Equal times trained in the order of the file | the same | the same, with the server's order written a second time |
| A list accepted whose items swap across a larger gap, or that names an item twice | `test_lists_may_swap_only_items_whose_scores_nearly_tie` | gaps of 0.9e-4 and 1.1e-4 |
| The last items held out, or the order of the file kept | `test_nothing_is_held_out_and_the_order_of_the_file_changes_nothing` | the 5-core counted in the test, and the same files from the rows turned round |
| `train_cutoff_ts` from the export's files alone | `test_the_cut_off_is_the_latest_time_that_the_files_or_the_comparison_read` | a comparison that read later rows |
| A stopped command goes on without the random states, or from the state of another run | `test_a_stopped_command_goes_on_and_gives_the_same_files`, `test_the_state_of_another_run_is_not_gone_on_with` | the checksums of a run that was not stopped |
| The time said before training counts one step for all, or leaves the scoring out | `tests/test_compare.py::test_the_time_of_an_epoch_counts_all_its_steps_and_the_scoring` | a clock that the test moves |

Added with D106, in `tests/test_compare.py`:

| Mutation | Test | Caught by |
|---|---|---|
| A target that is a later row of its order, an input with rows of the order asked about, short histories left out of training, or candidates outside the 5-core | `test_a_split_by_orders_with_a_fault_is_refused` | the split's own check, which rebuilds the orders from the log as tables |
| Training rows that hold the last two orders | `test_a_test_item_among_the_training_rows_stops_the_command` | train: no evaluation targets |
| The order of the file kept | `test_the_order_of_the_file_changes_nothing` | the same rows turned round |
| Another split than leave-one-out where each row has its own time | `test_with_a_time_for_each_row_the_command_is_the_studys_leave_one_out` | the study's `loo`, arrays, weights and scores |
| Questions that depend on `--core` | `test_both_cores_ask_the_same_questions` | users, targets, candidates and histories of both |

Added with D111 to D115:

| Mutation | Test | Caught by |
|---|---|---|
| BM25 without its length norm, or with the higher id of two tied neighbours | `tests/test_baselines.py::test_item_item_is_the_bm25_model_of_implicit` | the formula written out, and similarities from implicit |
| BM25 reads the last 50 items only | `tests/test_compare.py::test_bm25_reads_whole_histories` | histories of up to 70 items |
| ALS with ten times the regularization, or a round less | `tests/test_baselines.py::test_als_fits_who_bought_what` | the same rounds solved a row at a time |
| The time of all runs taken from the patience of one arm, or without the later seeds | `tests/test_compare.py::test_the_time_of_all_runs_follows_from_their_limits` | the range worked out by hand for two arms |
| The differences taken against full cross-entropy, a level result called a win, or one seed said for all | `tests/test_compare.py::test_the_first_line_says_whether_a_network_beats_the_simple_models`, `test_the_answer_comes_first_and_the_table_holds_the_runs_scores` | the first line and the table's header |
| Ids that differ by `.0` not named | `tests/test_compare.py::test_the_result_says_what_was_read_and_what_was_not` | two such ids |
| `lists` keeps the history's items, or equal times in the order of the file | `tests/test_export_model.py::test_the_lists_are_those_of_a_server_and_need_no_torch` | the lists of `serve_alone.py` |
| A simple model's lists with BM25 reading 50 items or filled up by id, with the latest of a repeated item, or without `--core` or `--since` | `tests/test_lists.py::test_a_simple_models_lists_are_those_counted_by_hand` | the four models written a second time |
| The command that `compare` prints without the comparison's flags | `tests/test_lists.py::test_the_command_that_compare_names_writes_the_lists` | the command run as printed |
| Checksums of the exported files not compared | `tests/test_lists.py::test_a_changed_or_missing_file_of_the_model_gives_no_list` | two vectors exchanged, and each file changed or gone |
| Only the latest 500 events left out, or a list from a zero user vector | `tests/test_lists.py::test_no_item_that_the_files_have_them_buying_is_listed` | customers of 600 events |
| `lists.csv` written in place | `tests/test_lists.py::test_a_stop_while_lists_are_written_leaves_the_earlier_file` | the earlier file's bytes |
| The share of known rows not judged, or judged with `--anyway` or `--model` | `tests/test_lists.py::test_the_share_of_known_rows_is_said_and_another_shop_gets_no_list` | 99 and 100 known rows beside 100 others |
| Growth called a loss, a loss called growth, repeats counted, or rows from before the file's first called missing | `tests/test_lists.py::test_export_model_tells_growth_from_purchases_that_are_gone` | purchases counted by hand in files of the same name |
| The printed line reads a Parquet file as a CSV, turns whole numbers with a gap into 7.0, or stops at a missing quantity | `tests/test_compare.py::test_the_line_that_takes_returns_out_of_a_parquet_file_runs` | the printed line run on such a file |
| Quantities below 0 not counted | `tests/test_lists.py::test_the_three_commands_warn_of_returns_and_how_to_leave_them_out` | the three commands, and the printed line run |
| Lists with items no longer for sale, or cut to ten before these are taken out | `tests/test_lists.py::test_only_items_for_sale_are_listed_and_the_lists_stay_full` | two thirds of a catalogue for sale, and the lists by hand |
| The verdict's customers counted after the 5-core | `tests/test_compare.py::test_the_first_lines_say_of_how_few_customers_the_verdict_speaks` | the customers in the file, read without the package |
| Blanks around ids kept, or a time rounded to its millisecond | `tests/test_compare.py::test_ids_stay_the_text_they_are_without_blanks_around_them`, `test_times_in_seconds_milliseconds_and_iso_are_one_scale` | what recserve's split gives |

Added with D119, in the same way. The mutation "The first line ranked by the validation score" of D103 is now the rule.

| Mutation | Test | Caught by |
|---|---|---|
| The arms, the simple ones alone or the networks alone ordered by their test scores | `tests/test_compare.py::test_the_simple_model_to_use_is_the_one_ahead_on_validation`, `test_what_is_set_against_each_other_was_ahead_on_validation` | methods that are ahead on validation and behind on test data |
| The chosen method set against the next on validation in place of the highest on the test items, or a network that wins not set against the highest simple model | `tests/test_compare.py::test_what_is_set_against_each_other_was_ahead_on_validation` | the other method named in the sentence |
| "does not separate" said of every interval, or of none | `tests/test_compare.py::test_the_losses_are_compared_with_each_other` | two arms of equal skill, and two that never tie |
| `export-model` taking the arm ahead on test data | `tests/test_export_model.py::test_the_arm_exported_is_the_one_ahead_on_validation` | an arm that is first on validation and last on test data |

Added with D121 to D123. Each fault was planted alone in a copy of the repository, and the test named failed.

| Mutation | Test | Caught by |
|---|---|---|
| Every setting of BM25 and ALS reads test data, or the one with the lowest validation score is kept | `tests/test_lists.py::test_lists_take_the_setting_that_compare_kept` | the runs' own files, on four small shops that keep both settings |
| `lists` chooses with models that saw the validation order, or `compare` names another setting than it kept | the same | the setting and the score that the two commands say |
| `lists` fits the first setting whatever it says | `tests/test_lists.py::test_a_simple_models_lists_are_those_counted_by_hand` | the model written a second time, with the setting that `lists` says |
| BM25 keeps 20 neighbours where all are asked for | the same | the same |
| Of equal settings the last is kept | `tests/test_lists.py::test_of_equal_settings_both_commands_take_the_first` | three settings with K1 0, which leaves B without a part |
| A setting taken without a choice, and this not said | `tests/test_lists.py::test_where_nothing_can_be_chosen_the_first_setting_is_taken_and_said` | customers with one order each |
| Two settings share a run | `tests/test_compare.py::test_the_whole_comparison_goes_on_from_the_simple_models` | the plan refuses two runs of one name |
| K1 without a part | `tests/test_baselines.py::test_item_item_is_the_bm25_model_of_implicit` | the formula written out, and similarities from implicit, for three settings |
| Alpha left out of a step of the fit, or of the fit of a customer | `tests/test_baselines.py::test_als_fits_who_bought_what` | ridge regressions with weights, a row at a time |
| Purchases that are gathered in parts and lose a part | `tests/test_baselines.py::test_als_gives_the_same_whatever_is_gathered_at_a_time` | parts of 7 against one part |
| The memory of BM25's table counted once and not twice, for a thousand items only, or as that of the scores alone | `tests/test_compare.py::test_the_memory_named_for_a_simple_model_covers_its_fit` | the peak that tracemalloc sees |
| BM25 held against the memory of the GPU | `tests/test_compare.py::test_a_table_of_bm25_that_does_not_fit_stops_the_comparison` | a GPU without free memory |
| The minutes of a simple model without its fit, or a clock that starts after it | `tests/test_compare.py::test_the_minutes_of_a_simple_model_hold_its_fit` | a fit that sleeps, and times written by hand |
| One customer whose item bears a choice out or speaks against it | `tests/test_compare.py::test_the_simple_model_to_use_is_the_one_ahead_on_validation` | ranks of one user |
| A setting with a misspelt name that the model passes over | `tests/test_baselines.py::test_a_setting_that_a_model_does_not_know_is_refused` | a wrong name for each kind of model |

Added with D125 to D128, in the same way.

| Mutation | Test | Caught by |
|---|---|---|
| No plan is free | `tests/test_runner.py::test_a_free_plan_goes_from_the_command_line_to_its_table` | a plan of one's own, from `run` to `bootstrap` |
| A name of the study in capital letters taken for a free one | `tests/test_runner.py::test_the_same_plan_under_a_name_of_the_study_keeps_the_studys_checks` | the refusals under such a name |
| A batch of the study that the list of names does not hold | `tests/test_runner.py::test_every_batch_of_the_study_has_a_name_of_the_study` | the committed plans and exports |
| A free run that loses its label when it is moved under a name of the study | `tests/test_runner.py::test_a_free_run_moved_under_a_name_of_the_study_still_says_that_it_is_free` | the exported row |
| `analyze` takes a free plan | the same | the refusal |
| Test reads of a free plan not counted for the study's limit | `tests/test_runner.py::test_free_reads_count_toward_the_studys_anchor_limit` | the study's read after them |
| The study's reads of a run of the same name stop a free plan | `tests/test_runner.py::test_a_free_plan_goes_from_the_command_line_to_its_table` | `results/` as a clone has it |
| A test read that was cut stops a free plan for good | `tests/test_runner.py::test_a_free_plan_reads_again_after_a_read_that_was_cut` | the second read |
| The pairs of a free plan with the lower arm first | `tests/test_runner.py::test_a_free_plan_goes_from_the_command_line_to_its_table` | the table |
| Weights of EASE divided by the row's entry of the diagonal, or the inverse left out | `tests/test_baselines.py::test_ease_regresses_each_item_on_the_others` | one ridge regression for each item, in fp64 |
| EASE reads a customer's last 50 items | `tests/test_compare.py::test_bm25_and_ease_read_a_whole_history_and_the_others_its_last_50` | histories of more than 50 items |
| A second copy of the matrix, NumPy's or PyTorch's | `tests/test_compare.py::test_the_memory_named_for_a_simple_model_covers_its_fit` | the peak that tracemalloc sees, and the profiler of PyTorch |
| Both settings of EASE held at once | `tests/test_compare.py::test_the_choice_of_a_setting_holds_one_matrix_of_ease_at_a_time` | the models still alive |
| The matrix of EASE not counted, or EASE kept where it does not fit | `tests/test_compare.py::test_ease_is_left_out_at_300_000_items_and_the_others_go_on` | a catalogue of 300,000 items |
| `lists` without the check of memory | `tests/test_lists.py::test_lists_of_ease_stop_at_300_000_items_with_the_reason` | the same |
| Rows from after the date learned from | `tests/test_date_cut.py::test_nothing_from_after_the_date_is_learned_from` | a shop counted by hand |
| Another choice called "changed" whatever the interval, or "cannot tell" where it is clearly the worse | `tests/test_date_cut.py::test_another_choice_counts_as_changed_only_where_the_later_test_items_separate_the_two` | ranks written by hand |

Added with D130 and D131, in the same way.

| Mutation | Test | Caught by |
|---|---|---|
| The limit read from the process's own control group alone, from cgroup v1 or from v2 not at all, the file cache counted as taken, or its part in use (`active_file`) as free | `tests/test_compare.py::test_the_memory_left_is_what_the_tightest_control_group_leaves` | groups written by hand |
| The limits of the control groups not used | `tests/test_compare.py::test_the_free_memory_is_no_more_than_the_control_groups_leave` | two limits below what the system has |
| One scored setting of EASE taken for both | `tests/test_compare.py::test_ease_with_one_of_its_settings_scored_still_takes_the_memory` | one of the two scores gone |
| Test scores of a setting that is not the one ahead taken for the arm's | `tests/test_compare.py::test_an_arm_is_not_done_before_the_setting_ahead_has_its_test_scores` | two settings, of which the other was tested |
| Scores of EASE that are there left out of the result, or a stop where no fit is left | `tests/test_compare.py::test_scores_of_ease_that_are_there_are_listed_where_its_matrix_does_not_fit` | the same directory with less memory |
| Other settings of EASE, or the two in the other order | `tests/test_compare.py::test_the_settings_of_ease_are_those_that_its_grid_gives` | the committed grid |
| Two tags of an arm in one row of a free plan's table, or a run without test scores passed over | `tests/test_runner.py::test_the_table_of_a_free_plan_keeps_tags_apart_and_wants_every_run_tested` | two tags, of which one is tested later |
| `tuning_best.csv` without the label of a free plan | `tests/test_tune.py::test_trials_are_tagged_tuning_runs_with_sealed_test_data` | the exported table |
| A final plan of the study made of a free plan's tuning | `tests/test_final_plan.py::test_a_study_that_is_missing_or_free_or_has_no_best_trial_stops_the_plan` | the refusal |
