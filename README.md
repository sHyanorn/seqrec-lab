# seqrec-lab

A pre-registered study of Transformer sequential recommenders, SASRec, BERT4Rec and gSASRec, on one consumer GPU rented by the hour: do published quality gaps hold under equal tuning and several seeds, and what do training objectives cost?

Its methods were registered at commit 569676f, before any model code: equal tuning budgets, full-ranking evaluation, five to ten seeds per neural arm, and logged test reads. In the leave-one-out analysis of MovieLens-1M, Video_Games and Steam:

- **Full cross-entropy beats BCE with one negative by 26.5% to 39.7%** for SASRec (relative differences of mean log NDCG@10); registered minimum-effect tests find BCE worse by more than 2% on all three datasets.
- **SASRec with full cross-entropy ranks above BERT4Rec and gSASRec in NDCG@10 on all three**, by registered directional tests, 2.9% to 22.8% above BERT4Rec. On MovieLens-1M these comparisons are labelled underpowered, and its test targets had been read for anchor checks before the final runs.
- **Two published gaps reverse on Steam:** SASRec-CE and gSASRec both score above BERT4Rec, where the published sign has BERT4Rec ahead. On MovieLens-1M, with the same labels, the published gaps of SASRec-CE and gSASRec over BERT4Rec are confirmed.

```mermaid
flowchart LR
    reg["methods registered<br>569676f"]
    data["datasets<br>SHA-256 checked"]
    tune["tuning<br>equal budget per arm"]
    final["final runs<br>5 to 10 seeds per neural arm<br>rented GPU"]
    test["test read<br>logged reader"]
    stats["registered tests<br>Holm's correction"]
    reg --> tune
    data --> tune --> final --> test --> stats
```

## Results

Confirmatory results of milestone M3, from [docs/RESULTS.md](docs/RESULTS.md); the [report](docs/REPORT.md) adds figures, the published values and the limits. Every row but the first is the leave-one-out analysis. Differences are in mean log NDCG@10, shown as relative differences with descriptive 95% Welch intervals. The smallest effect of interest (SESOI) is a 2% relative difference.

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

- On MovieLens-1M, every RQ1 conclusion carries the note that its test targets were read for anchor checks, and every directional and equivalence comparison is labelled underpowered.
- On MovieLens-1M the published gaps of SASRec-CE over BERT4Rec and of gSASRec over BERT4Rec are confirmed; the gap of BERT4Rec over SASRec-BCE is inconclusive: neither its directional nor its equivalence test is rejected.
- On Steam the published gap of BERT4Rec over SASRec-BCE is confirmed. The published gaps of gSASRec and of SASRec-CE against BERT4Rec are reversed: both are above BERT4Rec, where the published sign has BERT4Rec ahead.
- H2a is decided on one kind of host, a Ryzen 9 7950X with 14 CPUs.
- Holm's correction keeps the registered family sizes, and the tests of the dropped MovieLens-20M count as not rejected (D070). This decides H1b and the gap of BERT4Rec over SASRec-BCE on MovieLens-1M.

<!-- BEGIN generated:rq4-readme -->
**RQ4** (D083, D084). On the item vectors of the 84 leave-one-out final runs of the four SASRec-backbone arms, HNSW at efSearch 16 finds 0.039 (gSASRec on Steam) to 0.980 (SASRec-CE on MovieLens-1M) of the exact top 10 (recall@10, arm means), and IVF-Flat at its primary nprobe 0.731 (gSASRec on Steam) to 0.979 (SASRec-SS on Video_Games). Validation NDCG@10 changes by -0.0650 to -0.0001 with HNSW and -0.0330 to +0.0001 with IVF-Flat. The exploratory hypothesis that recall@10 differs across objectives by more than 0.02 holds for HNSW and IVF-Flat on all three datasets. A post hoc check found no build or search error behind gSASRec's low HNSW recall; with item norms equalised by one added coordinate, HNSW finds 0.937 on Video_Games and 0.934 on Steam of its exact top 10. The large-catalogue part on Toys_and_Games is registered (D085) and has not run; details in the [report](docs/REPORT.md#8-rq4-approximate-search-on-the-item-vectors).
<!-- END generated:rq4-readme -->

## How it works

M3, the RQ1 and RQ2 runs and their confirmatory analysis, is done. For M4, RQ3 efficiency, the harness code and its decisions D071 to D079 are committed, and its timing sessions and the strict-fp32 quality runs of H3c are still to run ([tasks](docs/TASKS.md)). The [methods](docs/METHODS.md) were registered at commit 569676f, before any model code; section 9.4 was added in 50f0df7, and deviations are recorded in the [decisions](docs/DECISIONS.md). The arms are `sasrec-bce`, `sasrec-ce`, `sasrec-ss`, `gsasrec` and `bert4rec`, with `mostpop` and `transition` as floor baselines, tuned with equal budgets and evaluated by full ranking. Test data are read only by `seqrec test`, through a logged reader: once per final run, and, before M3, twice for each of four arms on MovieLens-1M for the anchor checks of METHODS 11.5 (D032, D048). `export` recounts the reads, lists any count that breaks the protocol (METHODS 11.6) and then exits with status 1.

GPU runs happen on a rented machine through the manual `batch` workflow (D045, D046, D047). `scripts/cloud/` holds the machine's setup and `configs/cloud/pod.json` the request a batch's machine is created from. Exports are in `results/runs/`; those of the laptop used up to the M2 pilot are in `results/laptop/`. The [specification](docs/SPEC.md) and [tasks](docs/TASKS.md) give the scope and progress.

## Run it

Requires [uv](https://docs.astral.sh/uv/). Linux locks two torch builds, so the sync names one; Windows has only the CUDA build:

```
uv sync --locked                  # Windows
uv sync --locked --extra cu132    # Linux with an NVIDIA GPU
uv sync --locked --extra cpu      # Linux without a GPU; as CI runs it
uv run --no-sync pytest -q        # tests
uv run python scripts/check_env.py   # on the GPU machine; --quick runs tiny shapes, also on CPU
uv run seqrec data prepare        # download, preprocess and summarise all four datasets
```

The environment report goes to `results/env/`. Raw and processed data go to `data/` (not committed), and aggregate statistics to `results/data/`. Every raw file is checked against a pinned SHA-256. If Python cannot verify a server's certificate chain (seen with files.grouplens.org on Windows), the download retries with `curl`; failing that, the error message gives the manual download command. Save the file into `data/raw/<dataset>/` and rerun with `--datasets <dataset>`.

```
uv run seqrec run configs/plans/<plan>.toml    # train; resumable, finished runs are skipped
uv run seqrec test configs/plans/<plan>.toml   # read test data once per run, after all are trained
uv run seqrec tune configs/plans/<plan>.toml   # Optuna studies; resumable
uv run seqrec export                           # aggregate to results/runs/
uv run seqrec seeds results/runs/<batch>.csv   # seed count from pilot validation scores
uv run seqrec anchors results/runs/m2-anchor.csv  # anchors against their bands (D032)
uv run seqrec budget results/runs/m2-pilot.csv   # GPU-hour projection (D034)
```

`seeds`, `budget` and `anchors --pilot` accept several exports; runs in a later file replace earlier runs with the same tag, dataset, split, shuffle and arm (D035). If training raises, the run is retried once; if the GPU stops responding, the command exits with status 1 and rerunning it continues (D031).

## Limits

- MovieLens-20M was dropped for cost before any tuning trial or final run on it (D070): RQ1 and RQ2 rest on three datasets, and H1a on MovieLens-1M alone.
- Before the final runs, the anchor reads of METHODS 11.5 read the MovieLens-1M test targets twice for each of SASRec-CE, SASRec-BCE, BERT4Rec and gSASRec (D032).
- On Steam, BERT4Rec's test NDCG@10 of 0.0718 lies between two published values, 0.0662 and 0.0746, and 5 of its 20 tuning trials were truncated; a BERT4Rec at the higher value would rank above SASRec-CE and gSASRec there, as published ([report](docs/REPORT.md#9-limits)).
- Resampling seeds with replacement, with five to ten seeds per arm, understates the variation between runs (D056).
- On small configurations, time to target mostly measures launch overhead (D048).
- Peak memory and step time of plain against chunked cross-entropy are not reported yet.

## Data and licence

No dataset is redistributed; each keeps its own terms of use (see [SPEC section 5](docs/SPEC.md#5-datasets)). Code: MIT.
