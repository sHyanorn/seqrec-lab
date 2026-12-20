# seqrec-lab

A pre-registered study of Transformer sequential recommenders, SASRec, BERT4Rec and gSASRec, on one consumer GPU rented by the hour: do published quality gaps hold under equal tuning and several seeds, and what do training objectives cost?

Its methods were registered at commit 569676f, before any model code: equal tuning budgets, full-ranking evaluation, five to ten seeds per neural arm, and logged test reads. In the leave-one-out analysis of MovieLens-1M, Video_Games and Steam:

- **Full cross-entropy beats BCE with one negative by 26.5% to 39.7%** for SASRec (relative differences of mean log NDCG@10); registered minimum-effect tests find BCE worse by more than 2% on all three datasets.
- **SASRec with full cross-entropy ranks above BERT4Rec and gSASRec in NDCG@10 on all three**, by registered directional tests, 2.9% to 22.8% above BERT4Rec. On MovieLens-1M these comparisons are labelled underpowered, and its test targets had been read for anchor checks before the final runs.
- **On Steam, both published gaps over BERT4Rec reverse.** SASRec-CE scores 2.9% above BERT4Rec, against the order [[5]](docs/SPEC.md#12-references) reports, and gSASRec scores 1.5% above BERT4Rec, where [[4]](docs/SPEC.md#12-references) has it 1.5% below. gSASRec's estimate, like [4]'s gap, is under the study's 2% smallest effect of interest, but its equivalence test does not reject. On MovieLens-1M, with the same labels, the published gaps of SASRec-CE and gSASRec over BERT4Rec are confirmed.

<!-- BEGIN generated:temporal-readme -->
On the temporal split, a secondary analysis, SASRec-CE and gSASRec against BERT4Rec on Steam are -1.7% (-4.6% to +1.2%) and -1.9% (-3.8% to +0.1%), so neither is separated from BERT4Rec. On that split, 1.2% of the test targets on MovieLens-1M, 48.2% on Video_Games and 13.3% on Steam are outside the vocabulary of the training period and count as misses ([report](docs/REPORT.md#7-robustness)).
<!-- END generated:temporal-readme -->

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

Write-up: [Paper, PDF, not peer-reviewed](paper/training-objectives.pdf) ([details](paper/README.md)).

## Results

Confirmatory results, from [docs/RESULTS.md](docs/RESULTS.md); the [report](docs/REPORT.md) adds figures, the published values and the limits. Every row but the first is the leave-one-out analysis. Differences are in mean log NDCG@10, shown as relative differences with descriptive 95% Welch intervals. The smallest effect of interest (SESOI) is a 2% relative difference.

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

- On MovieLens-1M the published gap of BERT4Rec over SASRec-BCE is inconclusive: neither its directional nor its equivalence test is rejected.
- On Steam the published gap of BERT4Rec over SASRec-BCE is confirmed.
- H2a is decided on one kind of host, a Ryzen 9 7950X with 14 CPUs.
- Holm's correction keeps the registered family sizes, and the tests of the dropped MovieLens-20M count as not rejected. This decides H1b and the gap of BERT4Rec over SASRec-BCE on MovieLens-1M.

<!-- BEGIN generated:rq4-readme -->
**RQ4, exploratory**. On the item vectors of the 84 leave-one-out final runs of the SASRec-backbone arms, mean recall@10 at the primary points is 0.039 to 0.980 with HNSW and 0.731 to 0.979 with IVF-Flat. The hypothesis that it differs across objectives by more than 0.02 holds in all six readings, one per dataset and index, between tuned configurations ([report](docs/REPORT.md#8-rq4-approximate-search-on-the-item-vectors)). The lowest is gSASRec's on Steam; in a post hoc check, its five runs there reach 0.906 to 0.934 at the same HNSW point after the standard reduction of inner-product search to nearest-neighbour search ([report](docs/REPORT.md#post-hoc-check-of-gsasrecs-recall)).
<!-- END generated:rq4-readme -->

## How it works

M3, the RQ1 and RQ2 runs and their confirmatory analysis, is done. For M4, RQ3 efficiency, the harness code and its decisions D071 to D079 are committed, and its timing sessions and the strict-fp32 quality runs of H3c were not run (D094, [tasks](docs/TASKS.md)). The [methods](docs/METHODS.md) were registered at commit 569676f, before any model code; section 9.4 was added in 50f0df7, and deviations are recorded in the [decisions](docs/DECISIONS.md) and listed in the [report](docs/REPORT.md#3-deviations-from-the-registration). The arms are `sasrec-bce`, `sasrec-ce`, `sasrec-ss`, `gsasrec` and `bert4rec`, with `mostpop` and `transition` as floor baselines, tuned with equal budgets and evaluated by full ranking. Two further arms, `hstu` and `esasrec`, are registered for RQ5 ([registration](docs/RQ5-NEW-ARMS.md), D087, D089) and ran on real data only in its timing pilot, after which RQ5 was ended with no comparison because its projected cost exceeded the cap (D089). Test data are read only by `seqrec test`, through a logged reader: once per final run, and, before M3, twice for each of four arms on MovieLens-1M for the anchor checks of METHODS 11.5 (D032, D048). `export` recounts the reads, lists any count that breaks the protocol (METHODS 11.6) and then exits with status 1.

GPU runs happen on a rented machine through the manual `batch` workflow (D045, D046, D047). `scripts/cloud/` holds the machine's setup and `configs/cloud/pod.json` the request a batch's machine is created from. Exports of the volume in use go to `results/runs/`. Those of the first volume, the M2 runs on the rented machine and all of M3, are in `results/volume-g2f1edjgjj/` (D045), and those of the laptop used up to the M2 pilot are in `results/laptop/`. The [specification](docs/SPEC.md) and [tasks](docs/TASKS.md) give the scope and progress.

## Run it

Requires [uv](https://docs.astral.sh/uv/). It runs on Python 3.12, 3.13 and 3.14, which CI tests on Linux; uv picks 3.12, the version of the recorded runs, unless given `--python`. Linux locks two torch builds, so the sync names one; Windows has only the CUDA build, and macOS the CPU and MPS build from PyPI:

```
uv sync --locked                  # Windows, or macOS 15 or later on Apple silicon (PyTorch has no wheels for Intel Macs)
uv sync --locked --extra cu132    # Linux with an NVIDIA GPU
uv sync --locked --extra cpu      # Linux without a GPU; CI adds --group crosscheck
uv run --no-sync pytest -q -m "not slow"   # quick tests: all but the 20 marked slow, about 3 minutes on CI's runner
uv run --no-sync pytest -q        # all tests, about 7 minutes on CI's runner and over 30 on a busy 4-CPU machine
uv run python scripts/check_env.py   # on the GPU machine; --quick runs tiny shapes, also on CPU
uv run seqrec data prepare --datasets ml-1m   # MovieLens-1M only, a 5.9 MB download: try this first
uv run seqrec data prepare        # the three datasets of the analysis: 5.9 MB, 115 MB (Video_Games) and 1.33 GB (Steam)
```

The environment report goes to `results/env/`; git ignores the reports of `--quick`. `data prepare` downloads, preprocesses and summarises each dataset it is given; MovieLens-20M (199 MB, D070) and Toys_and_Games (387 MB, D085) are prepared only when named. Raw and processed data go to `data/` (not committed), and aggregate statistics to `results/data/`. Every raw file is checked against a pinned SHA-256. If Python cannot verify a server's certificate chain (seen with files.grouplens.org on Windows), the download retries with `curl`; failing that, the error message gives the manual download command. Save the file into `data/raw/<dataset>/` and rerun with `--datasets <dataset>`.

The published numbers can be checked after the sync, on a CPU and without the datasets. They need no torch, so on Linux `uv sync --locked` without an extra is enough (416 MB against 1.3 GB with `--extra cpu`):

```
uv run seqrec analyze results/volume-g2f1edjgjj/m3-tune-ml-1m.csv results/volume-g2f1edjgjj/m3-final-ml-1m.csv results/volume-g2f1edjgjj/m3-tune-video-games.csv results/volume-g2f1edjgjj/m3-final-video-games.csv results/volume-g2f1edjgjj/m3-tune-steam.csv results/volume-g2f1edjgjj/m3-final-steam.csv --out-dir results/analysis
uv run seqrec report --check
```

`analyze` rebuilds the tests and summaries in `results/analysis/` from the committed per-run CSVs. On Linux they match the committed ones byte for byte, so an empty `git status` afterwards shows that the committed ones come from those runs. On a Mac they match to about the last of 16 significant digits, so `git status` lists those files and `report --check` is the check. `report --check` exits with status 1 if a table of this README or the [report](docs/REPORT.md) differs from what those summaries give, or a number of a figure data file differs by more than a relative 1e-12. Each takes under ten seconds on a laptop CPU.

```
uv run seqrec run configs/plans/<plan>.toml    # train; resumable, finished runs are skipped
uv run seqrec test configs/plans/<plan>.toml   # read test data once per run, after all are trained
uv run seqrec tune configs/plans/<plan>.toml   # Optuna studies; resumable
uv run seqrec export                           # aggregate to results/runs/
uv run seqrec seeds results/runs/<batch>.csv   # seed count from pilot validation scores
uv run seqrec anchors results/volume-g2f1edjgjj/m2-anchor.csv  # anchors against their bands (D032)
uv run seqrec budget results/volume-g2f1edjgjj/m2-pilot.csv   # GPU-hour projection (D034)
```

`seeds`, `budget` and `anchors --pilot` accept several exports; runs in a later file replace earlier runs with the same tag, dataset, split, shuffle and arm (D035). If training raises, the run is retried once; if the GPU stops responding, the command exits with status 1 and rerunning it continues (D031).

## Limits

- MovieLens-20M was dropped for cost before any tuning trial or final run on it (D070): RQ1 and RQ2 rest on three datasets, and H1a on MovieLens-1M alone.
- Before the final runs, the anchor reads of METHODS 11.5 read the MovieLens-1M test targets twice for each of SASRec-CE, SASRec-BCE, BERT4Rec and gSASRec (D032).
- On Steam, BERT4Rec's test NDCG@10 of 0.0718 lies between two published values, 0.0662 and 0.0746, and 5 of its 20 tuning trials were truncated; a BERT4Rec at the higher value would rank above SASRec-CE and gSASRec there, as published ([report](docs/REPORT.md#9-limits)).
- The Steam reversal of [5]'s order comes mostly from SASRec-CE, which scores 15.3% above [5]'s value on a catalogue 8% smaller than [5]'s ([report](docs/REPORT.md#6-published-figures)).
- Resampling seeds with replacement, with five to ten seeds per arm, understates the variation between runs (D056).
- On small configurations, time to target mostly measures launch overhead (D048).
- Peak memory and step time of plain against chunked cross-entropy are not reported (D094).

## Data and licence

No dataset is redistributed; each keeps its own terms of use (see [SPEC section 5](docs/SPEC.md#5-datasets)). Code: MIT.
