# Rerunning the study

For whoever reruns the study or changes its code. The [README](../README.md) has the answer, the settings and the command for one's own data.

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

## Check one claim

To test a claim of the study, or one of your own, write a plan with a batch name of your own. Then the seeds and the number of test reads are yours to choose. This plan asks whether SASRec with full cross-entropy beats SASRec with BCE and one negative on MovieLens-1M, two arms with three seeds each. On Linux without a GPU, from nothing to the table:

```
git clone "https://github.com/sHyanorn/seqrec-lab"
cd seqrec-lab
uv sync --locked --extra cpu
uv run seqrec data prepare --datasets ml-1m
mkdir -p own
cat > own/ce-bce.toml <<'END'
batch = "ce-bce"

[defaults]
dataset = "ml-1m"
split = "loo"
phase = "final"
seeds = [1, 2, 3]
max_epochs = 100
patience = 10
params = { lr = 0.001, dim = 64, blocks = 2, heads = 1, dropout = 0.1, weight_decay = 0.0, shared_output = true }

[[runs]]
arm = "sasrec-ce"

[[runs]]
arm = "sasrec-bce"
END
uv run seqrec run own/ce-bce.toml
uv run seqrec test own/ce-bce.toml
uv run seqrec bootstrap runs/ce-bce --out own/ce-bce.csv
```

The table of our own run of these lines ([record](../results/rerun)), without the columns that name the plan and the split:

```
a          b           seeds_a  seeds_b  users  test_ndcg@10_a  test_ndcg@10_b  a over b (95% interval)
sasrec-ce  sasrec-bce  3        3        6040   0.1762          0.1312          +34.3% (+28.1% to +40.9%)
```

On an updated Ubuntu `data prepare` stops at the certificate of files.grouplens.org. Since 30 November 2026 Ubuntu does not trust the root that it ends in. Leave the check of certificates on, and get the file another way: with a browser, or as the copy below. Put it at this path and run the `data prepare` line again, which compares it with the study's SHA-256:

```
curl -L --fail -o data/raw/ml-1m/ml-1m.zip "https://huggingface.co/datasets/Recommenders/MovieLens/resolve/main/ml-1m.zip"
```

- **Time.** The six runs took 2.4 hours of training on four 2.3 GHz cores, two of them partly beside other work. On an RTX 4090 one run of each arm with these settings took about 20 seconds (`gpu_hours` in `results/volume-g2f1edjgjj/m2-anchor.csv`). There use `--extra cu132` in place of `--extra cpu`.
- **Settings.** They are those of the study's anchor runs (`configs/plans/m2-anchor.toml`), a small model for both losses. The study's own settings for this dataset are in `configs/plans/m3-final-ml-1m.toml` and are for a GPU: 256 dimensions and three blocks for full cross-entropy.
- **A plan of your own.** Every arm of the study can stand in it, on its datasets and both splits, `loo` and `gts`. Two settings of one arm are two arms if each `[[runs]]` has a `tag`. After a stop the same command goes on.
- **What is the study's.** A batch whose name begins with `m2-`, `m3-`, `rq3-`, `rq4-` or `rq5-` is held to the study's seeds and test reads. Under any other name a plan is free, and its test files, tables and exports say so ([D125](DECISIONS.md)).

## Set up

It runs on Python 3.12, 3.13 and 3.14, which CI tests on Linux; [uv](https://docs.astral.sh/uv/) picks 3.12, the version of the recorded runs, unless given `--python`. Linux locks two torch builds, so the sync names one; Windows has only the CUDA build, and macOS the CPU and MPS build from PyPI:

```
uv sync --locked                  # Windows, or macOS 15 or later on Apple silicon (PyTorch has no wheels for Intel Macs)
uv sync --locked --extra cu132    # Linux with an NVIDIA GPU
uv sync --locked --extra cpu      # Linux without a GPU; CI adds --group crosscheck
uv run --no-sync pytest -q -m "not slow"   # quick tests: all but the 20 marked slow, about 3 minutes on CI's runner
uv run --no-sync pytest -q        # all tests, about 7 minutes on CI's runner and over 30 on a busy 4-CPU machine
uv run python scripts/check_env.py   # on the GPU machine; --quick runs tiny shapes, also on CPU
```

The environment report goes to `results/env/`; git ignores the reports of `--quick`.

## Datasets

```
uv run seqrec data prepare --datasets ml-1m   # MovieLens-1M only, a 5.9 MB download: try this first
uv run seqrec data prepare        # the three datasets of the analysis: 5.9 MB, 115 MB (Video_Games) and 1.33 GB (Steam)
```

`data prepare` downloads, preprocesses and summarises each dataset it is given, and prints the rows it read, those it dropped and why, and what the 5-core takes. MovieLens-20M (199 MB, D070) and Toys_and_Games (387 MB, D085) are prepared only when named. Raw and processed data go to `data/` (not committed), and aggregate statistics to `results/data/`. Every raw file is checked against a pinned SHA-256. If Python cannot verify a server's certificate chain (seen with files.grouplens.org on Windows), the download retries with `curl`; failing that, the error message gives the manual download command. Save the file into `data/raw/<dataset>/` and rerun with `--datasets <dataset>`.

## Training and analysis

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

Test data are read only through a logged reader. In the study that is by `seqrec test`, once per final run, and, before M3, twice for each of four arms on MovieLens-1M for the anchor checks of METHODS 11.5 (D032, D048). `export` recounts the reads, lists any count that breaks the protocol (METHODS 11.6) and then exits with status 1. `seqrec compare` reads a reader's own file through the same reader, once per run (D103).

On a Mac `analyze` matches the committed tables to about the last of 16 significant digits, so `git status` lists those files and `report --check` is the check. It exits with status 1 if a generated block of the README, the [report](REPORT.md) or [RESULTS](RESULTS.md), or a sentence of theirs listed in `verdict_sentences`, differs from what the summaries give, or a number of a figure data file differs by more than a relative 1e-12.

## The rented machine

GPU runs happen on a rented machine through the manual `batch` workflow (D045, D046, D047). `scripts/cloud/` holds the machine's setup and `configs/cloud/pod.json` the request a batch's machine is created from. Exports of the volume in use go to `results/runs/`. Those of the first volume, the M2 runs on the rented machine and all of M3, are in `results/volume-g2f1edjgjj/` (D045), and those of the laptop used up to the M2 pilot are in `results/laptop/`.

## What was registered and what ran

The [methods](METHODS.md) were registered at commit 569676f, before any model code; section 9.4 was added in 50f0df7. Deviations are recorded in the [decisions](DECISIONS.md) and listed in the [report](REPORT.md#3-deviations-from-the-registration). The arms are `sasrec-bce`, `sasrec-ce`, `sasrec-ss`, `gsasrec` and `bert4rec`, with `mostpop` and `transition` as floor baselines.

M3, the RQ1 and RQ2 runs and their confirmatory analysis, is done. For M4, RQ3 efficiency, the harness code and its decisions D071 to D079 are committed, and its timing sessions and the strict-fp32 quality runs of H3c were not run (D094, [tasks](TASKS.md)). Two further arms, `hstu` and `esasrec`, are registered for RQ5 ([registration](RQ5-NEW-ARMS.md), D087, D089) and ran on real data only in its timing pilot, after which RQ5 was ended with no comparison because its projected cost exceeded the cap (D089). The [specification](SPEC.md) and [tasks](TASKS.md) give the scope and progress.
