"""Datasets used in the study (SPEC section 5, METHODS section 1)."""

from __future__ import annotations

from dataclasses import dataclass

from seqrec.analysis.families import DROPPED


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    url: str
    filename: str
    max_len: int  # model input length L (METHODS 2.7)
    sha256: str | None = None  # pinned; values match results/data/sources.csv
    # RQ4's large catalogue (D085, docs/RQ4-LARGE.md): leave-one-out only, arms A1 to A4 with
    # the fixed seeds 1 to 5, outside every RQ1 and RQ2 family; prepared only when named.
    extension: bool = False
    time_unit: str = "s"  # of the source's timestamps: "s", "d" (days) or "ms" (D088)


DATASETS: dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (
        DatasetSpec(
            "ml-1m",
            "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            "ml-1m.zip",
            200,
            "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
        ),
        DatasetSpec(
            "ml-20m",
            "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
            "ml-20m.zip",
            200,
            "96f243c338a8665f6bcc89c53edf6ee39162a846940de6b7c8c48aeada765ff3",
        ),
        DatasetSpec(
            "steam",
            "https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_reviews.json.gz",
            "steam_reviews.json.gz",
            50,
            "2a2166b28961889276b167780ca9fa3361022f9ea6fefcf51d34957395266316",
            time_unit="d",
        ),
        DatasetSpec(
            "video-games",
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/"
            "rating_only/Video_Games.csv.gz",
            "Video_Games.csv.gz",
            50,
            "30692f9806e33a7b5d8b599b73d7ca33dbfefb0abdfc1578052a101f2e64b3cd",
            time_unit="ms",
        ),
        DatasetSpec(
            "toys-and-games",
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/"
            "rating_only/Toys_and_Games.csv.gz",
            "Toys_and_Games.csv.gz",
            50,
            # The source states no checksum: recorded at the first download, pinned in D086.
            "170fc8a18797c6091cf1b07bb3d97c13c94bfa030cf76c430bb8cac0dfb47a9f",
            extension=True,
            time_unit="ms",
        ),
    )
}
# The file a reader gives to `seqrec compare` (D103). It is no dataset of the study: DATASETS,
# which the study's commands offer and report, leaves it out, and SPECS is what a run may name.
OWN = "own"
SPECS = DATASETS | {OWN: DatasetSpec(OWN, "", "", max_len=50, time_unit="ms")}
# The splits of such a file by whole orders, with the k of the k-core that is trained on (D106).
OWN_SPLITS = {"orders5": 5, "orders2": 2}
# Prepared by `seqrec data prepare` unless datasets are named: those the analysis uses, without
# MovieLens-20M, dropped from the study (D070, D097).
CORE_DATASETS = tuple(
    name for name, spec in DATASETS.items() if not spec.extension and name not in DROPPED
)
EXTENSION = tuple(name for name, spec in DATASETS.items() if spec.extension)
EXTENSION_ARMS = ("sasrec-bce", "sasrec-ce", "sasrec-ss", "gsasrec")  # A1 to A4 (D085)
EXTENSION_SEEDS = (1, 2, 3, 4, 5)
EXTENSION_TRIALS = 10
# Runpod charges of the part in USD: the owner's approval until he raises it, and section 7's
# worst case, above which no cap is accepted (D085 amendment of 2026-12-18).
EXTENSION_CAP_USD = 22.20
EXTENSION_REGISTERED_CAP_USD = 93.73
# A6 and A7 (D087): RQ5 only, outside every RQ1 and RQ2 family and RQ4.
RQ5_ARMS = ("hstu", "esasrec")
# How the name of each of the study's batches begins. METHODS' limits on seeds and test reads
# hold for these. A plan with any other name is free: both are its owner's choice, and its results
# say that it is one (D125).
STUDY_BATCHES = ("m2-", "m3-", "rq3-", "rq4-", "rq5-")
OWN_NAME = (  # what a refusal of a batch of the study adds
    f"A plan of your own is free of this under a batch name that begins with none of "
    f"{', '.join(STUDY_BATCHES)} (D125)"
)
FREE = "free"  # the column `plan` of a free plan's runs in every table; the study's have none
# RQ5's datasets with the number of A2's final seeds on each (D053, D062, D067), which the
# two arms' final runs take (docs/RQ5-NEW-ARMS.md, section 4.4).
RQ5_SEEDS = {"ml-1m": 10, "video-games": 6, "steam": 5}
# The batch files of the first network volume, g2f1edjgjj: M2 on the rented machine and all of
# M3. That volume was deleted after the copy of 2026-11-28 (D084), so its exports were set
# aside as D045 says; results/runs holds those of the volume in use.
FIRST_VOLUME_EXPORTS = "results/volume-g2f1edjgjj"
_SECONDS = {"s": (1, 1), "d": (86_400, 1), "ms": (1, 1000)}  # multiply, then divide


def is_free(batch: str) -> bool:
    return not batch.lower().startswith(STUDY_BATCHES)


def label(batch: str) -> dict:
    """What a row on a run of this batch has beside its results: nothing for the study's."""
    return {"plan": FREE} if is_free(batch) else {}


def to_seconds(ts, dataset: str):
    """Timestamps of a dataset's source (an int64 array or tensor) in whole seconds."""
    times, per = _SECONDS[SPECS[dataset].time_unit]
    return ts * times // per
