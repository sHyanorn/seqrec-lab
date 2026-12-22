"""`seqrec data prepare`: download, preprocess, check and summarise each dataset."""

from __future__ import annotations

import time
from pathlib import Path

from seqrec.data.download import download
from seqrec.data.preprocess import build_log
from seqrec.data.readers import READERS
from seqrec.data.registry import DATASETS
from seqrec.data.stats import (
    compare_published,
    log_stats,
    merge_rows,
    preparation_lines,
    split_stats,
    write_csv,
)
from seqrec.data.store import build_splits, log_path

PUBLISHED = Path(__file__).resolve().parents[3] / "configs" / "published_stats.csv"


def prepare(datasets: list[str], data_dir: Path, results_dir: Path, log=print) -> None:
    """Results are written after each dataset, so an interrupted run keeps finished ones."""
    for name in datasets:
        spec = DATASETS[name]
        t0 = time.perf_counter()
        meta = download(spec, data_dir / "raw", log)
        source = {k: meta[k] for k in ("dataset", "url", "file", "bytes", "sha256")}
        log(f"[data] reading {name}")
        df, read_info = READERS[name](data_dir / "raw" / name / spec.filename)
        events = build_log(df)
        del df
        events.save(log_path(data_dir, name))
        stats = [log_stats(name, events, read_info)]
        for kind in ("loo",) if spec.extension else ("loo", "gts"):  # D085: no temporal split
            splits, checks = build_splits(events, kind)
            stats.append(split_stats(name, splits) | {"invariants_passed": len(checks)})
            if kind == "loo":
                for line in preparation_lines(read_info, events, splits.meta):
                    log(f"[data] {name}: {line}")
        _write_results(results_dir, name, source, stats)
        log(f"[data] {name} done in {time.perf_counter() - t0:.0f} s")


def _write_results(results_dir: Path, name: str, source: dict, stats: list[dict]) -> None:
    done = {name}
    sources = _registry_order(merge_rows(results_dir / "sources.csv", [source], done))
    write_csv(results_dir / "sources.csv", sources)
    all_stats = _registry_order(merge_rows(results_dir / "stats.csv", stats, done))
    write_csv(results_dir / "stats.csv", all_stats)
    write_csv(results_dir / "published_comparison.csv", compare_published(all_stats, PUBLISHED))


def _registry_order(rows: list[dict]) -> list[dict]:
    """Order rows by dataset as in the registry, so files do not depend on preparation order."""
    position = {name: i for i, name in enumerate(DATASETS)}
    return sorted(rows, key=lambda row: position[row["dataset"]])
