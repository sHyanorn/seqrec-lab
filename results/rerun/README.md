# The example of RERUN, run once

The commands under "Check one claim" in [RERUN](../../docs/RERUN.md), from a fresh clone at b316926 on four 2.3 GHz cores without a GPU, 2026-12-27. It is a free plan and no result of the study (D125).

- `ce-bce.csv`: the table, as `bootstrap` wrote it.
- `ce-bce-runs.csv`: the six runs, from `seqrec export`. The column `gpu_hours` holds the hours of training and validation, here on the processor.

Seeds 1 and 2 of full cross-entropy trained partly beside other work of the same machine. Their median epochs took 25.6 s and 19.6 s, and those of seed 3, which had the machine alone, 15.7 s.
