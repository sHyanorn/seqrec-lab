# The settings of BM25, ALS and EASE in `seqrec compare`

The answers are D120 to D124, D127 and D130 of [DECISIONS](../../docs/DECISIONS.md). `scripts/simple_settings.py` writes the files:

- `grid.csv` and `choose.txt`: `choose`, on the ranks that `count` leaves.
- `left-out.txt`: what `left-out` prints.
- `starts.csv`: `starts`, on the file of `uci`.
- `reader.txt`: the last line of `reader`, on the files of `uci` and `video-games`.
- `study.csv`: `study`, with the study's own scores from `results/analysis/arms.csv`.
- `memory.csv`: `memory`.
- `times.csv`: `time`, at the commit in its first column.

`scripts/date_cut.py` writes `date-cut.csv` (D128, D129): the models of `compare` by each customer's last order and by a date. `estimate`, `low` and `high` are the difference in log NDCG@10 from the simple model ahead on validation in the same cut.

`compare-<shop>-before.md`, `-after.md`, `-all.md` and `-ease.md` are the `result.md` of `seqrec compare`, with the path of the shop's file cut to its name:

- `-before`: the code of 7d4c0d3, which has the settings of main at 9c3752c.
- `-after`: the code of c2153f9, which `src/` keeps until 913315e.
- `-all`: the same code with `--settings all`.
- `-ease`: the code of 391e3e3, with EASE. At `video-games` it compares the simple models alone.

In the first three the column Minutes leaves out the fits of the simple models, which take up to minutes (`fit_s` in `grid.csv`). Later commits count them and word the advice for a server in another way.
