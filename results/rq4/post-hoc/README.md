# RQ4 post hoc check of gSASRec's recall

Post hoc: not part of D084 or of any registered measure, and it decides nothing. It was made after the RQ4 results of `results/rq4/runs.csv` were seen, to look for a code or data error behind gSASRec's low HNSW recall@10 at efSearch 16 on Steam and Video_Games and its lower IVF-Flat recall on Steam, and for what differs in its item vectors. `docs/REPORT.md` section 8 reports it in one paragraph whose numbers `seqrec report` reads from the four JSON files here.

## Inputs

- The indexes and query vectors that `seqrec rq4 measure --save-dir` wrote for `results/rq4/runs.csv`: per run, `<run_id>.flat.faiss`, `<run_id>.hnsw.faiss`, `<run_id>.ivf.faiss` and `<run_id>.queries.npz`. The last holds the validation query vectors of the latency measure: 2,000 single-query users and 101 batches of 256, 27,856 vectors drawn as D084 draws them, so a user can appear more than once.
- For `indep.py` also each run's `best.pt`, `config.json` and `summary.json`, from the copies of the archived run directories that `seqrec rq4 measure` read.
- No split file or test file is read; the test split is not opened.

## Files and how they were made

Both jobs ran in WSL2 on the laptop with the Python environment that ran `seqrec rq4 measure` (faiss 1.16.1, torch 2.15.0+cpu), 2 threads, `nice -n 19`, on 2026-12-06.

- `diag.py`, `run.sh`, `diag.json`, `diag2.json`: seed 1 of gSASRec and SASRec-CE on Steam and Video_Games (`bash run.sh diag.json gsasrec-steam-loo-s1 sasrec-ce-steam-loo-s1 gsasrec-video-games-loo-s1 sasrec-ce-video-games-loo-s1`, 14:12:04Z to 14:13:23Z), then of SASRec-BCE and SASRec-SS on Steam (`bash run.sh diag2.json sasrec-bce-steam-loo-s1 sasrec-ss-steam-loo-s1`, 14:14:15Z to 14:14:46Z). The times are the job's own `date -u` lines; its log stays outside the repository.
- `indep.py`, `runindep.sh`, `indep1.json`, `indep2.json`: an independent check that imports nothing from `seqrec`. `indep1.json` holds gSASRec seed 1 on Steam (`bash runindep.sh indep1.json gsasrec-steam-loo-s1`); `indep2.json` the other 15 runs, seed 1 of each arm on each dataset and seeds 2 to 5 of gSASRec on Steam. Written before 14:48Z (the files' modification times).
- Changed from the files as run: local folder names are written as `~/rq4/...` and `~/rq4-post-hoc`, each script finds its own folder from `$0`, `run.sh` names its Python environment directly instead of searching two folders for it, and the first line of the docstrings of `diag.py` and `indep.py` names no work session. Nothing else changed. ruff skips this folder (`pyproject.toml`) so that the scripts stay as run.

## What the scripts compute per run

- `diag.py`: exact scores of the 27,856 queries against all items in fp32 and recall@10 as `seqrec.rq4.search.recall_at_10` counts it; the HNSW index rebuilt from the saved flat vectors as D084 builds it (M 32, efConstruction 40, inner product, one thread, items in id order), searched at efSearch 16, 64 and 256 beside the saved one (`hnsw_ip.<ef>.rebuilt`, `.saved`, `rows_identical_to_saved`); item and query norms; `norm_of_mean_item_over_mean_norm` and `cos_query_mean_item_dir`; `ip_graph`, the level-0 in-degree of the inner-product HNSW graph over all items (`in_degree_all_mean`) and over the items of each user's exact top 10 (`in_degree_top10_mean`); `hnsw_l2_augmented_post_hoc`, recall@10 after the reduction below.
- `indep.py`: exact top 10 in float64; rows 1 to N of the checkpoint's output table against the saved IndexFlatIP, bit for bit (`ckpt_equals_saved_flat`), and shifted by one row as a control (`ckpt_shifted_equals_saved_flat`); HNSW at efSearch 16, 64 and 256 and IVF-Flat at the primary nprobe, rebuilt from the checkpoint and saved, with the share of queries whose 10 returned ids are the same (`*_same_rows`); both indexes built on the items in a shuffled order (`*_permuted`); both after the reduction below (`*_l2_reduction`); the IVF coarse quantizer's coverage of the exact top 10; `mean_dir_ratio` and `cos_q_mean`, as `diag.py`'s two measures of the common component.
- The reduction: the standard reduction of inner-product search to nearest-neighbour search. Each item gets one more coordinate, √(max‖x‖² − ‖x‖²), and each query a 0, so the L2 order of the extended vectors is the inner-product order of the originals; L2 indexes with the same parameters are built on them, and recall@10 is counted against the exact inner-product top 10.
