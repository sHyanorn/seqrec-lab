# RQ4 post hoc check of gSASRec's HNSW recall

Post hoc: not part of D084 or of any registered measure, and it decides nothing. It was made after the RQ4 results of `results/rq4/runs.csv` were seen, to look for a build or search error behind gSASRec's low HNSW recall@10 at efSearch 16 on Steam and Video_Games, and for what differs in its item vectors. `docs/REPORT.md` section 8 reports it in one paragraph whose numbers `seqrec report` reads from `diag.json` and `diag2.json`.

## How the files were made

- Inputs: the indexes and query vectors that `seqrec rq4 measure --save-dir` wrote for `results/rq4/runs.csv`: per run, `<run_id>.flat.faiss`, `<run_id>.hnsw.faiss` and `<run_id>.queries.npz`. The last holds the validation query vectors of the latency measure: 2,000 single-query users and 101 batches of 256, 27,856 vectors drawn as D084 draws them, so a user can appear more than once. No checkpoint, split file or test file is read; the test split is not opened.
- Runs: seed 1 of each arm. `diag.json`: gSASRec and SASRec-CE on Steam and on Video_Games. `diag2.json`: SASRec-BCE and SASRec-SS on Steam. MovieLens-1M was not checked.
- Commands, in WSL2 on the laptop with the Python environment that ran `seqrec rq4 measure` (faiss 1.16.1, as the job printed), 2 threads, `nice -n 19`: `bash run.sh diag.json gsasrec-steam-loo-s1 sasrec-ce-steam-loo-s1 gsasrec-video-games-loo-s1 sasrec-ce-video-games-loo-s1`, which ran from 2026-12-06T14:12:04Z to 14:13:23Z, and `bash run.sh diag2.json sasrec-bce-steam-loo-s1 sasrec-ss-steam-loo-s1`, from 14:14:15Z to 14:14:46Z (the job's own `date -u` lines).
- `run.sh` is as run, with the home directory written as `~` and the folder of the script found from `$0` in place of a local path. `diag.py` is as run.

## What diag.py computes per run

- Exact scores of the 27,856 queries against all items in fp32, and recall@10 as `seqrec.rq4.search.recall_at_10` counts it.
- The HNSW index rebuilt as D084 builds it (M 32, efConstruction 40, inner product, one thread, items in id order), searched at efSearch 16, 64 and 256 beside the saved index: `hnsw_ip.<ef>.rebuilt`, `.saved` and `rows_identical_to_saved`, the share of users whose 10 returned ids are the same.
- Item and query norms; `norm_of_mean_item_over_mean_norm`, the norm of the mean item vector over the mean item norm; `cos_query_mean_item_dir`, the cosine of each query with the mean item vector.
- `ip_graph`: level-0 in-degree in the inner-product HNSW graph, over all items (`in_degree_all_mean`) and over the items of each user's exact top 10 (`in_degree_top10_mean`).
- `hnsw_l2_augmented_post_hoc`: the standard reduction of inner-product search to nearest-neighbour search. Each item gets one more coordinate, √(max‖x‖² − ‖x‖²), and each query a 0, so the L2 order of the extended vectors is the inner-product order of the originals; an L2 HNSW index with the same M and efConstruction is built on them and searched at the same efSearch values. recall@10 is counted against the exact inner-product top 10.
