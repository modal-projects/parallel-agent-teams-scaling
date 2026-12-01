Continue working on the MLS-Bench active-learning task. Re-read
`/app/instruction.md` if you need to reorient.

Your deliverable is the editable region (lines 28–54) of
`/workspace/badge/query_strategies/custom_sampling.py` — the `query(n)` batch
acquisition rule of `CustomSampling`. Only that region may change: edits
outside it, new files, or deleted files invalidate the submission (reward 0).

Self-check locally against the visible datasets before you finish, e.g.:

```bash
cd /workspace && python badge/run_al.py --did 44 --alg custom --seed 42 --nStart 50 --nQuery 50 --nRounds 20 --nEmb 128 --lr 1e-3
```

(spambase; also letter via `--did 6 --nStart 100 --nQuery 100`; a hidden
dataset is scored too, so prefer robust strategies over per-dataset tuning).
The final grade runs all datasets on the file as you leave it — make sure your
best version is saved there before time runs out. Do not stop early.
