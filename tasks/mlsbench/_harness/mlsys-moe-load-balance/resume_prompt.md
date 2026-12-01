Continue working on the MLS-Bench MoE load-balancing task. Re-read
`/app/instruction.md` if you need to reorient.

Your deliverable is the editable region (lines 62–209) of
`/workspace/eplb/custom_eplb.py` — `balanced_packing`, `replicate_experts`,
and `rebalance_experts`. Only that region may change: edits outside it, new
files, or deleted files invalidate the submission (reward 0).

Self-check locally against the visible configs before you finish, e.g.:

```bash
cd /workspace && python eplb/custom_eplb.py --config deepseek-v3 --seed 42 --num-trials 10 --num-timing 20
```

(also `qwen3-moe` and `deepseek-v2`; a hidden stress config is scored too, so
prefer general algorithmic wins over per-config tuning). The final grade runs
all configs on the file as you leave it — make sure your best version is saved
there before time runs out. Do not stop early.
