Continue working on the EdgeBench Carleson formalization task. Your workspace
is `/home/workspace/se-bmk-intern/carleson` — re-read `/app/instruction.md` if
you need to reorient.

Keep closing sorries (easy ones first — every genuinely closed sorry adds
score), verify with `lake build` locally, and after every real batch of
progress submit with `bash /app/submit.sh` (120-second cooldown; each eval
takes up to ~40 min). A failed build scores nothing, signatures must not
change, and axioms are checked transitively. Your best submission is your
final score, so always submit your latest building state before you run out of
time. Do not stop early.
