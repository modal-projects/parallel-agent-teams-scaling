Continue working on the multi-scale cantilever design. Re-read `/app/instruction.md` if you need
to reorient.

Keep improving `/app/design.txt` (or any design file you keep): check it locally with
`python3 /app/evaluate.py <file>` — identical verdict to the judge, no cooldown — and after every
improvement submit it with `bash /app/submit.sh <file>`. The judge re-runs the same
finite-element analysis on the as-built design; the best valid submission is kept at
`/app/best/design.txt` and that file is your final score. Always submit your latest improvement
before you run out of time. Do not stop early.
