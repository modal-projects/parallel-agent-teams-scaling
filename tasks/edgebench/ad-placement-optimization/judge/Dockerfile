# The task's official pre-built judge image (hidden seed set + /tmp/eval_ahc.sh baked in).
# Pinned by content hash — never rebuilt (sforge task JSON: judge.image_tag).
FROM seededge/edgebench.judge.ad_placement_optimization:56cbfc81cfa1

COPY judge_server.py /judge/judge_server.py

# The harness forces workdir /app; /logs/verifier is the durable history/reward target.
# evaluser is the demoted account evals run as — eval_ahc.sh COMPILES AND RUNS the agent's
# solution.cpp, so it must not be able to touch the server process, /judge/pristine, or the
# score history (all root-owned). The upstream eval script lives at /tmp/eval_ahc.sh: /tmp
# contents can be given a fresh mount by a sandbox runtime, so snapshot /tmp into the image
# (judge_server re-seeds missing entries at boot). The cp also FAILS THE BUILD loudly if the
# script ever moves in a future image revision.
# This judge image is C++-only (unlike the python-stack dabic/borden/graph judges) and ships
# NO python3 — but the verifier's serve_cmd is `python3 /judge/judge_server.py` and the final
# grade runs `python3 /tests/evaluate.py`. Both died with "python3: not found" in the
# 2026-08-23 smoke. judge_server.py is stdlib-only, so bare python3 suffices.
RUN apt-get update && apt-get install -y --no-install-recommends python3 && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /app /judge /logs/verifier && useradd -m evaluser && \
    cp -a /tmp /judge/tmp-pristine && test -f /judge/tmp-pristine/eval_ahc.sh
