# The task's official pre-built judge image (hidden evaluator judge_eval.py + the withheld
# split baked into the judge workspace at /home/workspace/045_graph_node_classification).
# Pinned by content hash — never rebuilt (sforge task JSON: judge.image_tag).
FROM seededge/edgebench.judge.graph_node_classification:f2ddd52992ae

COPY judge_server.py /judge/judge_server.py

# The harness forces workdir /app for the sandbox keepalive and every exec (MODAL_WORKDIR);
# the upstream judge image doesn't have it. /logs/verifier is the durable history/reward
# target when no volume is mounted yet. evaluser is the demoted account the evaluator runs
# as — judge_eval.py IMPORTS the agent's solution/solution.py, so it must not be able to
# touch the server process, /judge/pristine, or the score history (all root-owned).
RUN mkdir -p /app /judge /logs/verifier && useradd -m evaluser
