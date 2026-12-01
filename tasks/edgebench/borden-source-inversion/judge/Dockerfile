# The task's official pre-built judge image (hidden evaluator + ground truth at
# /opt/borden_scoring; the case's private generation record baked into the judge
# workspace). Pinned by content hash — never rebuilt (sforge task JSON: judge.image_tag).
FROM seededge/edgebench.judge.borden_source_inversion:cc54d4fd7006

COPY judge_server.py /judge/judge_server.py

# The harness forces workdir /app for the sandbox keepalive and every exec
# (MODAL_WORKDIR); the upstream judge image doesn't have it. /logs/verifier is
# the durable history/reward target when no volume is mounted yet. evaluser is
# the demoted account the evaluator (which imports agent-submitted code) runs as
# — it must not be able to touch the server process, /judge/pristine, or the
# score history (all root-owned).
RUN mkdir -p /app /judge /logs/verifier && useradd -m evaluser
