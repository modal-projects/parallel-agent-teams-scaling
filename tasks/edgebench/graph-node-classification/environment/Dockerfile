# The task's official pre-built work image (workspace at
# /home/workspace/045_graph_node_classification with README.md, solution/problem.md, the
# dataset, and the solution/ scaffold). Pinned by content hash — never rebuilt, only pulled
# (sforge task JSON: work.image_tag).
FROM seededge/edgebench.work.graph_node_classification:4d2c1f502d14

# The upstream image runs as a non-root user; the harness assumes root + HOME=/root
# (CLI install at turn 0, codex auth.json at /root/.codex, /logs volume writes).
USER root

# node for the codex/claude CLI install (the harness's per-turn env prefix hard-sources
# /root/.nvm/nvm.sh) + requests for submit.py. Mirrors the borden/dabic task Dockerfiles,
# so this image works for claude, codex, or opencode agents unchanged.
ENV NVM_DIR="/root/.nvm"
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \
    . "$NVM_DIR/nvm.sh" && \
    nvm install 22 && nvm alias default 22 && \
    ln -sf "$(which node)" /usr/local/bin/node && \
    ln -sf "$(which npm)" /usr/local/bin/npm && \
    pip install --no-cache-dir requests

ENV CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000

WORKDIR /app

COPY submit.py submit.sh /app/
RUN chmod +x /app/submit.sh && chown -R root:root /app
