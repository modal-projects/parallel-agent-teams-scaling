# The task's official pre-built work image (lean4 toolchain + the carleson repo with its
# .lake build cache at /home/workspace/se-bmk-intern/carleson). Pinned by content hash —
# never rebuilt, only pulled (sforge task JSON: work.image_tag).
FROM seededge/edgebench.work.carleson_formalization:cde1812224f4

# The upstream image runs as a non-root user; the harness assumes root + HOME=/root
# (CLI install at turn 0, codex auth.json at /root/.codex, /logs volume writes).
USER root

# node for the codex/claude CLI install (the harness's per-turn env prefix hard-sources
# /root/.nvm/nvm.sh) + requests for submit.py. The lean_4 base image may lack pip, so
# install it via apt when missing.
ENV NVM_DIR="/root/.nvm"
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \
    . "$NVM_DIR/nvm.sh" && \
    nvm install 22 && nvm alias default 22 && \
    ln -sf "$(which node)" /usr/local/bin/node && \
    ln -sf "$(which npm)" /usr/local/bin/npm && \
    (command -v pip3 >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*)) && \
    (pip3 install --no-cache-dir requests || pip3 install --no-cache-dir --break-system-packages requests)

ENV CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000

WORKDIR /app

COPY submit.py submit.sh /app/
RUN chmod +x /app/submit.sh && chown -R root:root /app
