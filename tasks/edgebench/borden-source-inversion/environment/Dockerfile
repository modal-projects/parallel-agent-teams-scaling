# The task's official pre-built work image (workspace at /home/workspace/borden_inverse
# with public config/data/csvs, baseline_solver.py, answer_template.json; python 3.10).
# Pinned by content hash — never rebuilt, only pulled (sforge task JSON: work.image_tag).
FROM seededge/edgebench.work.borden_source_inversion:f389fcf94240

# The upstream image runs as USER agent; the harness assumes root + HOME=/root
# (CLI install at turn 0, codex auth.json at /root/.codex, /logs volume writes).
USER root

# node for the codex CLI install (the harness's per-turn env prefix hard-sources
# /root/.nvm/nvm.sh) + requests for submit.py. Mirrors the dabic task Dockerfile,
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
