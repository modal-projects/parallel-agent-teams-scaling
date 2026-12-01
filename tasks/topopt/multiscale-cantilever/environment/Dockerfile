FROM ubuntu:24.04

# CPU-only scientific Python: numpy/scipy for the FEM evaluator (the judge runs on this same image),
# matplotlib/pillow for looking at designs, CPU torch so neural density parameterisations
# (the paper's method) are possible without a GPU.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip ca-certificates bash curl git ripgrep && \
    pip3 install --break-system-packages numpy scipy matplotlib pillow && \
    pip3 install --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu && \
    rm -rf /var/lib/apt/lists/*

# node for the codex CLI (claude/opencode install their own binaries at trial time).
ENV NVM_DIR="/root/.nvm"
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \
    . "$NVM_DIR/nvm.sh" && \
    nvm install 22 && nvm alias default 22 && \
    ln -sf "$(which node)" /usr/local/bin/node && \
    ln -sf "$(which npm)" /usr/local/bin/npm

ENV CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000

WORKDIR /app
COPY problem.json topopt_eval.py evaluate.py starter.py submit.py submit.sh /app/
# /app/design.txt starts as the reference lattice (score 1.0); /app/best/ stays empty until the
# first valid submission — the final grade reads /app/best/design.txt.
RUN chmod +x /app/submit.sh && python3 /app/starter.py /app/design.txt && mkdir -p /app/best
