FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ca-certificates ripgrep && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir \
    numpy==2.2.5 einops==0.8.1 PyYAML==6.0.2 hypothesis==6.131.9 ninja==1.11.1.4

# Headers for custom CUDA/CuTe implementations. Prebuilt attention libraries are absent.
RUN git clone --branch v3.9.2 --depth 1 https://github.com/NVIDIA/cutlass.git /opt/cutlass
ENV CPLUS_INCLUDE_PATH=/opt/cutlass/include:/opt/cutlass/tools/util/include
ENV TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4
ENV NVM_DIR=/root/.nvm
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \
    . "$NVM_DIR/nvm.sh" && nvm install 22 && nvm alias default 22 && \
    ln -sf "$(which node)" /usr/local/bin/node && ln -sf "$(which npm)" /usr/local/bin/npm
ENV CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000
WORKDIR /app
COPY problem /app/problem
COPY submit.py submit.sh solution.py /app/
RUN chmod +x /app/submit.sh && mkdir -p /app/best
