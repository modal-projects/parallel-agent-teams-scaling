"""Qwen/Qwen3.8-27B on SGLang, served from Modal: the model server behind the paper's Qwen agents.

    QWEN_EP_CONTAINERS=6 QWEN_EP_TP=8 modal deploy serving/qwen38_sglang.py

Then point experiments at it: QWEN_BASE_URL=<the printed URL>. Agents talk to it through Claude Code and
the localhost shim (src/agentteams/sandbox_tools/anthropic_shim.py), which sends a per-conversation
`Modal-Session-ID` header. Modal routes equal session ids to the same container, so each agent's prompt
prefix stays cached on one engine.

Sizing. One tp4 container (4 x H200) holds a ~3.5M-token KV pool, about 25 agents at a fully cached
130k-token context; tp8 doubles that. Plan ~25-30 agents per tp4 container. Sessions hash to containers
at random, so per-container load is binomial: leave headroom for a hot container.

The container set is fixed (min = max = QWEN_EP_CONTAINERS) because scaling from N to N+1 containers
remaps ~1/(N+1) of the sessions, and each remap re-prefills a whole conversation. A redeploy does not
replace healthy running containers; `modal container stop` them (this drops their caches).

Deploy-time settings are baked into the image env, because Modal re-imports this module inside the
container, where the deploy shell's variables are not set.

QWEN_EP_REQUIRE_AUTH=1 turns Modal proxy auth on. Agents then need MODAL_PROXY_TOKEN_ID and
MODAL_PROXY_TOKEN_SECRET (put them in the runner's Modal Secret); the shim sends them upstream.
"""
import os

import modal

MINUTES = 60
DEFAULT_PORT = 8000
HF_CACHE_PATH = "/cache/huggingface"

CONTAINERS = int(os.environ.get("QWEN_EP_CONTAINERS", "2"))
# Tensor-parallel width = GPUs per container. tp8 doubles each container's KV pool (~7M tokens, ~50
# fully cached 130k-token agents). Sessions hash to containers binomially: 144 agents over 6 containers
# give a mean of 24 per container but a sigma of ~4.5, so a hot container can see ~33. tp8 keeps that
# fully cached; tp4 would not.
TP = int(os.environ.get("QWEN_EP_TP", "4"))
# Optional app-name suffix, e.g. "-s1" -> app "ep-qwen38-s1", to deploy several independent servers
# (one per experiment) from this one file.
APP_SUFFIX = os.environ.get("QWEN_EP_APP_SUFFIX", "")
# "1" turns Modal proxy auth on; clients then send a proxy token (the agent shim reads
# MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET from the agent env).
REQUIRE_AUTH = os.environ.get("QWEN_EP_REQUIRE_AUTH", "0") == "1"

MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DRAFT_ID = "RadixArk/Qwen3.8-27B-DSpark"
DRAFT_REVISION = "923ed3a8572615643f0137e424e4ce4edd7f1cda"
SGLANG_IMAGE_TAG = "lmsysorg/sglang:v0.5.17-cu130"
AUTOINFERENCE_UTILS_VERSION = "0.2.2"

GPU = f"H200:{TP}"      # one tp{TP} engine per container
SCALEDOWN_WINDOW = 5 * MINUTES
# SGLang admission cap. Above ~32 running requests (avg ~106k tokens each) a tp4 engine's 3.4M-token KV
# pool is full: SGLang evicts the cached prefixes of waiting conversations, their next requests
# re-prefill, and decoding slows to 13-25 tok/s at a 0.62 cache-hit rate. Lower it (24 keeps the running
# set near 75% of KV) when a tp4 engine serves long contexts; extra requests then queue instead.
MAX_RUNNING = os.environ.get("QWEN_EP_MAX_RUNNING", "48")
# Modal fills a container up to target_concurrency BEFORE spilling to the next one, and sticky session
# ids keep prefix affinity but do not spread load. With a target far above the SGLang cap, one container
# collects most sessions and queues them while the others idle. So the default is the SGLang cap. Set it
# at deploy time: redeploying a live server with a lower target does not move sessions already pinned.
TARGET_INPUTS = int(os.environ.get("QWEN_EP_TARGET_CONC", MAX_RUNNING))
STARTUP_TIMEOUT = 60 * MINUTES

serving_image = (
    modal.Image.from_registry(SGLANG_IMAGE_TAG)
    .uv_pip_install(f"autoinference-utils=={AUTOINFERENCE_UTILS_VERSION}")
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
        "SGLANG_ENABLE_JIT_DEEPGEMM": "0",
        "SGLANG_TIMEOUT_KEEP_ALIVE": "300",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "QWEN_EP_CONTAINERS": str(CONTAINERS),
        "QWEN_EP_TP": str(TP),
        "QWEN_EP_MAX_RUNNING": MAX_RUNNING,
        "QWEN_EP_APP_SUFFIX": APP_SUFFIX,
        "QWEN_EP_TARGET_CONC": str(TARGET_INPUTS),
        "QWEN_EP_REQUIRE_AUTH": "1" if REQUIRE_AUTH else "0",
    })
)

SERVER_ARGS = {
    "--revision": MODEL_REVISION,
    "--chunked-prefill-size": "8192",
    "--mamba-radix-cache-strategy": "extra_buffer",
    "--speculative-algorithm": "DSPARK",
    "--speculative-draft-model-revision": DRAFT_REVISION,
    "--mamba-ssm-dtype": "float32",
    "--max-prefill-tokens": "8192",
    "--mem-fraction-static": "0.85",
    "--preferred-sampling-params": '{"top_k":20}',
    "--reasoning-parser": "qwen3",
    "--tool-call-parser": "qwen3_coder",
    "--trust-remote-code": "",
    "--served-model-name": MODEL_ID,
    "--cuda-graph-max-bs": "32",
    "--max-running-requests": MAX_RUNNING,
}

WARMUP_PAYLOAD = {
    "model": MODEL_ID,
    "messages": [{"role": "user", "content": "Reply with the word ready."}],
    "max_tokens": 16,
    "temperature": 0,
}

app = modal.App(name=f"ep-qwen38{APP_SUFFIX}")


@app.server(
    image=serving_image,
    gpu=GPU,
    cpu=8,
    memory=32768,
    volumes={HF_CACHE_PATH: modal.Volume.from_name("huggingface-cache", create_if_missing=True)},
    min_containers=CONTAINERS,
    max_containers=CONTAINERS,   # FIXED set — autoscaling would remap sticky sessions
    scaledown_window=SCALEDOWN_WINDOW,
    port=DEFAULT_PORT,
    routing_region="us-west",
    unauthenticated=not REQUIRE_AUTH,
    exit_grace_period=25,
    startup_timeout=STARTUP_TIMEOUT,
    target_concurrency=TARGET_INPUTS,
)
class Server:
    @modal.enter()
    def startup(self):
        from autoinference_utils.endpoint import SGLangEndpoint, warmup_chat_completions

        print(f"[ep-qwen38] tp{TP} worker, fleet size {CONTAINERS}")
        self.endpoint = SGLangEndpoint(
            model_path=MODEL_ID,
            worker_port=DEFAULT_PORT,
            tp=TP,
            speculative_model_path=DRAFT_ID,
            extra_server_args=SERVER_ARGS,
            health_timeout=STARTUP_TIMEOUT,
            health_poll_interval=5.0,
        )
        self.endpoint.start()
        warmup_chat_completions(
            port=DEFAULT_PORT,
            payload=WARMUP_PAYLOAD,
            successful_requests=2,
            request_timeout=120.0,
        )
        print(f"{MODEL_ID} ({GPU}) ready.")

    @modal.exit()
    def stop(self):
        if hasattr(self, "endpoint"):
            self.endpoint.stop()
