# Model serving

The paper's open-weight agents (Qwen3.8-27B, DeepSeek V4.1 Flash) run Claude Code against a self-hosted
model server. Claude Code speaks the Anthropic Messages API, so the server must expose `/v1/messages`.
SGLang does. Inside each agent sandbox a small localhost proxy
([`anthropic_shim.py`](../src/agentteams/sandbox_tools/anthropic_shim.py)) sits between the CLI and the
server. It rewrites the few request shapes that strict servers reject, retries context-overflow errors with
a smaller output budget, and adds a per-conversation `Modal-Session-ID` header for cache-aware routing.

## Qwen3.8-27B on Modal

[`qwen38_sglang.py`](qwen38_sglang.py) is the recipe the paper used: SGLang with DSpark speculative
decoding, tp4 or tp8 on H200, a fixed number of containers.

```bash
QWEN_EP_CONTAINERS=6 QWEN_EP_TP=8 modal deploy serving/qwen38_sglang.py
```

Deploying starts `QWEN_EP_CONTAINERS` containers of `QWEN_EP_TP` H200 GPUs each, and they stay up until
you stop the app (`modal app stop ep-qwen38`). Size the fleet at ~25-30 agents per tp4 container, ~50
per tp8 container.

Export the URL it prints as `QWEN_BASE_URL`; the configs under `experiments/` read it.

## Other models

Any server with an Anthropic Messages endpoint works: set `agent.base_url` (or `AGENTTEAMS_BASE_URL`) to
it and `agent.model` (or `AGENTTEAMS_MODEL`) to the name it serves. The two variables outrank the spec,
so one spec can run against another server unchanged. The DeepSeek V4.1 Flash runs used SGLang (tp4, fp8 KV cache,
speculative decoding) with one server per 10-agent team.
