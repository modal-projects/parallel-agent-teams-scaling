#!/usr/bin/env python3
"""Localhost shim between the claude CLI and an Anthropic-compatible endpoint.

Third-party /v1/messages servers (e.g. sglang) validate strictly: `messages[*].role`
must be user|assistant. Claude Code, however, emits in-conversation `role: "system"`
entries (its agents/skills preamble), which api.anthropic.com accepts. This proxy
rewrites those to <system-reminder>-wrapped user messages — the same convention
Claude Code itself uses for injected context — and forwards everything else
verbatim, streaming included.

It also drops `output_config` (effort + structured-output format, sent by newer CLI
builds): older sglang Anthropic layers 500 on the unknown field (Qwen3.8-27B endpoint,
2026-08-18). Losing it is harmless here — effort is a hint, and the only json_schema
request is the cosmetic conversation-title call.

It also turns `tool_reference` blocks into text. CLI builds with deferred tools (2.1.30x)
answer a ToolSearch call with `{"type": "tool_reference", "tool_name": ...}` inside the
tool_result. sglang's Qwen3.8 chat template rejects that type ("Unexpected item type in
content", HTTP 500), and the block stays in the history, so every later request of the
session fails the same way: the agent wedges until the stall watchdog kills its sandbox
(29/150 borden members died this way, 2026-10-23). The CLI env sets ENABLE_TOOL_SEARCH=false
so new sessions never emit the block; this rewrite unwedges sessions that already hold one.

It also shrinks `max_tokens` when the upstream rejects a request for context overflow. The CLI
asks for a 64k-token output budget on every call, its auto-compaction call included, and that
call carries the whole conversation. sglang counts input + max_tokens against the window, so a
208k-token context already fails on a 262,144-token window (HTTP 400, "208835 tokens from the
input messages and 64000 tokens for the completion") although the input alone fits. Compaction
fails, and every later turn with it: 7 of 200 Qwen3.8-27B agents in one
batch wedged this way (2026-10). On exactly that 400 the shim retries once with max_tokens = window - input - margin.
Any other 400 passes through unchanged.

Every forwarded request carries a `Modal-Session-ID` header, one value per CONVERSATION:
the sandbox id plus a hash of the system prompt and the first user message. Modal's ingress
sends equal values to the same container (sticky routing), so a conversation's prefix stays in
that container's radix cache instead of re-prefilling on ~every turn (measured 2026-08-18:
without a header, routing is cache-blind). Stickiness is hash-like: it holds while the container
set is fixed (pin min=max), and a container-set change remaps ~1/(N+1) of sessions. Harmless
no-op on single-container endpoints.
The key used to be one value per sandbox, which put an agent's main thread AND every subagent it
spawned on one container. Carleson Qwen agents spawn many: one 2026-10-25 agent ran 19 background
subagents, 2,027 of its 2,129 requests. A few such agents filled one container's KV (usage 0.98,
decode 21-24 tok/s) while sticky routing kept every new request of theirs there. Keying per
conversation spreads the subagents over the pool, and each conversation still keeps its cache.
A compaction rewrites the first user message, so it starts a new key. Its prefix changed anyway.
ANTHROPIC_SHIM_ROUTING=sandbox restores one key per sandbox.

Stdlib only (any task image has python3). Started by the agent command inside the
sandbox; the claude CLI points at it via ANTHROPIC_BASE_URL=http://127.0.0.1:PORT.

Env:
  ANTHROPIC_SHIM_UPSTREAM        real endpoint base URL (required), e.g. https://host
  ANTHROPIC_SHIM_PORT            listen port (default 18100)
  ANTHROPIC_SHIM_CTX_MARGIN      tokens kept free under the window on an overflow retry (default 512)
  ANTHROPIC_SHIM_MIN_MAX_TOKENS  smallest max_tokens worth retrying with (default 1024)
  ANTHROPIC_SHIM_ROUTING         conversation (default): one Modal-Session-ID per conversation;
                                 sandbox: one per sandbox (the behaviour before 2026-10-25)
  ANTHROPIC_SHIM_SESSION_ID      base routing key (default: the sandbox id)
  MODAL_PROXY_TOKEN_ID,          a Modal proxy token, sent upstream as Modal-Key / Modal-Secret on every
  MODAL_PROXY_TOKEN_SECRET       request, for an endpoint deployed with auth on (both unset: no auth)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ["ANTHROPIC_SHIM_UPSTREAM"].rstrip("/")
# A model server deployed with Modal proxy auth on (serving/README.md) needs the token on every upstream
# request, keepalive included.
UPSTREAM_AUTH = ({"Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"], "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"]}
                 if os.environ.get("MODAL_PROXY_TOKEN_ID") and os.environ.get("MODAL_PROXY_TOKEN_SECRET") else {})
PORT = int(os.environ.get("ANTHROPIC_SHIM_PORT", "18100"))
# Per-agent affinity key. MUST be unique per agent sandbox: Modal routes equal
# Modal-Session-ID values to the SAME container, so a key shared across agents pins the whole
# fleet onto one container. socket.gethostname() was used here briefly and is exactly that
# trap — every Modal sandbox reports "modal" (verified 2026-08-25), which put all 47 agents of
# one batch on one container (36 running + 38 queued, KV 98%, cache misses) while
# the other 3 sat idle. It looked correct when verified with a single agent, because with n=1
# a shared key is indistinguishable from a unique one.
# MODAL_SANDBOX_ID/MODAL_TASK_ID are unique per sandbox AND stable across shim restarts within
# it (env-provided), which is what the hostname attempt was reaching for.
SESSION_ID = (os.environ.get("ANTHROPIC_SHIM_SESSION_ID")
              or os.environ.get("MODAL_SANDBOX_ID")
              or os.environ.get("MODAL_TASK_ID")
              or uuid.uuid4().hex)
# Routing unit (see the module docstring): "conversation" appends a per-conversation hash.
ROUTING = os.environ.get("ANTHROPIC_SHIM_ROUTING", "conversation")
# The Modal-hosted endpoint scales to zero after ~30 idle minutes and cold-starts in
# ~15 — longer than the CLI's retry budget. Agents go quiet for 20-40 min while their
# inversion scripts run locally, so the shim keeps the endpoint warm on their behalf.
KEEPALIVE_S = float(os.environ.get("ANTHROPIC_SHIM_KEEPALIVE", "480"))
# Hop-by-hop / recomputed headers we must not forward in either direction.
_SKIP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
# Context-overflow retry (see the module docstring and _clamp_max_tokens).
CTX_MARGIN = int(os.environ.get("ANTHROPIC_SHIM_CTX_MARGIN", "512"))
MIN_MAX_TOKENS = int(os.environ.get("ANTHROPIC_SHIM_MIN_MAX_TOKENS", "1024"))
# sglang's wording (2026-10): "Requested token count exceeds the model's maximum context length of
# 262144 tokens. You requested a total of 272835 tokens: 208835 tokens from the input messages and
# 64000 tokens for the completion. ..." Both numbers are needed. An overflow 400 without them (e.g.
# "The input (389085 tokens) is longer than the model's context length") means the input alone is
# too big, which no output budget can fix, so it is forwarded as is.
_WINDOW_RE = re.compile(rb"maximum context length of (\d+) tokens")
_SPLIT_RE = re.compile(rb"(\d+) tokens from the input messages and (\d+) tokens for the completion")
_THINKING_MIN = 1024   # the Messages API floor on thinking.budget_tokens


_IMG_NOTE = {"type": "text", "text": "[image omitted: this endpoint is text-only]"}
_DOC_NOTE = {"type": "text", "text": "[document omitted: this endpoint is text-only]"}


def _text_blocks(content):
    """Block types the upstream cannot render -> text placeholders.

    Images: GLM-5.2 (and other text-only upstreams) 400 the whole request on them ("received
    unsupported content type 'image_url'"), killing the CLI mid-run — 8 of 10 agents in one
    batch died this way (2026-08-25). Documents: a Read of a PDF returns a base64 `document` block, and
    sglang 400s the request ("Input should be a valid string"); every --continue replays it until
    RESUME_MAX_FAST_TURNS ends the agent (seen on Dabic, whose docs/ hold PDFs). tool_reference: see the module
    docstring. All land INSIDE a tool_result's content list (Read of a PNG or PDF, ToolSearch), so
    recurse that one level too."""
    if not isinstance(content, list):
        return content, False
    changed = False
    out = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "image":
            out.append(dict(_IMG_NOTE))
            changed = True
        elif isinstance(b, dict) and b.get("type") == "document":
            out.append(dict(_DOC_NOTE))
            changed = True
        elif isinstance(b, dict) and b.get("type") == "tool_reference":
            out.append({"type": "text", "text": f"[tool loaded: {b.get('tool_name')}]"})
            changed = True
        elif isinstance(b, dict) and b.get("type") == "tool_result":
            inner, ch = _text_blocks(b.get("content"))
            if ch:
                b = {**b, "content": inner}
                changed = True
            out.append(b)
        else:
            out.append(b)
    return out, changed


def _rewrite(raw: bytes) -> bytes:
    try:
        body = json.loads(raw)
        msgs = body.get("messages")
    except ValueError:
        return raw
    if not isinstance(msgs, list):
        return raw
    changed = body.pop("output_config", None) is not None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "system":
            m["role"] = "user"
            if isinstance(m.get("content"), str):
                m["content"] = f"<system-reminder>\n{m['content']}\n</system-reminder>"
            changed = True
        new_c, ch = _text_blocks(m.get("content"))
        if ch:
            m["content"] = new_c
            changed = True
    return json.dumps(body).encode() if changed else raw


def _plain_text(content) -> str:
    """The text of a system prompt or message content, without per-request markers.

    The CLI moves `cache_control` to the newest blocks on every call, so hashing the raw blocks
    would give one conversation a new key per request."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(b.get("text") or "" for b in content if isinstance(b, dict))


def _routing_key(raw: bytes | None) -> str:
    """Modal-Session-ID for one request: SESSION_ID plus a hash of the conversation's start.

    A conversation (the main thread, or one subagent) keeps the same system prompt and first user
    message on every call, so all its calls share a key. Two subagents differ in their prompts, so
    they get different keys. SESSION_ID stays in front because agents of one run send the same
    task prompt: without it, a run's 10 main threads would share one key and one container. The
    first message is looked up before _rewrite, which turns the CLI's in-conversation system
    entries into user messages; those entries can be the same for every conversation."""
    if ROUTING != "conversation" or not raw:
        return SESSION_ID
    try:
        body = json.loads(raw)
    except ValueError:
        return SESSION_ID
    msgs = body.get("messages") if isinstance(body, dict) else None
    first = next((m for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None) \
        if isinstance(msgs, list) else None
    if first is None:
        return SESSION_ID
    digest = hashlib.sha256(_plain_text(body.get("system")).encode() + b"\0"
                            + _plain_text(first.get("content")).encode()).hexdigest()
    return f"{SESSION_ID}-{digest[:16]}"


def _clamp_max_tokens(payload: bytes, err: bytes) -> tuple[bytes, int, int] | None:
    """(payload with a max_tokens that fits, old, new) when `err` is sglang's overflow 400, else None.

    new = window - input - CTX_MARGIN. None means "forward the 400 unchanged": the error lacks the
    numbers, the payload has no integer max_tokens, `new` is below MIN_MAX_TOKENS, or `new` is not
    smaller than what was asked for."""
    win, split = _WINDOW_RE.search(err), _SPLIT_RE.search(err)
    if not (win and split):
        return None
    try:
        body = json.loads(payload)
    except ValueError:
        return None
    old = body.get("max_tokens") if isinstance(body, dict) else None
    if not isinstance(old, int) or isinstance(old, bool):
        return None
    new = int(win.group(1)) - int(split.group(1)) - CTX_MARGIN
    if new < MIN_MAX_TOKENS or new >= old:
        return None
    body["max_tokens"] = new
    # The API requires thinking.budget_tokens < max_tokens (and >= 1024). If the old budget no longer
    # fits, lower it to the largest legal value, which keeps the CLI's intent (it sizes the budget
    # against max_tokens). If not even 1024 fits, drop thinking: a compaction summary does not need
    # it, and a retry the upstream rejects again helps no one.
    thinking = body.get("thinking")
    if (isinstance(thinking, dict) and isinstance(thinking.get("budget_tokens"), int)
            and thinking["budget_tokens"] >= new):
        if new - 1 >= _THINKING_MIN:
            body["thinking"] = {**thinking, "budget_tokens": new - 1}
        else:
            del body["thinking"]
    return json.dumps(body).encode(), old, new


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _open(self, payload: bytes | None, key: str):
        """Send this request upstream on a NEW connection. Returns (conn, response)."""
        url = urllib.parse.urlsplit(UPSTREAM)
        conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(url.netloc, timeout=3600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _SKIP}
        headers["Modal-Session-ID"] = key
        headers.update(UPSTREAM_AUTH)
        try:
            conn.request(self.command, url.path + self.path, body=payload, headers=headers)
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def _forward(self, payload: bytes | None, key: str | None = None) -> None:
        key = key or SESSION_ID
        conn = None
        try:
            conn, resp = self._open(payload, key)
            body = None   # set only for a 400 that had to be read before answering
            if resp.status == 400 and payload is not None:
                # Read the (small) error body BEFORE any header goes downstream: if it is the
                # context-overflow 400, the client gets the retry's response instead.
                body = resp.read()
                clamped = _clamp_max_tokens(payload, body)
                if clamped is not None:
                    retry, old, new = clamped
                    print(f"shim: context overflow, max_tokens {old} -> {new}; retrying once",
                          file=sys.stderr, flush=True)
                    conn.close()
                    conn, resp = self._open(retry, key)
                    body = None   # stream the retry as usual, whatever its status
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in _SKIP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if body is not None:
                if body:   # the original 400, forwarded unchanged
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
            else:
                while True:
                    chunk = resp.read(8192)  # http.client un-chunks upstream; we re-chunk below
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()  # SSE: deltas must reach the CLI as they arrive
            self.wfile.write(b"0\r\n\r\n")
        except Exception as exc:  # noqa: BLE001 — surface as a retryable API error
            try:
                err = json.dumps({"type": "error", "error": {"type": "api_error", "message": f"shim: {exc}"}}).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            except OSError:
                pass
        finally:
            if conn is not None:
                conn.close()

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._forward(_rewrite(raw), _routing_key(raw))

    def do_GET(self) -> None:  # noqa: N802
        self._forward(None)

    def log_message(self, *args) -> None:
        pass  # claude's own stream-json is the log of record; keep the shim silent


def _keepalive() -> None:
    while True:
        time.sleep(KEEPALIVE_S)
        try:
            urllib.request.urlopen(urllib.request.Request(f"{UPSTREAM}/v1/models", headers=UPSTREAM_AUTH),
                                   timeout=1200)
        except Exception as exc:  # noqa: BLE001 — a failed ping must not kill the thread
            print(f"keepalive: {exc}", flush=True)


if __name__ == "__main__":
    print(f"anthropic shim :{PORT} -> {UPSTREAM} (keepalive {KEEPALIVE_S:.0f}s) session={SESSION_ID} routing={ROUTING}", flush=True)
    if KEEPALIVE_S > 0:
        threading.Thread(target=_keepalive, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
