"""The shim's context-overflow retry. Regression for the 2026-10 Qwen3.8-27B wedge: the CLI's
auto-compaction request (the full context plus max_tokens=64000) overflowed sglang's 262,144-token
window, compaction failed, and every later turn of the agent died the same way. These drive the
real Handler against a fake upstream over real sockets."""
import http.client
import importlib.util
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_SHIM = Path(__file__).resolve().parents[1] / "src" / "agentteams" / "sandbox_tools" / "anthropic_shim.py"


def _err(window, inp, out):
    """sglang's overflow 400 body (message text as the CLI quoted it on 2026-10)."""
    msg = (f"Requested token count exceeds the model's maximum context length of {window} tokens. "
           f"You requested a total of {inp + out} tokens: {inp} tokens from the input messages and "
           f"{out} tokens for the completion. Please reduce the number of tokens in the input "
           f"messages or the completion to fit within the limit.")
    return json.dumps({"object": "error", "message": msg, "type": "BadRequestError",
                       "param": None, "code": 400}).encode()


OVERFLOW = _err(262144, 208835, 64000)
INPUT_ONLY = json.dumps({"object": "error", "code": 400, "message":
                         "The input (389085 tokens) is longer than the model's context length "
                         "(262144 tokens)."}).encode()
BARE = b'{"type":"error","error":{"type":"invalid_request_error","message":"Prompt is too long"}}'
SSE = [b'event: message_start\ndata: {"type":"message_start"}\n\n',
       b'event: message_stop\ndata: {"type":"message_stop"}\n\n']
REQUEST = {"model": "Qwen/Qwen3.8-27B", "max_tokens": 64000, "stream": True,
           "messages": [{"role": "user", "content": "summarize the conversation"}]}


def _shim():
    os.environ.setdefault("ANTHROPIC_SHIM_UPSTREAM", "http://upstream.invalid")
    spec = importlib.util.spec_from_file_location("anthropic_shim_overflow", _SHIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Upstream(BaseHTTPRequestHandler):
    """A fake sglang: `server.answer(body)` returns an error body to send as a 400, or None for a
    streamed 200. Every request is recorded on `server.seen`."""
    protocol_version = "HTTP/1.1"

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append({"body": body, "session": self.headers.get("Modal-Session-ID")})
        err = self.server.answer(body)
        if err is not None:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for ev in SSE:
            self.wfile.write(f"{len(ev):x}\r\n".encode() + ev + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *args):
        pass


@pytest.fixture
def proxy():
    """(upstream, post): a live shim on an ephemeral port in front of the fake upstream."""
    shim = _shim()
    up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    up.seen, up.answer = [], (lambda body: None)
    shim.UPSTREAM = f"http://127.0.0.1:{up.server_address[1]}"
    shim.SESSION_ID = "sess-test"
    px = ThreadingHTTPServer(("127.0.0.1", 0), shim.Handler)
    for srv in (up, px):
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(payload):
        conn = http.client.HTTPConnection("127.0.0.1", px.server_address[1], timeout=30)
        try:
            conn.request("POST", "/v1/messages", body=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    yield up, post
    for srv in (up, px):
        srv.shutdown()
        srv.server_close()


def test_overflow_400_is_retried_once_with_a_max_tokens_that_fits(proxy, capsys):
    up, post = proxy
    up.answer = lambda body: OVERFLOW if body["max_tokens"] == 64000 else None
    status, body = post(REQUEST)
    assert status == 200
    assert body == b"".join(SSE)                       # the retry's stream reaches the client intact
    assert len(up.seen) == 2
    first, second = (s["body"] for s in up.seen)
    assert first["max_tokens"] == 64000
    assert second["max_tokens"] == 262144 - 208835 - 512
    assert {**second, "max_tokens": 64000} == first    # nothing else in the request changed
    assert up.seen[0]["session"] == up.seen[1]["session"]   # the retry keeps its routing key
    assert up.seen[0]["session"].startswith("sess-test-")
    assert "max_tokens 64000 -> 52797" in capsys.readouterr().err


@pytest.mark.parametrize("err", [BARE, INPUT_ONLY], ids=["no-numbers", "input-only-overflow"])
def test_other_400s_pass_through_unchanged(proxy, err):
    up, post = proxy
    up.answer = lambda body: err
    status, body = post(REQUEST)
    assert (status, body) == (400, err)
    assert len(up.seen) == 1                           # no retry


def test_a_retry_that_fails_again_is_forwarded_not_retried(proxy):
    up, post = proxy
    up.answer = lambda body: OVERFLOW                  # e.g. the upstream counts differently
    status, body = post(REQUEST)
    assert (status, body) == (400, OVERFLOW)
    assert len(up.seen) == 2                           # exactly ONE retry


def test_normal_200_path_is_unchanged(proxy):
    up, post = proxy
    status, body = post(REQUEST)
    assert (status, body) == (200, b"".join(SSE))
    assert len(up.seen) == 1
    assert up.seen[0]["body"] == REQUEST
    assert up.seen[0]["session"].startswith("sess-test-")


def test_clamp_declines_when_too_little_output_would_fit():
    shim = _shim()
    payload = json.dumps(REQUEST).encode()
    # 262144 - 261000 - 512 = 632 < MIN_MAX_TOKENS: forward the 400 instead of a useless retry
    assert shim._clamp_max_tokens(payload, _err(262144, 261000, 64000)) is None
    # a max_tokens already below the fitted value: nothing to gain
    assert shim._clamp_max_tokens(json.dumps({**REQUEST, "max_tokens": 4096}).encode(), OVERFLOW) is None
    # no max_tokens at all
    no_max = {k: v for k, v in REQUEST.items() if k != "max_tokens"}
    assert shim._clamp_max_tokens(json.dumps(no_max).encode(), OVERFLOW) is None


def test_clamp_keeps_thinking_budget_below_max_tokens():
    shim = _shim()

    def clamp(budget, inp):
        req = {**REQUEST, "thinking": {"type": "enabled", "budget_tokens": budget}}
        out, _old, new = shim._clamp_max_tokens(json.dumps(req).encode(), _err(262144, inp, 64000))
        return json.loads(out), new

    body, new = clamp(63999, 208835)                   # budget no longer fits: lowered
    assert body["thinking"] == {"type": "enabled", "budget_tokens": new - 1}
    body, _ = clamp(31999, 208835)                     # still fits: untouched
    assert body["thinking"]["budget_tokens"] == 31999
    body, new = clamp(63999, 262144 - 512 - 1024)      # new = 1024: no legal budget (>= 1024) fits
    assert new == 1024 and "thinking" not in body
