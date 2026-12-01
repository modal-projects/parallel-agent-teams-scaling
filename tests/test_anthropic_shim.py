"""The shim's request rewrite, and the CLI env that keeps tool search off for third-party
endpoints. Regression for the 2026-10-23 borden wedge: a ToolSearch result carried a
tool_reference block, the Qwen chat template 500'd on it, and the session never recovered."""
import importlib.util
import json
import os
from pathlib import Path

from agentteams.agents.cli_agent import CliAgent

_SHIM = Path(__file__).resolve().parents[1] / "src" / "agentteams" / "sandbox_tools" / "anthropic_shim.py"


def _shim():
    os.environ.setdefault("ANTHROPIC_SHIM_UPSTREAM", "http://upstream.invalid")
    spec = importlib.util.spec_from_file_location("anthropic_shim", _SHIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _request(content) -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": "go"},
                                                  {"role": "user", "content": content}]}).encode()


def test_tool_reference_in_tool_result_becomes_text():
    # The block exactly as CLI 2.1.309 logged it after a ToolSearch call.
    raw = _request([{"type": "tool_result", "tool_use_id": "t1",
                     "content": [{"type": "tool_reference", "tool_name": "TaskStop"}]}])
    body = json.loads(_shim()._rewrite(raw))
    inner = body["messages"][1]["content"][0]["content"]
    assert inner == [{"type": "text", "text": "[tool loaded: TaskStop]"}]
    assert "tool_reference" not in json.dumps(body)


def test_images_still_stripped_and_clean_requests_untouched():
    shim = _shim()
    raw = _request([{"type": "tool_result", "tool_use_id": "t1",
                     "content": [{"type": "image", "source": {"type": "base64", "data": "x"}}]}])
    inner = json.loads(shim._rewrite(raw))["messages"][1]["content"][0]["content"]
    assert inner == [shim._IMG_NOTE]
    clean = _request([{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}])
    assert shim._rewrite(clean) is clean    # byte-identical passthrough when nothing changes


def test_pdf_document_in_tool_result_becomes_text():
    # The Read of a PDF exactly as CLI 2.1.263 logged it (a Dabic run, 2026-11-01); sglang 400s
    # the base64 document block and every resume replays it.
    shim = _shim()
    raw = _request([{"type": "tool_result", "tool_use_id": "t1", "content": [
        {"type": "text", "text": "PDF file read: /home/workspace/docs/paper.pdf (9.3MB)"},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}}]}])
    inner = json.loads(shim._rewrite(raw))["messages"][1]["content"][0]["content"]
    assert inner == [{"type": "text", "text": "PDF file read: /home/workspace/docs/paper.pdf (9.3MB)"}, shim._DOC_NOTE]


def test_third_party_claude_turns_tool_search_off():
    assert CliAgent(cli="claude", base_url="https://ep.example").secrets()["ENABLE_TOOL_SEARCH"] == "false"


def test_proxy_token_reaches_the_sandbox_env(monkeypatch):
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-test")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-test")
    env = CliAgent(cli="claude", base_url="https://ep.example").secrets()
    assert env["MODAL_PROXY_TOKEN_ID"] == "wk-test" and env["MODAL_PROXY_TOKEN_SECRET"] == "ws-test"
    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID")
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET")
    env = CliAgent(cli="claude", base_url="https://ep.example").secrets()
    assert "MODAL_PROXY_TOKEN_ID" not in env and "MODAL_PROXY_TOKEN_SECRET" not in env


def test_shim_sends_the_proxy_token_upstream(monkeypatch):
    """An endpoint deployed with Modal proxy auth on gets the
    token as Modal-Key / Modal-Secret on every forwarded request; without the env, nothing is added."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(dict(self.headers.items()))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("ANTHROPIC_SHIM_UPSTREAM", f"http://127.0.0.1:{server.server_port}")
        for token in (True, False):
            if token:
                monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-test")
                monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-test")
            else:
                monkeypatch.delenv("MODAL_PROXY_TOKEN_ID")
            shim = _shim()
            h = shim.Handler.__new__(shim.Handler)
            h.headers, h.command, h.path = {"Authorization": "Bearer unused"}, "GET", "/v1/models"
            conn, resp = h._open(None, "sb-1")
            resp.read()
            conn.close()
        with_token, without = seen
        assert with_token["Modal-Key"] == "wk-test" and with_token["Modal-Secret"] == "ws-test"
        assert with_token["Modal-Session-ID"] == "sb-1"
        assert "Modal-Key" not in without and "Modal-Secret" not in without
    finally:
        server.shutdown()
