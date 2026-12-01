"""Modal proxy auth for the channel service: every client sends the token when it has one, and only then."""
import importlib.util
import urllib.request
from pathlib import Path

from agentteams import channels
from agentteams.agents import CliAgent

TOOLS = Path(__file__).resolve().parents[1] / "src" / "agentteams" / "sandbox_tools"


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"_tool_{name}", TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set_token(monkeypatch):
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-test")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-test")


def test_no_token_no_headers(monkeypatch):
    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET", raising=False)
    assert channels._auth_headers() == {}
    assert _tool("comm")._auth_headers() == {}
    assert _tool("orch")._auth_headers() == {}


def test_every_client_sends_the_token(monkeypatch):
    _set_token(monkeypatch)
    want = {"Modal-Key": "wk-test", "Modal-Secret": "ws-test"}
    assert channels._auth_headers() == want
    assert _tool("comm")._auth_headers() == want
    assert _tool("orch")._auth_headers() == want


def test_host_requests_carry_the_token(monkeypatch):
    _set_token(monkeypatch)
    seen = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        seen.append({k.lower(): v for k, v in req.header_items()})
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ref = channels.ChannelRef("https://svc/ns")
    ref._get("/health")
    ref._post("/orch/open", {"orchestrator": "agent_0", "workers": ["agent_1"]})
    assert all(h.get("modal-key") == "wk-test" and h.get("modal-secret") == "ws-test" for h in seen)
    assert len(seen) == 2


def test_agents_carry_the_token_whatever_the_cli(monkeypatch):
    _set_token(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for agent in (CliAgent(cli="codex"), CliAgent(cli="claude", base_url="https://model-server")):
        s = agent.secrets()
        assert (s["MODAL_PROXY_TOKEN_ID"], s["MODAL_PROXY_TOKEN_SECRET"]) == ("wk-test", "ws-test")
