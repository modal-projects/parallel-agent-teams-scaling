"""Offline-by-default sandboxes (2026-10-19): the agent/verifier reach only judge, bus and model."""
from __future__ import annotations

import socket
from types import SimpleNamespace

import pytest

from agentteams.agents.cli_agent import CliAgent, OracleAgent
from agentteams.backends import base as backend_base
from agentteams.backends import modal as modal_backend
from agentteams.backends.base import EGRESS_NONE, resolve_egress, url_hosts
from agentteams.backends.modal import ModalBackend
from agentteams.experiment import _make_agent
from agentteams.trial import agent_egress

JUDGE = "https://ta-01abc-8082-xyz.w.modal.host"
BUS = "https://example-workspace--agentteams-services-channels.modal.run/run_ns"
MODEL = "https://example-workspace--ep-qwen38-a-server.us-west.modal.direct"


def _task(internet=False):
    return SimpleNamespace(internet=internet)


def test_url_hosts_picks_every_http_host():
    assert url_hosts([JUDGE, f"x {BUS} y", None, "no url"]) == {
        "ta-01abc-8082-xyz.w.modal.host", "example-workspace--agentteams-services-channels.modal.run"}


def test_qwen_agent_reaches_only_judge_bus_and_endpoint():
    agent = CliAgent(cli="claude", model="Qwen/Qwen3.8-27B", base_url=MODEL)
    hosts = agent_egress(_task(), agent, {"JUDGE_URL": JUDGE, "BUS_URL": BUS, "AGENT_ID": "agent_3"})
    assert hosts == sorted(url_hosts([JUDGE, BUS, MODEL]))
    assert "api.anthropic.com" not in hosts and "github.com" not in hosts


def test_api_claude_agent_gets_anthropic_host(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    hosts = agent_egress(_task(), CliAgent(cli="claude", model="claude-opus-4-8"), {"JUDGE_URL": JUDGE})
    assert hosts == ["api.anthropic.com", "ta-01abc-8082-xyz.w.modal.host"]


def test_internet_opt_in_by_agent_or_task():
    agent = CliAgent(cli="claude", base_url=MODEL)
    assert agent_egress(_task(), CliAgent(cli="claude", base_url=MODEL, internet=True), {}) is None
    assert agent_egress(_task(internet=True), agent, {}) is None
    assert agent_egress(_task(), OracleAgent(), {}) == []   # oracle without judge: nothing at all


def test_yaml_internet_key():
    assert _make_agent({"cli": "claude"}).internet is False
    assert _make_agent({"cli": "claude", "internet": True}).internet is True


def test_spec_records_network_mode():
    assert CliAgent(cli="claude").spec()["network"] == "offline"
    assert CliAgent(cli="claude", internet=True).spec()["network"] == "internet"


def test_cli_install_moves_into_the_image():
    agent = CliAgent(cli="claude", version="2.1.0")
    (cmd,) = agent.image_commands()
    assert "claude.ai/install.sh" in cmd and "/opt/agentteams-cli/claude@2.1.0" in cmd
    script = agent.command(SimpleNamespace())[-1]
    # runtime install only when the baked marker is absent (local backend / internet: true)
    assert "[ -f /opt/agentteams-cli/claude@2.1.0 ] || { curl -fsSL https://claude.ai/install.sh" in script


def test_codex_keeps_its_runtime_config_but_guards_the_npm_install():
    agent = CliAgent(cli="codex", version="0.151.0", websearch=False, reasoning="high")
    script = agent.command(SimpleNamespace())[-1]
    assert 'web_search = "disabled"' in script
    assert "[ -f /opt/agentteams-cli/codex@0.151.0 ] || {" in script
    assert "npm install -g @openai/codex@0.151.0" in agent.image_commands()[0]


def test_resolve_egress(monkeypatch):
    table = {"a.modal.run": ["3.3.3.3", "4.4.4.4"], "b.modal.direct": ["5.5.5.5"]}

    def fake(host, port, family=0, type=0, *a):
        if host not in table:
            raise socket.gaierror("nope")
        return [(family, type, 6, "", (ip, port)) for ip in table[host]]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    assert resolve_egress(["b.modal.direct", "a.modal.run", "9.9.9.9"]) == [
        "3.3.3.3/32", "4.4.4.4/32", "5.5.5.5/32", "9.9.9.9/32"]
    monkeypatch.setattr(backend_base.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="does not resolve"):
        resolve_egress(["missing.example"], attempts=2)


def test_resolve_egress_reuses_an_earlier_answer(monkeypatch):
    # A preemption-restart re-resolves the same judge tunnel; a failed lookup then must not end the
    # member while its judge is still up. A host never resolved in this process still raises.
    answer = {"t.w.modal.host": ["7.7.7.7"]}

    def fake(host, port, family=0, type=0, *a):
        if host not in answer:
            raise socket.gaierror("nope")
        return [(family, type, 6, "", (ip, port)) for ip in answer[host]]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(backend_base.time, "sleep", lambda s: None)
    monkeypatch.setattr(backend_base, "_EGRESS_RESOLVED", {})
    assert resolve_egress(["t.w.modal.host"]) == ["7.7.7.7/32"]
    answer.clear()
    assert resolve_egress(["t.w.modal.host"], attempts=2) == ["7.7.7.7/32"]
    with pytest.raises(RuntimeError, match="does not resolve"):
        resolve_egress(["other.w.modal.host"], attempts=2)


class _Img:
    def __init__(self, layers=()):
        self.layers = list(layers)

    def run_commands(self, *cmds):
        return _Img(self.layers + [("run", c) for c in cmds])

    def add_local_file(self, host, container, copy=True):
        return _Img(self.layers + [("file", container)])

    def add_local_dir(self, host, container, copy=True):
        return _Img(self.layers + [("dir", container)])


def _backend(created):
    sandbox = SimpleNamespace(object_id="sb-1", exec=lambda *a, **k: SimpleNamespace())

    def create(*args, **kw):
        created.append(kw)
        return sandbox

    b = object.__new__(ModalBackend)
    b.modal = SimpleNamespace(Sandbox=SimpleNamespace(create=create),
                              Secret=SimpleNamespace(from_dict=lambda d: d))
    b.app, b._images, b._volumes = "app", {"tag": _Img()}, {}
    return b


def test_modal_start_applies_allowlist_and_cli_layer(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_backend, "resolve_egress", lambda hosts: [f"10.0.0.{len(h)}/32" for h in hosts])
    f = tmp_path / "instruction.md"
    f.write_text("x")
    created = []
    b = _backend(created)
    b.start("tag", ["bash", "-lc", "run"], files=[(str(f), "/app/instruction.md", True)],
            egress=["abc", "de"], image_commands=["install cli"])
    kw = created[0]
    assert kw["outbound_cidr_allowlist"] == ["10.0.0.3/32", "10.0.0.2/32"]
    # the CLI layer sits under the per-trial files, so Modal caches it across trials
    assert kw["image"].layers == [("run", "install cli"), ("file", "/app/instruction.md")]


def test_modal_start_nothing_reachable_and_open_default(monkeypatch):
    monkeypatch.setattr(modal_backend, "resolve_egress", lambda hosts: [])
    created = []
    b = _backend(created)
    b.start("tag", [], ports=[8082], egress=[])          # judge: inbound tunnel, no outbound
    b.start("tag", [])                                    # egress=None: unchanged, open network
    assert created[0]["outbound_cidr_allowlist"] == EGRESS_NONE
    assert "outbound_cidr_allowlist" not in created[1]
