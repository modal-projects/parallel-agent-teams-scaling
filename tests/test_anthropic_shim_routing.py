"""The shim's per-conversation routing key (Modal-Session-ID). Regression for the 2026-10-25 Qwen
carleson re-run: one key per sandbox put an agent's main thread and all of its background
subagents (up to 19, 95% of its requests) on one container, whose KV filled while others idled."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

_SHIM = Path(__file__).resolve().parents[1] / "src" / "agentteams" / "sandbox_tools" / "anthropic_shim.py"

SYSTEM = [{"type": "text", "text": "You are Claude Code."},
          {"type": "text", "text": "Tools and environment ...", "cache_control": {"type": "ephemeral"}}]
TASK = "Complete all sorries in the Lean project."


@pytest.fixture
def shim():
    os.environ.setdefault("ANTHROPIC_SHIM_UPSTREAM", "http://upstream.invalid")
    spec = importlib.util.spec_from_file_location("anthropic_shim_routing", _SHIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SESSION_ID, mod.ROUTING = "sb-1", "conversation"
    return mod


def _req(system, first, *later, cache_on_first=False):
    """A Messages API body as the CLI sends it: the newest block carries cache_control."""
    block = {"type": "text", "text": first}
    if cache_on_first:
        block["cache_control"] = {"type": "ephemeral"}
    msgs = [{"role": "user", "content": [block]}, *later]
    return json.dumps({"model": "m", "max_tokens": 64000, "system": system, "messages": msgs}).encode()


def test_one_conversation_keeps_one_key_as_it_grows(shim):
    turn1 = _req(SYSTEM, TASK, cache_on_first=True)
    turn5 = _req(SYSTEM, TASK,
                 {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                                    "input": {"command": "ls"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                               "content": "a.lean", "cache_control": {"type": "ephemeral"}}]})
    assert shim._routing_key(turn1) == shim._routing_key(turn5)
    assert shim._routing_key(turn1).startswith("sb-1-")


def test_subagents_get_their_own_keys(shim):
    main = shim._routing_key(_req(SYSTEM, TASK))
    sub_system = [{"type": "text", "text": "You are an agent for Claude Code."}]
    sub_a = shim._routing_key(_req(sub_system, "Prove lemma A."))
    sub_b = shim._routing_key(_req(sub_system, "Prove lemma B."))
    assert len({main, sub_a, sub_b}) == 3


def test_same_prompt_in_two_sandboxes_gets_two_keys(shim):
    """Agents of one run send the same task prompt; the sandbox id keeps them apart."""
    k1 = shim._routing_key(_req(SYSTEM, TASK))
    shim.SESSION_ID = "sb-2"
    assert shim._routing_key(_req(SYSTEM, TASK)) != k1


def test_in_conversation_system_entries_are_skipped(shim):
    """The CLI's role=system entries become user messages only after _rewrite; the key uses the
    real first user message, so a shared preamble cannot merge two conversations."""
    pre = {"role": "system", "content": "Available agents: ..."}
    a = json.dumps({"system": SYSTEM, "messages": [pre, {"role": "user", "content": "task A"}]}).encode()
    b = json.dumps({"system": SYSTEM, "messages": [pre, {"role": "user", "content": "task B"}]}).encode()
    assert shim._routing_key(a) != shim._routing_key(b)


@pytest.mark.parametrize("raw", [None, b"", b"not json", b"[]", b'{"messages": []}', b'{"messages": "x"}'])
def test_unparseable_or_empty_requests_fall_back_to_the_sandbox_key(shim, raw):
    assert shim._routing_key(raw) == "sb-1"


def test_sandbox_mode_restores_one_key_per_sandbox(shim):
    shim.ROUTING = "sandbox"
    assert shim._routing_key(_req(SYSTEM, TASK)) == "sb-1"
    assert shim._routing_key(_req(SYSTEM, "Prove lemma A.")) == "sb-1"
