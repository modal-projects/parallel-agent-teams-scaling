"""Session rotation on in-place resume turns.

2026-10: 7/200 Qwen3.8-27B agents wedged when the CLI's auto-compaction overflowed the window.
Every later `--continue` died in seconds, and RESUME_MAX_FAST_TURNS then ended the agent. These
check that an in-place resume turn of a claude agent runs inside the rotation wrapper, and that
every other case keeps the plain command.
"""
import shlex
import subprocess

from agentteams import trial as T
from agentteams.agents.cli_agent import CliAgent

QWEN = CliAgent(cli="claude", model="Qwen/Qwen3.8-27B", base_url="https://ep.example")


class _Handle:
    """A live sandbox whose turns exit cleanly at once; records every resume command."""
    sandbox_alive, exit_code = True, 0

    def __init__(self):
        self.cmds = []

    def wait(self, timeout):
        return False

    def resume(self, cmd):
        self.cmds.append(cmd)


def _modes(monkeypatch, *, rotate=True):
    monkeypatch.setattr(T, "ROTATE_ON_OVERFLOW", rotate)


def test_claude_resume_turn_runs_inside_the_rotation_wrapper(monkeypatch):
    _modes(monkeypatch)
    cmd = T._resume_turn_command(QWEN, None)
    assert cmd[:2] == ["sh", "-lc"] and len(cmd) == 3
    script = cmd[2]
    for sig in T.ROTATE_SIGNATURES:                    # both wordings, shell-quoted for grep -e
        assert f"-e {shlex.quote(sig)}" in script
    assert shlex.join(QWEN.resume_command(None)) in script   # --continue first ...
    assert shlex.join(QWEN.command(None)) in script          # ... the fresh session as the fallback
    assert subprocess.run(["sh", "-n"], input=script, text=True).returncode == 0


def test_resume_loop_issues_the_wrapped_command(monkeypatch):
    _modes(monkeypatch)
    monkeypatch.setattr(T, "RESUME_ENABLED", True)
    monkeypatch.setattr(T, "RESUME_MARGIN_S", 0)
    monkeypatch.setattr(T, "RESUME_MIN_TURN_S", 0)
    monkeypatch.setattr(T, "RESUME_MAX_TURNS", 3)
    monkeypatch.setattr(T, "_sandbox_alive", lambda h: True)
    h = _Handle()
    T._run_agent_turns(backend=type("B", (), {"supports_resume": True})(), h=h, agent=QWEN,
                       task=None, budget=60, phase=lambda *_a, **_k: None, resume_prompt_text="go")
    assert len(h.cmds) == 2
    assert all(c == T._resume_turn_command(QWEN, None) for c in h.cmds)


def test_flag_off_and_other_clis_keep_the_plain_command(monkeypatch):
    plain = QWEN.resume_command(None)
    _modes(monkeypatch, rotate=False)                  # AGENTTEAMS_ROTATE_ON_OVERFLOW=0
    assert T._resume_turn_command(QWEN, None) == plain
    _modes(monkeypatch)
    codex = CliAgent(cli="codex", model="gpt-5.6")     # the rotate script only knows claude sessions
    assert T._resume_turn_command(codex, None) == codex.resume_command(None)
