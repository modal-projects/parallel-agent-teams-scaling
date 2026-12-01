"""Session rotation: the recovery path for a `--continue` that overflows the context window.

The failure this guards against is silent by construction — a session can no longer be rehydrated,
every turn 400s in seconds, and the run still looks alive. See trial.SESSION_ROTATE_PY for the
mechanism and trial._resume_turn_command for where it runs.
"""
import json
import os
import shlex
import subprocess
import sys

from agentteams import trial as T


def _session_line(text, *, summary):
    """One session-file record, shaped like the CLI writes it (verified against a live session)."""
    rec = {"type": "user", "message": {"role": "user", "content": text}}
    if summary:
        rec["isCompactSummary"] = True
    return json.dumps(rec)


def _tree(tmp_path, *, lines):
    proj = tmp_path / "root" / ".claude" / "projects" / "-app"
    proj.mkdir(parents=True)
    (proj / "1f0e3dad-9999-4444-8888-99990000abcd.jsonl").write_text("\n".join(lines) + "\n")
    # a subagent session, deliberately larger + newer: it must NOT be chosen
    (proj / "agent-deadbeef.jsonl").write_text("\n".join(lines * 3) + "\n")
    app = tmp_path / "app"
    app.mkdir()
    (app / "instruction.md").write_text("ORIGINAL TASK INSTRUCTION\nDo the thing.\n")
    return proj, app


def _run(tmp_path):
    return subprocess.run([sys.executable, "-c", T.SESSION_ROTATE_PY],
                          env={**os.environ, "AGENTTEAMS_ROTATE_PREFIX": str(tmp_path)},
                          capture_output=True, text=True)


def test_rotation_seeds_the_fresh_session_from_the_last_summary(tmp_path):
    proj, app = _tree(tmp_path, lines=[
        _session_line("hello", summary=False),
        _session_line("FIRST SUMMARY — superseded", summary=True),
        _session_line("more work", summary=False),
        _session_line("SECOND SUMMARY — the live one", summary=True),
        _session_line("post-boundary tail", summary=False),
    ])
    r = _run(tmp_path)
    assert r.returncode == 0, r.stderr

    # the LAST summary wins — an earlier one would resume from stale state
    assert (app / "HANDOFF.md").read_text() == "SECOND SUMMARY — the live one"
    rebuilt = (app / "instruction.md").read_text()
    assert rebuilt.startswith("ORIGINAL TASK INSTRUCTION")      # task itself is preserved
    assert "SECOND SUMMARY — the live one" in rebuilt           # ...and the handoff is appended
    assert "do not start over" in rebuilt
    assert (app / ".instruction.orig").read_text().startswith("ORIGINAL TASK INSTRUCTION")

    # the old session is moved out of the *.jsonl namespace so --continue cannot reattach to it
    assert not list(proj.glob("1f0e3dad-*.jsonl"))
    assert len(list(proj.glob("1f0e3dad-*.jsonl.rotated-*"))) == 1
    assert (proj / "agent-deadbeef.jsonl").exists()             # subagent file untouched


def test_rotation_is_idempotent_and_never_stacks_handoffs(tmp_path):
    proj, app = _tree(tmp_path, lines=[_session_line("SUMMARY ONE", summary=True)])
    assert _run(tmp_path).returncode == 0
    first = (app / "instruction.md").read_text()

    # a second overflow later in the run: a new session file, a new summary
    (proj / "2f0e3dad-1111-4444-8888-99990000abcd.jsonl").write_text(
        _session_line("SUMMARY TWO", summary=True) + "\n")
    assert _run(tmp_path).returncode == 0
    second = (app / "instruction.md").read_text()

    assert second.count("ORIGINAL TASK INSTRUCTION") == 1   # rebuilt from the pristine copy
    assert "SUMMARY ONE" not in second                      # the stale handoff is gone, not stacked
    assert "SUMMARY TWO" in second
    assert second.count("Continuing a long run") == 1
    assert len(first) and len(second)


def test_rotation_survives_a_session_with_no_recoverable_summary(tmp_path):
    # An agent can overflow before its first compaction, or the summary can be unparseable.
    _, app = _tree(tmp_path, lines=[_session_line("work", summary=False), "{not json"])
    r = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "No compaction summary was recoverable" in (app / "HANDOFF.md").read_text()
    assert (app / "instruction.md").read_text().startswith("ORIGINAL TASK INSTRUCTION")


def test_rotation_exits_cleanly_when_there_is_no_session_at_all(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "root" / ".claude" / "projects").mkdir(parents=True)
    r = _run(tmp_path)
    assert r.returncode != 0                        # `&&` in the wrapper then skips the fresh start
    assert "no session file found" in (r.stdout + r.stderr)


def test_wrapper_shell_is_valid_and_only_rotates_on_a_fast_overflow(monkeypatch):
    """The wrapper is assembled as a shell string with an embedded heredoc — check it parses."""
    rc = " ".join(shlex.quote(c) for c in ["bash", "-lc", "claude -p --continue | tee -a /logs/x"])
    fresh = " ".join(shlex.quote(c) for c in ["bash", "-lc", "claude -p | tee -a /logs/x"])
    script = T.rotate_wrapper(rc, fresh)
    assert subprocess.run(["sh", "-n"], input=script, text=True).returncode == 0
    # each signature is the real CLI wording; a typo here would disable rotation silently
    real = (
        "API Error: 400 The input (389085 tokens) is longer than the model's context length (262144 tokens).",
        "Prompt is too long · automatic compaction failed: API Error: 400 Requested token count exceeds "
        "the model's maximum context length of 262144 tokens.",
    )
    for sig, text in zip(T.ROTATE_SIGNATURES, real, strict=True):
        assert sig in text


# --------------------------------------------------------------------- the wrapper, end to end
# rotate_wrapper wraps EVERY resume turn of a claude agent: if it misbehaves, every agent dies at its
# next turn boundary. These drive it with fake CLIs — no sandbox, no API.

def _wrapper_env(tmp_path):
    return {**os.environ, "AGENTTEAMS_ROTATE_PREFIX": str(tmp_path)}


def _fake_cli(log, text, *, code=0, sleep=0):
    """A stand-in for the claude CLI: appends `text` to the durable log, then exits with `code`."""
    return shlex.join(["sh", "-c", f"sleep {sleep}; printf '%s\\n' {shlex.quote(text)} >> {log}; "
                                   f"exit {code}"])


def _drive_wrapper(tmp_path, resume_text, *, resume_code=0, resume_sleep=0, max_turn_s=None):
    log = tmp_path / "agent_output.log"
    log.write_text("PRIOR TURN OUTPUT\n")
    rot = tmp_path / "_rotate.py"
    saved = T.ROTATE_MAX_TURN_S
    if max_turn_s is not None:
        T.ROTATE_MAX_TURN_S = max_turn_s
    try:
        script = T.rotate_wrapper(
            _fake_cli(log, resume_text, code=resume_code, sleep=resume_sleep),
            _fake_cli(log, "FRESH SESSION STARTED"),
            log=str(log), rotate_py=str(rot))
    finally:
        T.ROTATE_MAX_TURN_S = saved
    r = subprocess.run(["sh", "-c", script], capture_output=True, text=True,
                       env=_wrapper_env(tmp_path))
    return r, log.read_text()


OVERFLOW = ("API Error: 400 The input (389085 tokens) is longer than the model's "
            "context length (262144 tokens).")


def test_wrapper_leaves_a_healthy_turn_completely_alone(tmp_path):
    _tree(tmp_path, lines=[_session_line("S", summary=True)])
    r, log = _drive_wrapper(tmp_path, "did some real work")
    assert r.returncode == 0
    assert "FRESH SESSION STARTED" not in log          # no rotation
    assert (tmp_path / "app" / "HANDOFF.md").exists() is False
    assert "rotating to a fresh session" not in r.stdout


def test_wrapper_preserves_a_failing_turns_exit_code(tmp_path):
    _tree(tmp_path, lines=[_session_line("S", summary=True)])
    r, log = _drive_wrapper(tmp_path, "crashed for an unrelated reason", resume_code=3)
    assert r.returncode == 3, r.stdout          # the caller's turn accounting depends on this
    assert "FRESH SESSION STARTED" not in log


def test_wrapper_rotates_when_rehydration_overflows_the_window(tmp_path):
    proj, app = _tree(tmp_path, lines=[_session_line("THE RECOVERED SUMMARY", summary=True)])
    r, log = _drive_wrapper(tmp_path, OVERFLOW)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "rotating to a fresh session" in r.stdout
    assert "FRESH SESSION STARTED" in log                       # the fresh CLI actually ran
    assert (app / "HANDOFF.md").read_text() == "THE RECOVERED SUMMARY"
    assert "THE RECOVERED SUMMARY" in (app / "instruction.md").read_text()
    assert len(list(proj.glob("*.jsonl.rotated-*"))) == 1


def test_wrapper_ignores_the_signature_left_by_an_earlier_turn(tmp_path):
    """Only the bytes THIS turn appended are searched — otherwise one overflow would make every
    later turn rotate, wiping the session repeatedly."""
    _tree(tmp_path, lines=[_session_line("S", summary=True)])
    log = tmp_path / "agent_output.log"
    log.write_text("PRIOR TURN OUTPUT\n" + OVERFLOW + "\n")     # stale signature, already in the log
    rot = tmp_path / "_rotate.py"
    script = T.rotate_wrapper(_fake_cli(log, "this turn was fine"),
                              _fake_cli(log, "FRESH SESSION STARTED"),
                              log=str(log), rotate_py=str(rot))
    r = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env=_wrapper_env(tmp_path))
    assert r.returncode == 0
    assert "FRESH SESSION STARTED" not in log.read_text()
    assert not (tmp_path / "app" / "HANDOFF.md").exists()


def test_wrapper_does_not_rotate_after_a_long_productive_turn(tmp_path):
    """An agent that spends hours working and happens to print the error text (reading its own
    logs, say) must not be mistaken for a rehydration failure."""
    _tree(tmp_path, lines=[_session_line("S", summary=True)])
    r, log = _drive_wrapper(tmp_path, OVERFLOW, resume_sleep=2, max_turn_s=1)
    assert r.returncode == 0
    assert "FRESH SESSION STARTED" not in log
    assert not (tmp_path / "app" / "HANDOFF.md").exists()


# The 2026-10 Qwen wedge: the CLI's compaction request overflowed as input + max_tokens, which sglang
# words differently from the input-only overflow above. The second failure text has no overflow in it
# (the summary came back empty), so it must NOT rotate: the wedge breaker still handles it.
COMPACTION_OVERFLOW = (
    "Prompt is too long · automatic compaction failed: API Error: 400 Requested token count exceeds "
    "the model's maximum context length of 262144 tokens. You requested a total of 272835 tokens: "
    "208835 tokens from the input messages and 64000 tokens for the completion.")
EMPTY_SUMMARY = "Prompt is too long · automatic compaction failed: summarization produced empty response"


def test_wrapper_rotates_on_the_compaction_overflow_wording(tmp_path):
    proj, app = _tree(tmp_path, lines=[_session_line("THE RECOVERED SUMMARY", summary=True)])
    r, log = _drive_wrapper(tmp_path, COMPACTION_OVERFLOW)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "rotating to a fresh session" in r.stdout
    assert "FRESH SESSION STARTED" in log
    assert (app / "HANDOFF.md").read_text() == "THE RECOVERED SUMMARY"
    assert len(list(proj.glob("*.jsonl.rotated-*"))) == 1


def test_wrapper_leaves_the_empty_summary_failure_alone(tmp_path):
    _tree(tmp_path, lines=[_session_line("S", summary=True)])
    r, log = _drive_wrapper(tmp_path, EMPTY_SUMMARY)
    assert r.returncode == 0
    assert "FRESH SESSION STARTED" not in log
    assert not (tmp_path / "app" / "HANDOFF.md").exists()
