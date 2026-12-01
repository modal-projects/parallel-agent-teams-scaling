"""Regression tests for per-run usage accounting (agentteams.usage).

Run with pytest (or directly: `python tests/test_usage.py`).
The case that matters most is `test_codex_resume_takes_peak_not_sum` — codex reports
session-cumulative tokens that carry across `codex exec resume`, so summing the per-turn
snapshots multiply-counts (a 60-turn run once inflated cost ~50x). claude is the opposite:
per-invocation usage that must sum.
"""

import json

from agentteams.usage import (
    RESUME_SENTINEL,
    parse_agent_log_multi,
    usage_from_cum_stamps,
    usage_timeline,
)


def _codex_turn(input_tokens: int, cached: int, output: int, reasoning: int) -> str:
    return json.dumps({
        "type": "turn.completed",
        "usage": {
            "input_tokens": input_tokens,            # codex: includes the cached subset
            "cached_input_tokens": cached,
            "output_tokens": output,
            "reasoning_output_tokens": reasoning,
        },
    })


def _claude_result(input_tokens: int, output: int, cache_read: int, cache_creation: int, cost: float) -> str:
    return json.dumps({
        "type": "result",
        "num_turns": 1,
        "total_cost_usd": cost,
        "modelUsage": {"claude-opus-4-8": {"costUSD": cost}},
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        },
    })


def test_codex_resume_takes_peak_not_sum():
    # Two resume turns; the second is the running session total (cumulative), not a fresh count.
    log = "\n".join([
        _codex_turn(1_000, 800, 100, 50),
        RESUME_SENTINEL + " 1",
        _codex_turn(3_000, 2_500, 250, 120),   # peak — already includes turn 0's spend
    ])
    u = parse_agent_log_multi(log, "gpt-5.5")
    # Peak reading, NOT the sum (sum would give cache_read=3300, input=700, output=350).
    assert u["cache_read_tokens"] == 2_500, u
    assert u["input_tokens"] == 3_000 - 2_500, u          # uncached input at the peak
    assert u["output_tokens"] == 250 - 120, u              # codex output includes reasoning: split it out
    assert u["reasoning_tokens"] == 120, u
    assert u["num_turns"] == 2, u                          # turn events are per-segment -> these add
    # cost is estimated from the peak tokens (codex never reports a cost).
    assert u["cost_estimated"] is True, u
    expected = round((500 * 5.0 + 250 * 30.0 + 2_500 * 0.50) / 1e6, 6)
    assert u["cost_usd"] == expected, (u["cost_usd"], expected)


def test_claude_resume_sums_tokens_and_cost():
    # claude --continue: each invocation reports only its own turn -> sum.
    log = "\n".join([
        _claude_result(1_000, 200, 500, 100, 0.5),
        RESUME_SENTINEL + " 1",
        _claude_result(2_000, 300, 700, 0, 0.8),
    ])
    u = parse_agent_log_multi(log, "claude-opus-4-8")
    assert u["input_tokens"] == 3_000, u
    assert u["output_tokens"] == 500, u
    assert u["cache_read_tokens"] == 1_200, u
    assert u["cache_creation_tokens"] == 100, u
    assert u["num_turns"] == 2, u
    assert u["cost_estimated"] is False, u                 # both turns reported an authoritative cost
    assert abs(u["cost_usd"] - 1.3) < 1e-9, u


def _claude_session_result(session: str, tokens: int, session_tokens: int, cost: float) -> str:
    """A `result` as Claude Code 2.1.311 writes it: `usage` holds this invocation's tokens, and
    `modelUsage` holds the session's counter."""
    return json.dumps({
        "type": "result",
        "num_turns": 1,
        "session_id": session,
        "total_cost_usd": cost,
        "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 0, "outputTokens": 0, "cacheCreationInputTokens": 0,
                                             "cacheReadInputTokens": session_tokens, "costUSD": cost}},
        "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": tokens,
                  "cache_creation_input_tokens": 0},
    })


def test_claude_session_running_total_is_not_summed():
    # Numbers of a real 3-turn Sonnet agent (CLI 2.1.311): the cost and the session counter of each
    # resumed turn include the turns before it. The agent cost $0.2807, not 0.163 + 0.195 + 0.2807.
    turns = [(430_421, 430_421, 0.1630026), (124_854, 555_275, 0.1950233), (314_175, 869_450, 0.2807)]
    lines = []
    for i, (tokens, session_tokens, cost) in enumerate(turns):
        lines += [RESUME_SENTINEL + f" 2026-01-01T00:0{i}:00.000Z"] * (i > 0)
        lines.append(_claude_session_result("s1", tokens, session_tokens, cost))
    log = "\n".join(lines)
    u = parse_agent_log_multi(log, "claude-sonnet-5-5")
    assert u["cache_read_tokens"] == 869_450, u            # tokens are per turn and still sum
    assert abs(u["cost_usd"] - 0.2807) < 1e-6 and u["cost_estimated"] is False, u
    tl = usage_timeline(log, "claude-sonnet-5-5")
    assert [round(e["cost_usd"], 4) for e in tl] == [0.163, 0.195, 0.2807], tl


def test_claude_cost_sums_across_sessions_and_per_turn_reports():
    # A new session starts its counter again: each session's last figure counts.
    log = "\n".join([
        _claude_session_result("s1", 100, 100, 0.10), RESUME_SENTINEL + " 1",
        _claude_session_result("s1", 50, 150, 0.15), RESUME_SENTINEL + " 2",
        _claude_session_result("s2", 80, 80, 0.08), RESUME_SENTINEL + " 3",
        _claude_session_result("s2", 20, 100, 0.10),
    ])
    assert abs(parse_agent_log_multi(log, "claude-sonnet-5-5")["cost_usd"] - 0.25) < 1e-9
    # A CLI that reports each turn alone (the session counter equals the turn's tokens): costs sum.
    log = "\n".join([
        _claude_session_result("s1", 100, 100, 0.10), RESUME_SENTINEL + " 1",
        _claude_session_result("s1", 50, 50, 0.05),
    ])
    assert abs(parse_agent_log_multi(log, "claude-sonnet-5-5")["cost_usd"] - 0.15) < 1e-9


def test_single_segment_no_sentinel_unchanged():
    u = parse_agent_log_multi(_codex_turn(3_000, 2_500, 250, 120), "gpt-5.5")
    assert u["cache_read_tokens"] == 2_500 and u["input_tokens"] == 500, u
    assert u["num_turns"] == 1, u


def test_empty_log():
    u = parse_agent_log_multi("", "gpt-5.5")
    assert u["total_tokens"] == 0 and (u["cost_usd"] in (0.0, None)), u


def test_usage_timeline_codex_cumulative_priced_per_type():
    # codex turn.completed.usage is session-cumulative; the timeline reads each as the running
    # total and prices it per token type. Sentinels carry the sandbox ts marking the prior turn's
    # end, so timeline[i].ts is the NEXT sentinel; the last turn has no trailing sentinel -> None.
    log = "\n".join([
        _codex_turn(1_000, 500, 100, 50),
        RESUME_SENTINEL + " 2026-01-01T00:10:00.000Z",
        _codex_turn(3_000, 2_000, 300, 150),
        RESUME_SENTINEL + " 2026-01-01T00:20:00.000Z",
        _codex_turn(6_000, 5_000, 600, 300),
    ])
    tl = usage_timeline(log, "gpt-5.5")
    assert [e["turn"] for e in tl] == [1, 2, 3], tl
    assert [e["total_tokens"] for e in tl] == [1_100, 3_300, 6_600], tl  # cumulative, not per-turn
    assert [e["ts"] for e in tl] == ["2026-01-01T00:10:00.000Z", "2026-01-01T00:20:00.000Z", None], tl
    # priced per type (uncached input $5, output (reasoning included) $30, cache_read $0.50 /M) ->
    # grows super-linearly as the cached context balloons (the "later tokens cost more" effect).
    assert abs(tl[0]["cost_usd"] - 0.00575) < 1e-9, tl
    assert abs(tl[1]["cost_usd"] - 0.015) < 1e-9, tl
    assert abs(tl[2]["cost_usd"] - 0.0255) < 1e-9, tl
    assert tl[0]["cost_usd"] < tl[1]["cost_usd"] < tl[2]["cost_usd"], tl
    assert all(e["cost_estimated"] for e in tl), tl  # codex never reports a cost


def test_usage_timeline_claude_accumulates():
    # claude reports per-invocation usage with an authoritative cost -> tokens and cost accumulate.
    log = "\n".join([
        _claude_result(1_000, 200, 500, 100, 0.5),
        RESUME_SENTINEL + " 2026-01-01T00:05:00.000Z",
        _claude_result(2_000, 300, 700, 0, 0.8),
    ])
    tl = usage_timeline(log, "claude-opus-4-8")
    assert [e["total_tokens"] for e in tl] == [1_800, 4_800], tl
    assert abs(tl[0]["cost_usd"] - 0.5) < 1e-9 and abs(tl[1]["cost_usd"] - 1.3) < 1e-9, tl
    assert [e["ts"] for e in tl] == ["2026-01-01T00:05:00.000Z", None], tl
    assert not any(e["cost_estimated"] for e in tl), tl  # reported cost, not estimated


def test_usage_timeline_single_turn_and_empty():
    one = usage_timeline(_codex_turn(1_000, 500, 100, 50), "gpt-5.5")
    assert len(one) == 1 and one[0]["total_tokens"] == 1_100 and one[0]["ts"] is None, one
    assert usage_timeline("", "gpt-5.5") == []


# ------------------------------------------------------- codex session resets (preemption re-seeds)

def _codex_token_count(input_tokens: int, cached: int, output: int, reasoning: int) -> str:
    """A rollout-style token_count event. Reasoning is part of output: total = input + output."""
    return json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": {
            "input_tokens": input_tokens, "cached_input_tokens": cached,
            "output_tokens": output, "reasoning_output_tokens": reasoning,
            "total_tokens": input_tokens + output,
        }}}})


def test_codex_session_reset_sums_per_session_peaks():
    # A preemption RE-SEED starts a NEW codex session (no sentinel written): the cumulative
    # counter resets mid-log. Total = session A's peak + session B's peak — neither the global
    # peak (drops B) nor the sum of every snapshot (multiply-counts within a session).
    log = "\n".join([
        _codex_turn(1_000, 800, 100, 50),      # session A climbing
        RESUME_SENTINEL + " 1",                 # in-place resume: SAME session, counter continues
        _codex_turn(5_000, 4_000, 500, 200),   # session A peak
        _codex_turn(400, 100, 40, 10),          # re-seed: session B starts (counter reset, no sentinel)
        _codex_turn(2_000, 1_500, 200, 80),    # session B peak
    ])
    u = parse_agent_log_multi(log, "gpt-5.5")
    assert u["cache_read_tokens"] == 4_000 + 1_500, u   # A-peak + B-peak, per field
    assert u["input_tokens"] == (5_000 - 4_000) + (2_000 - 1_500), u
    assert u["output_tokens"] == (500 - 200) + (200 - 80) and u["reasoning_tokens"] == 200 + 80, u
    assert u["total_tokens"] == (5_000 + 500) + (2_000 + 200), u
    assert u["cost_estimated"] is True, u


def test_codex_single_session_still_peak():
    # No reset -> identical to the old peak behavior (regression guard for the common case).
    log = "\n".join([
        _codex_turn(1_000, 800, 100, 50),
        RESUME_SENTINEL + " 1",
        _codex_turn(3_000, 2_500, 250, 120),
    ])
    u = parse_agent_log_multi(log, "gpt-5.5")
    assert u["total_tokens"] == 3_000 + 250, u
    assert u["cache_read_tokens"] == 2_500, u


def test_codex_reset_within_single_segment():
    # Reset with NO sentinels at all (single-turn log spanning a re-seed) must also sum.
    log = "\n".join([
        _codex_token_count(10_000, 8_000, 1_000, 500),
        _codex_token_count(300, 100, 30, 10),   # reset
        _codex_token_count(900, 700, 90, 40),
    ])
    u = parse_agent_log_multi(log, "gpt-5.5")
    assert u["total_tokens"] == (10_000 + 1_000) + (900 + 90), u


def test_usage_from_cum_stamps_sessions_and_empty():
    # The submissions.jsonl cum_usage fallback: stamps are session-cumulative; sessions reset at
    # re-seeds; total = sum of per-session peaks. Empty/unusable -> None.
    def stamp(inp, cached, out, reas):
        return {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out,
                "reasoning_output_tokens": reas, "total_tokens": inp + out}
    stamps = [stamp(1_000, 800, 100, 50), stamp(5_000, 4_000, 500, 200),   # session A
              stamp(400, 100, 40, 10), stamp(2_000, 1_500, 200, 80)]       # session B (reset)
    u = usage_from_cum_stamps(stamps, "gpt-5.5")
    assert u["total_tokens"] == (5_000 + 500) + (2_000 + 200), u
    assert u["cache_read_tokens"] == 5_500 and u["cost_usd"] > 0, u
    assert usage_from_cum_stamps([], "gpt-5.5") is None
    assert usage_from_cum_stamps([{"note": "no tokens"}], "gpt-5.5") is None


def test_usage_timeline_stays_cumulative_across_reset():
    # The timeline must never go backwards: after a re-seed the finished session's peak is banked
    # as a base, so the curve keeps climbing (the reports draw these as the cost/token axes).
    log = "\n".join([
        _codex_turn(1_000, 500, 100, 50),                    # session A (total 1100)
        RESUME_SENTINEL + " 2026-01-01T00:10:00.000Z",
        _codex_turn(400, 200, 40, 10),                        # session B after re-seed (total 440)
        RESUME_SENTINEL + " 2026-01-01T00:20:00.000Z",
        _codex_turn(2_000, 1_200, 200, 100),                 # session B climbing (total 2200)
    ])
    tl = usage_timeline(log, "gpt-5.5")
    totals = [e["total_tokens"] for e in tl]
    assert totals == [1_100, 1_100 + 440, 1_100 + 2_200], totals
    assert all(a <= b for a, b in zip(totals, totals[1:])), totals
    costs = [e["cost_usd"] for e in tl]
    assert all(a <= b + 1e-12 for a, b in zip(costs, costs[1:])), costs


# ------------------------------------------------- turns cut off at the deadline (no end-of-turn usage)

def test_codex_reasoning_is_part_of_output():
    # Real numbers from a codex 0.15x rollout: total_tokens = input + output, so reasoning is inside output.
    reading = {"input_tokens": 205_230_459, "cached_input_tokens": 200_484_352, "cache_write_input_tokens": 0,
               "output_tokens": 712_676, "reasoning_output_tokens": 287_742, "total_tokens": 205_943_135}
    u = parse_agent_log_multi(json.dumps({"type": "token_count", "total_token_usage": reading}), "gpt-5.6-sol")
    assert u["total_tokens"] == 205_943_135, u
    assert u["output_tokens"] + u["reasoning_tokens"] == 712_676, u
    expected = round(((205_230_459 - 200_484_352) * 4.0 + 712_676 * 20.0 + 200_484_352 * 0.40) / 1e6, 6)
    assert u["cost_usd"] == expected and u["cost_estimated"] is True, (u["cost_usd"], expected)


def _claude_block(msg_id: str, output: int, cache_read: int, written_1h: int) -> str:
    """One claude stream-json/transcript line: a content block of message `msg_id` with its usage."""
    return json.dumps({"type": "assistant", "message": {
        "id": msg_id, "model": "claude-opus-5-5", "content": [{"type": "text", "text": "x"}],
        "usage": {"input_tokens": 2, "output_tokens": output, "cache_read_input_tokens": cache_read,
                  "cache_creation_input_tokens": written_1h,
                  "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": written_1h}}}})


def test_claude_killed_turn_counts_each_message_once():
    # No `result` line: Claude Code writes one line per content block, each repeating its message's
    # usage. Count each message once; price 1-hour cache writes at the 1-hour rate.
    log = "\n".join([
        _claude_block("msg_A", 8, 11_736, 5_880),      # thinking block
        _claude_block("msg_A", 8, 11_736, 5_880),      # tool_use block of the same message
        _claude_block("msg_B", 49, 17_616, 205),
    ])
    u = parse_agent_log_multi(log, "claude-opus-5-5")
    assert u["num_turns"] == 2 and u["input_tokens"] == 4, u
    assert u["cache_read_tokens"] == 11_736 + 17_616, u
    assert u["cache_creation_tokens"] == u["cache_creation_1h_tokens"] == 5_880 + 205, u
    assert u["output_tokens"] == 8 + 49, u
    expected = round((4 * 4.0 + 57 * 20.0 + 29_352 * 0.20 + 6_085 * 8.0) / 1e6, 6)
    assert u["cost_usd"] == expected and u["cost_estimated"] is True, (u["cost_usd"], expected)


def test_claude_session_file_final_output_replaces_the_log():
    # The stream-json log holds each message's early output count; the transcript holds the final one.
    # The harness keeps the reading that accounts for more and carries its own fields across.
    from agentteams.trial import _prefer_larger_usage

    log = parse_agent_log_multi("\n".join([_claude_block("msg_A", 8, 11_736, 5_880),
                                           _claude_block("msg_A", 8, 11_736, 5_880)]), "claude-opus-5-5")
    log["agent_exit_reason"] = "timeout (killed at budget)"
    transcript = parse_agent_log_multi("\n".join([_claude_block("msg_A", 1_801, 11_736, 5_880)] * 3),
                                       "claude-opus-5-5")
    u = _prefer_larger_usage(log, transcript, "cli_session_files")
    assert u["output_tokens"] == 1_801 and u["num_turns"] == 1, u
    assert u["usage_source"] == "cli_session_files", u
    assert u["agent_exit_reason"] == "timeout (killed at budget)", u
    assert _prefer_larger_usage(transcript, log, "x") is transcript      # never swaps in a smaller total
    assert _prefer_larger_usage(log, None, "x") is log


def _run_cli_usage_script(root, out):
    import os
    import subprocess
    import sys

    from agentteams.trial import CLI_USAGE_PY

    env = dict(os.environ, AGENTTEAMS_CLI_USAGE_PREFIX=str(root))
    proc = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + CLI_USAGE_PY],
                          capture_output=True, text=True, env=env, check=True)
    return proc.stdout


def test_cli_usage_script_reads_claude_sessions(tmp_path):
    proj = tmp_path / "root/.claude/projects/-app"
    proj.mkdir(parents=True)
    (proj / "s2.jsonl").write_text("\n".join([
        json.dumps({"type": "user", "message": {"role": "user", "content": "hi"}}),
        _claude_block("msg_A", 1_801, 11_736, 5_880),
        _claude_block("msg_A", 1_801, 11_736, 5_880),
        "{torn line",
    ]) + "\n")
    (proj / "s1.jsonl.rotated-1700000000").write_text(_claude_block("msg_0", 500, 1_000, 100) + "\n")
    (proj / "s2" / "subagents").mkdir(parents=True)
    (proj / "s2" / "subagents" / "agent-x.jsonl").write_text(_claude_block("msg_S", 70, 0, 0) + "\n")
    out = tmp_path / "logs/agent/cli_usage.jsonl"
    text = _run_cli_usage_script(tmp_path, out)
    assert out.read_text() == text
    u = parse_agent_log_multi(text, "claude-opus-5-5")
    assert u["num_turns"] == 3 and u["output_tokens"] == 1_801 + 500 + 70, u
    assert u["cache_creation_1h_tokens"] == 5_880 + 100, u
    assert u["model"] == "claude-opus-5-5", u


def test_cli_usage_script_reads_codex_rollouts(tmp_path):
    day = tmp_path / "root/.codex/sessions/2026/11/19"
    day.mkdir(parents=True)
    null_info = json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": None}})
    (day / "rollout-2026-11-19T18-00-00-a.jsonl").write_text("\n".join([
        null_info, _codex_token_count(1_000, 800, 100, 50), _codex_token_count(5_000, 4_000, 500, 200)]) + "\n")
    (day / "rollout-2026-11-19T19-00-00-b.jsonl").write_text(      # a later session: the counter restarts
        _codex_token_count(2_000, 1_500, 200, 80) + "\n")
    text = _run_cli_usage_script(tmp_path, tmp_path / "out.jsonl")
    u = parse_agent_log_multi(text, "gpt-5.6-sol")
    assert u["total_tokens"] == (5_000 + 500) + (2_000 + 200), u
    assert u["cost_estimated"] is True and u["cost_usd"] > 0, u
    # no session files at all (an oracle run, or a sandbox without them): empty output, no file
    assert _run_cli_usage_script(tmp_path / "none", tmp_path / "none.jsonl") == ""
    assert not (tmp_path / "none.jsonl").exists()


if __name__ == "__main__":
    import inspect
    import tempfile
    from pathlib import Path

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        if inspect.signature(fn).parameters:   # the tmp_path tests
            with tempfile.TemporaryDirectory() as d:
                fn(Path(d))
        else:
            fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
