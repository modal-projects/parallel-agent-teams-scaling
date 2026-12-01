"""Per-run token and cost accounting.

The agent CLI runs headless in phase 1 and streams JSONL to its durable log
(`agent_output.log`, the container's stdout tee'd to the run Volume). This reads that
log back and sums what the agent spent: tokens by kind, and dollars. Both CLIs are
supported — claude's stream-json and codex's `--json` event stream.

Cost is taken from the CLI when it reports it — claude's final `result` message
carries an authoritative `total_cost_usd` (cache-tier-aware). Otherwise (a timed-out
claude run with no `result`, or any codex run — codex emits tokens but never a cost)
we price the tokens from `MODEL_PRICES` below, flagging the figure as estimated.

Run as a tool to tabulate a results dir:  `python -m agentteams.usage [path]`
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# USD per 1M tokens, keyed by a model-name prefix (longest match wins, so date/
# variant suffixes resolve). `cache_read` is the discounted cached-input rate. `cache_write`
# is the cache-creation rate: for anthropic the 5-minute tier (1.25x input), and
# `cache_write_1h` its 1-hour tier (2x input), which Claude Code uses for its own prompt cache.
# Used only to *estimate* cost when the CLI didn't report one — edit to track pricing.
#   claude: list prices. Opus 5.5 / Sonnet 5.5 checked 2026-11-19; Opus 4.8 / Haiku 4.5
#           verified against real run costUSD (reproduce it to the cent).
#   openai: codex emits tokens but never a cost, so codex cost is always estimated.
#           prices are the OpenAI API list rates (standard, short-context tier);
#           gpt-5.6-sol looked up 2026-09-03. Older rows bill no write fee -> 0.
MODEL_PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-5":   {"input": 4.0,  "output": 20.0, "cache_read": 0.20,  "cache_write": 5.0,
                          "cache_write_1h": 8.0},
    "claude-sonnet-5-5": {"input": 2.0,  "output": 10.0, "cache_read": 0.10,  "cache_write": 2.50,
                          "cache_write_1h": 4.0},
    "claude-opus-4-8":   {"input": 5.0,  "output": 25.0, "cache_read": 0.50,  "cache_write": 6.25,
                          "cache_write_1h": 10.0},
    "claude-sonnet-4-6": {"input": 3.0,  "output": 15.0, "cache_read": 0.30,  "cache_write": 3.75,
                          "cache_write_1h": 6.0},
    "claude-haiku-4-5":  {"input": 1.0,  "output": 5.0,  "cache_read": 0.10,  "cache_write": 1.25,
                          "cache_write_1h": 2.0},
    "gpt-5.6-sol":       {"input": 4.0,  "output": 20.0, "cache_read": 0.40,  "cache_write": 5.0},
    "gpt-5.5":           {"input": 5.0,  "output": 30.0, "cache_read": 0.50,  "cache_write": 0.0},
    "gpt-5.4-mini":      {"input": 0.75, "output": 4.50, "cache_read": 0.075, "cache_write": 0.0},
    "gpt-5.4-nano":      {"input": 0.20, "output": 1.25, "cache_read": 0.02,  "cache_write": 0.0},
    "gpt-5.4":           {"input": 2.50, "output": 15.0, "cache_read": 0.25,  "cache_write": 0.0},
}


@dataclass
class Usage:
    """What one agent run spent. `reported_cost_usd` is the CLI's own figure (None
    if it never emitted one); `cost_usd()` falls back to a priced estimate."""

    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_creation_1h_tokens: int = 0  # the part of cache_creation_tokens written at anthropic's 1-hour rate
    reasoning_tokens: int = 0          # openai reasoning tokens, kept apart from output_tokens; billed as output
    num_turns: int = 0
    reported_cost_usd: float | None = None
    cumulative: bool = False           # codex reports session-cumulative usage that carries across
                                       # `exec resume`; claude reports per-invocation usage. Tells
                                       # parse_agent_log_multi whether resume turns sum or take the peak.
    session_id: str | None = None      # claude: the session a `result` closed, and the tokens its own
    session_tokens: int = 0            # session counter (`modelUsage`) held then. See _own_cost.

    @property
    def total_tokens(self) -> int:
        return (self.input_tokens + self.output_tokens + self.reasoning_tokens
                + self.cache_read_tokens + self.cache_creation_tokens)

    def cost_usd(self) -> float | None:
        return self.reported_cost_usd if self.reported_cost_usd is not None else estimate_cost(self)

    @property
    def cost_estimated(self) -> bool:
        return self.reported_cost_usd is None and self.cost_usd() is not None

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_creation_1h_tokens": self.cache_creation_1h_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "num_turns": self.num_turns,
            "cost_usd": self.cost_usd(),
            "cost_estimated": self.cost_estimated,
        }


def estimate_cost(u: Usage, prices: dict[str, dict[str, float]] = MODEL_PRICES) -> float | None:
    """Price `u`'s tokens from `prices`. None when the model isn't in the table."""
    price = _price_for(u.model, prices)
    if price is None:
        return None
    written_1h = min(u.cache_creation_1h_tokens, u.cache_creation_tokens)
    return round(
        u.input_tokens * price["input"] / 1e6
        + (u.output_tokens + u.reasoning_tokens) * price["output"] / 1e6
        + u.cache_read_tokens * price["cache_read"] / 1e6
        + (u.cache_creation_tokens - written_1h) * price["cache_write"] / 1e6
        + written_1h * price.get("cache_write_1h", price["cache_write"]) / 1e6,
        6,
    )


# Auto-resume writes this line into the agent log between turns (trial.py). Each turn is its own CLI
# invocation, so `parse_agent_log` (which keeps only the *last* cumulative usage) would undercount to
# the final turn alone; `parse_agent_log_multi` splits on it and sums. The value predates the package
# name and stays as is, so the released trajectories of the paper's runs parse with this code.
RESUME_SENTINEL = "===AUTORESEARCH_RESUME_TURN"


def _split_resume_segments(text: str) -> list[str]:
    """Split an accumulated agent log into per-turn segments on the resume sentinel.
    Returns the whole text as one segment when no sentinel is present (the non-resume case)."""
    segments: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith(RESUME_SENTINEL):
            segments.append("\n".join(current))
            current = []
        else:
            current.append(line)
    segments.append("\n".join(current))
    return [s for s in segments if s.strip()] or [""]


def _sentinel_ts(line: str) -> str | None:
    """The sandbox timestamp a resume sentinel carries, or None (older logs wrote no stamp).
    The marker is `<RESUME_SENTINEL> <iso-ts>`; the legacy form was `<RESUME_SENTINEL> ===`."""
    rest = line[len(RESUME_SENTINEL):].strip()
    token = rest.split()[0] if rest else ""
    return token if (token and token[0].isdigit()) else None


def _split_segments_with_ts(text: str) -> tuple[list[str], list[str | None]]:
    """Like `_split_resume_segments` but keeps every segment (no blank-pruning, so indices
    line up with turns) and returns the sentinel timestamp that PRECEDES each segment. Turn 0
    has no preceding sentinel, so stamps[0] is None; stamps[i] is when turn i started ≈ when
    turn i-1 ended."""
    segments: list[str] = []
    stamps: list[str | None] = [None]
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith(RESUME_SENTINEL):
            segments.append("\n".join(current))
            current = []
            stamps.append(_sentinel_ts(line))
        else:
            current.append(line)
    segments.append("\n".join(current))
    return segments, stamps


def _codex_readings(text: str) -> list[dict]:
    """Every codex cumulative-usage payload in log order — `turn.completed.usage` and any
    `total_token_usage` value (token_count events), envelope-agnostic. Raw token dicts."""
    readings: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") == "turn.completed" and isinstance(obj.get("usage"), dict):
            readings.append(obj["usage"])
        for usage in _find_values(obj, "total_token_usage"):
            if isinstance(usage, dict):
                readings.append(usage)
    return readings


def _codex_total(reading: dict) -> int:
    """A reading's comparable total. codex token_count carries `total_tokens` (= input + output;
    reasoning is part of output); the turn.completed usage schema doesn't, so add those two."""
    try:
        if reading.get("total_tokens") is not None:
            return int(reading["total_tokens"])
        return sum(int(reading.get(k) or 0) for k in ("input_tokens", "output_tokens"))
    except (TypeError, ValueError):
        return 0


def _session_peaks(readings: list[dict]) -> list[dict]:
    """Split ORDERED session-cumulative readings into sessions and keep each session's final
    (= peak) reading. Within one codex session the counter only climbs — across `exec resume
    --last` and snapshot-restore too — so a DROP means a NEW session: a preemption re-seed
    started a fresh `codex exec` whose counter restarts from ~0."""
    peaks: list[dict] = []
    prev = None
    for r in readings:
        tot = _codex_total(r)
        if tot <= 0:
            continue
        if prev is None or tot < prev:
            peaks.append(r)      # first reading, or a reset -> a new session begins
        else:
            peaks[-1] = r        # still climbing -> update this session's peak
        prev = tot
    return peaks


def _sum_codex_sessions(peaks: list[dict], model: str | None, *, num_turns: int = 0) -> Usage:
    """Total spend across sessions = the sum of each session's peak reading."""
    combined = Usage(model=model, num_turns=num_turns, cumulative=True)
    for p in peaks:
        u = _from_codex(p, model)
        combined.input_tokens += u.input_tokens
        combined.output_tokens += u.output_tokens
        combined.cache_read_tokens += u.cache_read_tokens
        combined.cache_creation_tokens += u.cache_creation_tokens
        combined.reasoning_tokens += u.reasoning_tokens
    return combined


def usage_from_cum_stamps(stamps: list[dict], model_hint: str | None = None) -> dict | None:
    """Combined usage from ORDERED codex session-cumulative stamps — e.g. the `cum_usage` each
    submissions.jsonl row carries. The authoritative fallback when the agent log has no usage
    events at all: a marathon turn killed at the budget (or preempted) never emits codex's
    end-of-turn usage, so the log parses to zero while the stamps recorded real spend. Sessions
    reset at preemption re-seeds; the total is the sum of per-session peaks (a lower bound —
    spend after a session's last submission isn't captured). None when nothing is usable."""
    peaks = _session_peaks([s for s in stamps if isinstance(s, dict)])
    if not peaks:
        return None
    return _sum_codex_sessions(peaks, model_hint).as_dict()


def _own_cost(u: Usage, prev: Usage | None) -> float | None:
    """What one claude turn cost by itself. `prev` is the last earlier turn with a reported cost.

    Claude Code's `usage` covers one invocation, but its `total_cost_usd` and `modelUsage` can cover
    the whole session: on 2.1.311 a turn resumed with `--continue` reports the cost of every turn so
    far. Summing those figures counted the first of 28 turns 28 times ($11.22 for a $0.71 agent).
    A figure is such a running total when the session counter holds the previous turn's counter plus
    this turn's tokens. Then this turn's cost is the difference from the previous figure."""
    cost = u.cost_usd()
    if (prev is None or u.reported_cost_usd is None or prev.reported_cost_usd is None
            or not u.session_id or u.session_id != prev.session_id or not prev.session_tokens):
        return cost
    if u.session_tokens >= prev.session_tokens + u.total_tokens:
        return max(0.0, u.reported_cost_usd - prev.reported_cost_usd)
    return cost


def parse_agent_log_multi(text: str, model_hint: str | None = None) -> dict:
    """Parse an agent log that may span multiple resume turns and return a combined usage dict.

    How turns combine depends on what the CLI reports:
      * claude emits **per-invocation** usage — each resumed `claude -p --continue` carries only
        that turn's tokens. Tokens SUM. Its `total_cost_usd` is per turn or a running total of the
        session, depending on the CLI version; `_own_cost` gives each turn's own cost, and those SUM.
      * codex emits **session-cumulative** usage — `total_token_usage` keeps climbing across
        `codex exec resume --last`, so within ONE session the largest reading already covers every
        turn (summing per-segment snapshots inflated cost ~50x). But a preemption RE-SEED starts a
        NEW session whose counter resets — writing no resume sentinel — so scan the full log's
        readings, split on drops, and SUM each session's peak. One session degrades to the peak.

    Degrades to a single `parse_agent_log` when there is no resume sentinel."""
    usages = [parse_agent_log(seg, model_hint) for seg in _split_resume_segments(text)]
    usages = [u for u in usages if u.total_tokens or u.num_turns or u.reported_cost_usd is not None]
    if usages and all(u.cumulative for u in usages):  # codex: session-cumulative readings
        model = next((u.model for u in usages if u.model), model_hint)
        peaks = _session_peaks(_codex_readings(text))
        combined = _sum_codex_sessions(peaks, model,
                                       num_turns=sum(u.num_turns for u in usages))
        return combined.as_dict()  # codex reports no cost -> cost_usd() estimates the summed peaks
    if len(usages) <= 1:
        return (usages[0] if usages else Usage(model=model_hint)).as_dict()

    model = next((u.model for u in usages if u.model), model_hint)

    combined = Usage(model=model)  # claude: per-invocation usage -> sum tokens and per-turn cost
    total_cost, any_cost, any_estimated = 0.0, False, False
    reported: Usage | None = None  # the last turn with a reported cost
    for u in usages:
        combined.input_tokens += u.input_tokens
        combined.output_tokens += u.output_tokens
        combined.cache_read_tokens += u.cache_read_tokens
        combined.cache_creation_tokens += u.cache_creation_tokens
        combined.cache_creation_1h_tokens += u.cache_creation_1h_tokens
        combined.reasoning_tokens += u.reasoning_tokens
        combined.num_turns += u.num_turns
        cost = _own_cost(u, reported)
        if u.reported_cost_usd is not None:
            reported = u
        if cost is not None:
            total_cost += cost
            any_cost = True
            any_estimated = any_estimated or u.cost_estimated
    d = combined.as_dict()
    if any_cost:
        d["cost_usd"] = round(total_cost, 6)
        d["cost_estimated"] = any_estimated
    return d


def usage_timeline(text: str, model_hint: str | None = None) -> list[dict]:
    """Cumulative spend at each resume-turn boundary — for plotting cost/tokens over a run.

    The auto-resume sentinel between turns now carries a sandbox timestamp (backends/base.py),
    so splitting on it yields ordered per-turn segments with the wall-clock at which each turn
    ended. For every turn we emit the cumulative usage *through that turn*, priced per token
    type via `estimate_cost` (so the real "later tokens cost more" curve falls out of the
    growing cached-context volume — not a flat per-token rate). codex reports session-cumulative
    usage, so each segment's reading is already the running total; claude reports per-invocation
    usage, so tokens and per-turn cost accumulate.

    Returns `[{turn, ts, total_tokens, cost_usd, cost_estimated, input_tokens, output_tokens,
    cache_read_tokens, cache_creation_tokens, reasoning_tokens}]` ordered by turn. `ts` is the
    moment the turn ended (the next sentinel's stamp); the final turn has no trailing sentinel,
    so its `ts` is None — the caller fills it from the trial's ended_at. Empty list when the log
    carries no usage; a single entry for a non-resume (single-turn) log."""
    segments, stamps = _split_segments_with_ts(text)
    out: list[dict] = []
    running = Usage(model=model_hint)  # claude: per-invocation usage accumulates across turns
    running_cost, any_cost, any_estimated = 0.0, False, False
    reported: Usage | None = None      # claude: the last turn with a reported cost (see _own_cost)
    codex_base = Usage(model=model_hint)   # codex: closed sessions' peaks (preemption re-seeds reset the counter)
    codex_prev: Usage | None = None
    token_fields = ("input_tokens", "output_tokens", "cache_read_tokens",
                    "cache_creation_tokens", "cache_creation_1h_tokens", "reasoning_tokens")
    for i, seg in enumerate(segments):
        u = parse_agent_log(seg, model_hint)
        if not (u.total_tokens or u.num_turns or u.reported_cost_usd is not None):
            continue  # an empty segment (e.g. a trailing sentinel with no further output)
        if u.cumulative:  # codex: this reading spans its SESSION; a drop = a new session started
            if codex_prev is not None and u.total_tokens < codex_prev.total_tokens:
                for f in token_fields:  # bank the finished session's peak so the curve stays cumulative
                    setattr(codex_base, f, getattr(codex_base, f) + getattr(codex_prev, f))
            codex_prev = u
            eff = Usage(model=u.model or model_hint, cumulative=True,
                        **{f: getattr(codex_base, f) + getattr(u, f) for f in token_fields})
            cumulative, cost = eff, eff.cost_usd()
            estimated = eff.cost_estimated
        else:  # claude: sum tokens and per-turn cost
            for field in token_fields:
                setattr(running, field, getattr(running, field) + getattr(u, field))
            running.model = running.model or u.model
            turn_cost = _own_cost(u, reported)
            if u.reported_cost_usd is not None:
                reported = u
            if turn_cost is not None:
                running_cost += turn_cost
                any_cost = True
                any_estimated = any_estimated or u.cost_estimated
            cumulative = running
            cost = round(running_cost, 6) if any_cost else None
            estimated = any_estimated
        out.append({
            "turn": i + 1,
            "ts": stamps[i + 1] if i + 1 < len(stamps) else None,  # this turn's end ≈ next start
            "total_tokens": cumulative.total_tokens,
            "input_tokens": cumulative.input_tokens,
            "output_tokens": cumulative.output_tokens,
            "cache_read_tokens": cumulative.cache_read_tokens,
            "cache_creation_tokens": cumulative.cache_creation_tokens,
            "reasoning_tokens": cumulative.reasoning_tokens,
            "cost_usd": cost,
            "cost_estimated": estimated,
        })
    return out


def parse_agent_log(text: str, model_hint: str | None = None) -> Usage:
    """Sum token usage from an agent log (claude stream-json or codex --json), or from the CLI's
    own session files (claude's transcript, codex's rollout token_count events).

    claude: prefer the final `result` message (carries an authoritative cost),
    else sum per-message `assistant` usage. codex: take the last cumulative
    usage payload from either `turn.completed.usage` or `total_token_usage`
    (token_count) events (codex reports no cost -> estimated).
    Zeros if nothing is recognized (oracle runs). `model_hint` (the agent's
    declared model) is a fallback when the log doesn't name the model itself."""
    result = None
    assistants: list[tuple[str | None, str | None, dict]] = []
    codex_usage: dict | None = None
    codex_model: str | None = None
    codex_turns = 0
    opencode_steps: list[tuple[dict, object]] = []  # opencode --format json: per-step (tokens, cost)
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = obj.get("type")
        if kind == "result":  # claude final
            result = obj
        elif kind == "assistant":  # claude, one line per content block of an API message
            msg = obj.get("message", {}) or {}
            if msg.get("usage"):
                assistants.append((msg.get("id"), msg.get("model"), msg["usage"]))
        elif kind == "turn.completed" and isinstance(obj.get("usage"), dict):
            codex_usage = obj["usage"]  # current codex --json schema
            codex_turns += 1
        elif kind == "step_finish":  # opencode --format json: per-step token usage on step_finish
            tok = (obj.get("part") or {}).get("tokens")
            if isinstance(tok, dict):
                opencode_steps.append((tok, (obj.get("part") or {}).get("cost")))
        for usage in _find_values(obj, "total_token_usage"):  # codex token_count, envelope-agnostic
            codex_usage = usage  # cumulative; last one wins
        codex_model = _find_openai_model(obj) or codex_model

    if result is not None:
        return _hint(_from_result(result), model_hint)
    if assistants:
        return _hint(_from_assistants(assistants), model_hint)
    if codex_usage is not None:
        return _hint(_from_codex(codex_usage, codex_model, num_turns=codex_turns), model_hint)
    if opencode_steps:
        return _hint(_from_opencode(opencode_steps), model_hint)
    return Usage(model=model_hint)


def _hint(usage: Usage, model_hint: str | None) -> Usage:
    if usage.model is None:
        usage.model = model_hint
    return usage


def _from_result(obj: dict) -> Usage:
    u = obj.get("usage", {}) or {}
    return Usage(
        model=_primary_model(obj.get("modelUsage")),
        input_tokens=int(u.get("input_tokens", 0)),
        output_tokens=int(u.get("output_tokens", 0)),
        cache_read_tokens=int(u.get("cache_read_input_tokens", 0)),
        cache_creation_tokens=int(u.get("cache_creation_input_tokens", 0)),
        cache_creation_1h_tokens=_written_1h(u),
        num_turns=int(obj.get("num_turns", 0)),
        reported_cost_usd=_opt_float(obj.get("total_cost_usd")),
        session_id=obj.get("session_id"),
        session_tokens=sum(int(m.get(k) or 0) for m in (obj.get("modelUsage") or {}).values() if isinstance(m, dict)
                           for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")),
    )


def _written_1h(u: dict) -> int:
    """Cache-creation tokens claude wrote at the 1-hour rate (its usage breaks writes down by TTL)."""
    return int((u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0)


def _from_assistants(items: list[tuple[str | None, str | None, dict]]) -> Usage:
    """Sum claude's per-message usage when no `result` line closed the turn (a turn the deadline killed;
    or a session transcript). Claude Code writes one line per content block, each carrying its
    message's usage, so each message id counts once. Its input and cache counts repeat on every line;
    output_tokens can grow (the stream-json log holds an early count, the transcript the final one),
    so keep the largest."""
    per_message: dict[str, tuple[str | None, dict]] = {}
    for i, (msg_id, model, u) in enumerate(items):
        key = msg_id or f"#{i}"
        kept = per_message.get(key)
        if kept is None or int(u.get("output_tokens") or 0) >= int(kept[1].get("output_tokens") or 0):
            per_message[key] = (model, u)
    agg = Usage(num_turns=len(per_message))
    models: Counter[str] = Counter()
    for model, u in per_message.values():
        if model and model != "<synthetic>":   # claude's own error placeholders carry no usage
            models[model] += 1
        agg.input_tokens += int(u.get("input_tokens") or 0)
        agg.output_tokens += int(u.get("output_tokens") or 0)
        agg.cache_read_tokens += int(u.get("cache_read_input_tokens") or 0)
        agg.cache_creation_tokens += int(u.get("cache_creation_input_tokens") or 0)
        agg.cache_creation_1h_tokens += _written_1h(u)
    agg.model = models.most_common(1)[0][0] if models else None
    return agg  # no result line -> reported_cost_usd stays None (cost_usd() estimates)


def _from_codex(total: dict, model: str | None, *, num_turns: int = 0) -> Usage:
    """Map codex's cumulative usage onto Usage.

    Codex `input_tokens` already includes the cached subset (and any cache writes), so split
    them out. `output_tokens` already includes `reasoning_output_tokens` (codex's total_tokens is
    input + output), so keep the reasoning part apart: output + reasoning is then the true output.
    """
    input_total = int(total.get("input_tokens") or 0)
    cached = int(total.get("cached_input_tokens") or 0)
    written = int(total.get("cache_write_input_tokens") or 0)
    output = int(total.get("output_tokens") or 0)
    reasoning = int(total.get("reasoning_output_tokens") or 0)
    return Usage(
        model=model,
        input_tokens=max(0, input_total - cached - written),  # claude-style: uncached input at full rate
        cache_read_tokens=cached,           # cached input at the discounted rate
        cache_creation_tokens=written,
        output_tokens=max(0, output - reasoning),
        reasoning_tokens=reasoning,
        num_turns=num_turns,
        cumulative=True,  # this payload is the running session total, not just this turn's spend
    )  # codex reports no cost -> reported_cost_usd stays None (cost_usd() estimates)


def _from_opencode(steps: list[tuple[dict, object]]) -> Usage:
    """Sum opencode `run --format json` per-step usage (each step_finish.part.tokens).

    Each step is one LLM call billed on its own; usage is per-step, NOT session-cumulative
    (verified: `run --continue` re-emits no prior steps), so steps SUM and `cumulative` stays
    False — parse_agent_log_multi/usage_timeline then sum across resume turns like claude.
    opencode already separates uncached `input` from `cache.read` (claude-style), so no split.
    `cost` is 0 for custom providers (the GLM endpoint) -> leave reported_cost_usd None so
    cost_usd() estimates from the price table instead of reporting a bogus $0."""
    agg = Usage(num_turns=len(steps))
    cost, have_cost = 0.0, False
    for tok, c in steps:
        cache = tok.get("cache") or {}
        agg.input_tokens += int(tok.get("input") or 0)
        agg.output_tokens += int(tok.get("output") or 0)
        agg.reasoning_tokens += int(tok.get("reasoning") or 0)
        agg.cache_read_tokens += int(cache.get("read") or 0)
        agg.cache_creation_tokens += int(cache.get("write") or 0)
        if isinstance(c, (int, float)) and c > 0:
            cost += float(c)
            have_cost = True
    if have_cost:
        agg.reported_cost_usd = round(cost, 6)
    return agg


def _primary_model(model_usage: dict | None) -> str | None:
    """The model that did the bulk of the work — the one with the largest costUSD."""
    if not model_usage:
        return None
    return max(model_usage, key=lambda k: (model_usage[k] or {}).get("costUSD", 0) or 0)


def _find_values(obj, key: str):
    """Yield every value stored under `key` anywhere in a nested dict/list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            else:
                yield from _find_values(v, key)
    elif isinstance(obj, list):
        for item in obj:
            yield from _find_values(item, key)


def _find_openai_model(obj) -> str | None:
    """Best-effort: the last OpenAI-looking model name under any `model` key."""
    found = None
    for value in _find_values(obj, "model"):
        if isinstance(value, str) and value.startswith(("gpt-", "o1", "o3", "o4", "codex")):
            found = value
    return found


def _price_for(model: str | None, prices: dict[str, dict[str, float]]) -> dict[str, float] | None:
    if not model:
        return None
    # longest matching prefix wins: "gpt-5.3-codex" beats "gpt-5", and date/variant
    # suffixes (e.g. "claude-haiku-4-5-20251001") still resolve.
    key = max((k for k in prices if model.startswith(k)), key=len, default=None)
    return prices[key] if key else None


def _opt_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Tool: tabulate a results dir (or a single agent.log)
# --------------------------------------------------------------------------- #


def _iter_logs(path: Path):
    if path.is_file():
        yield path.parent.name, path
    else:
        for log in sorted(path.rglob("agent_output.log")):
            # <trial>/agent_logs/agent/agent_output.log -> name = the trial dir (3 levels up)
            name = log.parents[2].name if len(log.parents) >= 3 else log.parent.name
            yield name, log


def _report(path: Path) -> int:
    rows = [(name, parse_agent_log(log.read_text(encoding="utf-8", errors="replace")))
            for name, log in _iter_logs(path)]
    if not rows:
        print(f"no agent_output.log found under {path}")
        return 1

    print(f"{'trial':52}  {'model':16}  {'input':>10}  {'output':>9}  {'cache_rd':>10}  {'cost':>10}")
    print("-" * 116)
    total_tokens, total_cost = 0, 0.0
    for name, u in rows:
        cost = u.cost_usd()
        total_tokens += u.total_tokens
        total_cost += cost or 0.0
        cost_str = "—" if cost is None else f"${cost:,.4f}{'*' if u.cost_estimated else ''}"
        print(f"{name[:52]:52}  {(u.model or '—')[:16]:16}  {u.input_tokens:>10,}  "
              f"{u.output_tokens:>9,}  {u.cache_read_tokens:>10,}  {cost_str:>10}")
    print("-" * 116)
    print(f"{'TOTAL':52}  {len(rows):<16}  {'':10}  {'':9}  {total_tokens:>10,}  ${total_cost:,.4f}")
    print("\n* estimated from MODEL_PRICES (no cost reported — e.g. timed-out run)")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    raise SystemExit(_report(target))
