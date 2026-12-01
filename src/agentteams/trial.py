"""One agent's run on one task: the two-container boundary.

Two containers: an **agent** sandbox and a **verifier**. The verifier is up for the whole run: it
serves the judge the agent scores itself against during the run (toggle: `judge_during_trial`) and is
where the final grade runs.

Phase 1 runs the agent with environment/* in /app (never tests/). Auto-resume keeps the agent working
until its time budget is spent: an agent CLI does one turn and exits, often long before the budget,
so the harness re-runs it in place (same /app, same session). Only the declared artifact and the
agent's submission log cross the boundary. Phase 2 then runs the *pristine* tests/test.sh **inside
the verifier** (which the agent never had a shell in) against the crossed artifact, writing
/logs/verifier/reward.txt. The reported score *is* that file — the harness never parses a score
format.

`run_trial` is one parallel agent (team size 1). team.py runs k agent phases side by side, sharing a
channel.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import signal
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .agents.cli_agent import INSTRUCTION_PATH, RESUME_PROMPT_PATH, Agent
from .agents.prompt import compose_time_instruction, resume_instruction
from .backends.base import Backend, Mount, url_hosts
from .stores import layout
from .stores.base import RunStore
from .stores.local import LocalRunStore
from .task import Task, Trial
from .usage import (
    RESUME_SENTINEL,
    parse_agent_log_multi,
    usage_from_cum_stamps,
    usage_timeline,
)

SUBMISSIONS = "/logs/agent/submissions.jsonl"
AGENT_OUTPUT_LOG = "/logs/agent/agent_output.log"  # durable (Volume) codex trace — every turn tees here
REPORT = "/app/report.md"  # agent's own "what I tried" note — crosses into the pool, NOT the verifier

# Usage from the agent CLI's own session files. AGENT_OUTPUT_LOG gets a turn's final usage only when the
# turn ends (claude's `result` line, codex's `turn.completed`). A turn the deadline or STOP kills has
# neither: the log then misses most of that turn's output tokens (claude) or all of its tokens (codex).
# Both CLIs also write a session file as they go: claude a transcript with each API message's final
# usage, codex a rollout with cumulative token_count events. CLI_USAGE_PY copies only the usage out of
# those files, in the shapes usage.parse_agent_log reads, to stdout and to CLI_USAGE_LOG (on the Volume).
# The harness runs it once when the agent phase ends. Rotated claude sessions (*.jsonl.rotated-*) and
# subagent sessions are included; claude message ids repeat across files and are counted once.
CLI_USAGE_LOG = "/logs/agent/cli_usage.jsonl"
CLI_USAGE_PY = r"""
import glob, json, os
# PREFIX lets the tests run this against a synthetic session tree; empty in a sandbox.
PREFIX = os.environ.get("AGENTTEAMS_CLI_USAGE_PREFIX", "")
rows = []
for path in sorted(glob.glob(PREFIX + "/root/.claude/projects/**/*.jsonl*", recursive=True),
                   key=os.path.getmtime):
    with open(path, errors="replace") as fh:
        for line in fh:
            if '"usage"' not in line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            msg = obj.get("message") if isinstance(obj, dict) else None
            if obj.get("type") == "assistant" and isinstance(msg, dict) and msg.get("usage"):
                rows.append({"type": "assistant", "message": {k: msg.get(k) for k in ("id", "model", "usage")}})
for path in sorted(glob.glob(PREFIX + "/root/.codex/sessions/**/rollout-*.jsonl", recursive=True)):  # time order
    with open(path, errors="replace") as fh:
        for line in fh:
            if "total_token_usage" not in line:
                continue
            try:
                info = (json.loads(line).get("payload") or {}).get("info") or {}
            except (ValueError, AttributeError):
                continue
            if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                rows.append({"type": "token_count", "total_token_usage": info["total_token_usage"]})
text = "".join(json.dumps(r) + "\n" for r in rows)
if text:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write(text)
print(text, end="")
"""
SHIM_PATH = Path(__file__).resolve().parent / "services" / "verifier_shim.py"

# Auto-resume: an agent CLI does one turn and exits,
# often far short of its budget. When the backend keeps the sandbox alive (Modal), re-run the
# agent in place — same /app, same session — until the budget is (nearly) spent.
RESUME_ENABLED = os.environ.get("AGENTTEAMS_RESUME", "1").strip().lower() not in ("0", "false", "no", "")
# The time-budget prompt ("do not stop until X from now") makes some agents *sleep-pad* to the
# deadline instead of exiting — which starves auto-resume (it only fires on an early exit). Set
# AGENTTEAMS_TIME_BUDGET_PROMPT=0 for resume-driven budget use: let the agent finish, then
# resume re-engages it with a "keep going, try something new" prompt instead of sleeping.
TIME_BUDGET_PROMPT = os.environ.get("AGENTTEAMS_TIME_BUDGET_PROMPT", "1").strip().lower() not in ("0", "false", "no", "")
RESUME_MARGIN_S = int(os.environ.get("AGENTTEAMS_RESUME_MARGIN_S", "120"))   # stop resuming this close to the deadline
# Runaway/no-op guard, NOT a budget knob. Keep it equal for parallel agents and team members: a cap of
# 60 once ended most parallel agents on the short-turn tasks hours before their budget while team
# members (cap 600) ran the full 12 h, which biased the comparison. 600 lets the deadline end a run.
RESUME_MAX_TURNS = int(os.environ.get("AGENTTEAMS_RESUME_MAX_TURNS", "600"))  # cap total turns (runaway/no-op guard)
RESUME_MIN_TURN_S = int(os.environ.get("AGENTTEAMS_RESUME_MIN_TURN_S", "20"))  # floor on a turn before the next (anti-hammer)
# A process killed IN PLACE (kernel OOM-killer / SIGKILL) leaves the sandbox + /app + CLI session
# alive on Modal, so we CAN resume — and a fresh process resets the accumulated RAM that triggered the
# OOM. We bound consecutive killed turns so a config that OOMs every time can't burn the whole budget.
RESUME_MAX_CRASHES = int(os.environ.get("AGENTTEAMS_RESUME_MAX_CRASHES", "3"))
# Wedged-agent breaker. A turn that dies on arrival (session-reload context overflow, a 4xx, an auth
# failure) exits in seconds and the resume loop immediately launches another one, so the agent burns
# its whole budget achieving nothing (observed: ~600 consecutive ~11 s turns). A turn shorter than the
# anti-hammer floor did no real work by definition, so N of them BACK TO BACK means wedged, not fast.
RESUME_MAX_FAST_TURNS = int(os.environ.get("AGENTTEAMS_RESUME_MAX_FAST_TURNS", "20"))
RESUME_AFTER_KILL_NOTE = (
    "**Your previous run was terminated mid-execution (exit 137 — most likely the kernel out-of-memory "
    "killer; the container has a hard memory cap).** Your workspace, session, and best submission so far "
    "are intact. This turn, prefer a MORE memory-efficient configuration — e.g. a smaller batch / "
    "activation footprint, fewer dataloader workers, and free large tensors you no longer need — so the "
    "run completes instead of being killed again."
)

# Preemption-restart: a GPU sandbox can be RECLAIMED whole (preemption / infra) — `sandbox_alive` False,
# /app + CLI session gone (NOT recoverable in place like an OOM). When enabled, the harness snapshots the
# sandbox FS at turn boundaries and, on a preemption, recreates a fresh sandbox FROM the latest snapshot
# (so `codex resume --last` continues with full memory) or — if no snapshot exists yet — re-seeds a fresh
# session from the durable Volume record (fallback). Off by default for a parallel agent; every team member
# opts in (team.run_team passes preempt_restart=True).
PREEMPT_RESTART = os.environ.get("AGENTTEAMS_PREEMPT_RESTART", "0").strip().lower() not in ("0", "false", "no", "")
RESUME_MAX_RESTARTS = int(os.environ.get("AGENTTEAMS_RESUME_MAX_RESTARTS", "8"))   # cap whole-sandbox restarts
SNAPSHOT_EVERY_S = int(os.environ.get("AGENTTEAMS_SNAPSHOT_EVERY_S", "1800"))      # min wall-secs between boundary snapshots
# Stall watchdog: a hung GPU job can wedge a node so hard the agent makes NO progress and even
# `exec` into it times out — so neither OOM-resume (needs exit 137) nor preemption-restart (needs the
# sandbox GONE) fires, and the agent is stranded burning GPU (observed: 2-4h frozen). The watchdog reads a
# progress_probe HOST-SIDE (no exec, so it works on a wedged node) and, if its value stops increasing for
# STALL_TIMEOUT_S while the sandbox is alive, calls h.stop() — which turns the hang into a normal
# whole-sandbox loss the preemption-restart path already recovers (recreate + re-seed from the Volume best).
# The probe must count COMPLETED WORK (team.py counts completed tool calls), NOT raw log bytes:
# a hung agent keeps emitting idle narration (log grows) while completing nothing, so a byte signal is
# defeated by chatter. The threshold sits above any healthy quiet stretch (a long training run can go
# 30 min with no completions) so a legitimately busy agent is not restarted. Opt-in (team.py passes it).
STALL_TIMEOUT_S = int(os.environ.get("AGENTTEAMS_STALL_TIMEOUT_S", "2400"))        # no completed work this long -> wedged
STALL_CHECK_INTERVAL_S = int(os.environ.get("AGENTTEAMS_STALL_CHECK_INTERVAL_S", "300"))  # how often the watchdog probes
# Harness STOP flag (layout.STOP_FILE at the run-store root, written by hand or by a watcher — e.g. the
# problem got solved and every further agent-hour is wasted). run_agent_phase polls
# RunStore.stop_requested() at this cadence; once set, the running CLI turn is killed in place, no
# resume fires, the phase ends as a "timeout" (the deadline is now) and the normal final grade runs on
# whatever was submitted. usage.stopped_early=true marks such trials.
STOP_CHECK_INTERVAL_S = int(os.environ.get("AGENTTEAMS_STOP_CHECK_INTERVAL_S", "60"))
# --- Session rotation (every claude resume turn) ------------------------------------------------
# `claude --continue` does NOT resume the live, compacted context. It rehydrates the session file
# from the last compaction boundary forward, and that tail grows without bound on tool-heavy tasks.
# Once it exceeds the model window every turn 400s with "automatic compaction failed" — compacting
# would have to send the same oversized tail. Measured on a long formalization run: the LIVE context
# never left 134-167k tokens across 2052 calls while the on-disk tail reached 1.3 MB / 389k tokens.
#
# Detection is REACTIVE rather than a byte threshold on purpose: bytes-per-token varies too much
# between tasks to predict the cliff (kda survived a 1.1 MB tail that any threshold low enough to
# catch carleson's 1.3 MB would have tripped). So we try --continue, and only if it dies FAST with
# the overflow signature do we rotate: seed a brand-new session from the last compaction summary —
# which the CLI already wrote, and which is the one thing that cannot be regenerated once we are
# over the window — on the same, untouched /app.
#
# The same wedge hits ordinary 12 h runs: 7/200 Qwen3.8-27B agents (262,144-token window) died when the CLI's auto-compaction request — the full context plus a 64k output budget —
# overflowed ("Requested token count exceeds the model's maximum context length"). Every later
# `--continue` then failed in seconds until RESUME_MAX_FAST_TURNS ended the agent. The shim now
# shrinks max_tokens on that error (sandbox_tools/anthropic_shim.py), which fixes the common case. When that
# cannot help (the input alone is over the window), _resume_turn_command rotates the session as below.
# Both wordings: sglang's input-only overflow, and its input + max_tokens overflow.
ROTATE_SIGNATURES = ("is longer than the model's context length",
                     "exceeds the model's maximum context length")
ROTATE_MAX_TURN_S = int(os.environ.get("AGENTTEAMS_ROTATE_MAX_TURN_S", "180"))
# Rotation on in-place resume turns (claude agents only; see _resume_turn_command).
# On by default. Set AGENTTEAMS_ROTATE_ON_OVERFLOW=0 to restore the old behaviour, where the wedge
# breaker ends the agent.
ROTATE_ON_OVERFLOW = os.environ.get("AGENTTEAMS_ROTATE_ON_OVERFLOW", "1").strip().lower() not in ("0", "false", "no", "")

SESSION_ROTATE_PY = r"""
import glob, json, os, time
# PREFIX lets the harness test this end-to-end against a synthetic session tree; empty in a sandbox.
PREFIX = os.environ.get("AGENTTEAMS_ROTATE_PREFIX", "")
APP = PREFIX + "/app"
cands = [f for f in glob.glob(PREFIX + "/root/.claude/projects/*/*.jsonl")
         if not os.path.basename(f).startswith("agent-")]   # agent-*.jsonl are subagent sessions
if not cands:
    raise SystemExit("rotate: no session file found - leaving the agent alone")
sess = max(cands, key=os.path.getmtime)
summary = ""
with open(sess, errors="replace") as fh:
    for line in fh:
        if "isCompactSummary" not in line:
            continue
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except Exception:
            continue
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        if isinstance(content, str) and content.strip():
            summary = content          # keep the LAST summary in the file
print("rotate: %s (%d bytes), recovered summary of %d chars"
      % (os.path.basename(sess), os.path.getsize(sess), len(summary)), flush=True)
orig = APP + "/.instruction.orig"
if not os.path.exists(orig):        # pristine copy, so repeated rotations never stack handoffs
    with open(APP + "/instruction.md", errors="replace") as a, open(orig, "w") as b:
        b.write(a.read())
base = open(orig, errors="replace").read()
handoff = summary or ("(No compaction summary was recoverable. Re-read your workspace files to "
                      "reconstruct what you have already done before changing anything.)")
with open(APP + "/HANDOFF.md", "w") as fh:
    fh.write(handoff)
NL = chr(10)
header = NL.join([
    "", "", "---", "",
    "## Continuing a long run - read this first", "",
    "You have already worked on this task for a long time. The conversation itself could not be "
    "carried across, but ALL of your work is intact on disk exactly as you left it. Below is your "
    "own summary of the session so far. Read it, inspect the current state of your files before "
    "changing anything, and continue from where you stopped - do not start over, and do not redo "
    "work the summary says is already done.", "", "",
])
with open(APP + "/instruction.md", "w") as fh:
    fh.write(base.rstrip() + header + handoff + NL)
os.replace(sess, sess + ".rotated-%d" % int(time.time()))   # so --continue cannot find it again
print("rotate: seeded a fresh session; /app is unchanged", flush=True)
"""
# Dependency-free in-sandbox kill (no procps on the task images): scan /proc cmdlines for the CLI
# invocation and SIGKILL matches. The bracket trick keeps the pattern from matching its own carrier;
# the pattern DELIBERATELY matches the `bash -lc "codex exec … | tee …"` wrapper too, so the whole
# turn pipeline dies and h.wait() observes a killed (137) turn — killing only the CLI would surface
# as tee's CLEAN exit (no pipefail). Used by the STOP flag.
AGENT_KILL_CMD = ["bash", "-c", r"""
killed=""
for d in /proc/[0-9]*; do
  p="${d#/proc/}"
  [ "$p" = "$$" ] && continue
  c="$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)" || continue
  if printf '%s' "$c" | grep -qE 'codex [e]xec|claude [-]p'; then
    kill -9 "$p" 2>/dev/null && killed="$killed $p"
  fi
done
echo "killed:${killed:- none}"
"""]
SNAPSHOT_TIMEOUT_S = int(os.environ.get("AGENTTEAMS_SNAPSHOT_TIMEOUT_S", "300"))   # snapshot_filesystem timeout (GPU may be slow)
RESEED_AFTER_PREEMPT_NOTE = (
    "**Your previous sandbox was reclaimed by the infrastructure (preemption) before a snapshot could "
    "be taken, so this is a FRESH session.** Your full submission history is saved on the durable "
    "volume at /logs/agent/submissions.jsonl, and the exact code behind every scored submission is at "
    "/logs/agent/runs/<submission_uuid>.<ext>. Start by reviewing that history, copy your best "
    "submission's code back to your solution file, re-submit it to confirm, then continue improving "
    "from there."
)
def _task_resume_prompt(task: Task) -> str:
    """A task may ship its own `resume_prompt.md` (the 'keep going' nudge for auto-resume turns)
    next to its instruction.md — used when the default (which names /app/solution.py + submit.sh)
    doesn't fit. Falls back to the shared default template."""
    custom = task.root / "resume_prompt.md"
    if custom.exists():
        return custom.read_text(encoding="utf-8")
    return resume_instruction()


# Extra hostnames every offline sandbox may reach, comma-separated (an escape hatch for a service the
# env scan below cannot see; empty by default).
EGRESS_EXTRA = [h.strip() for h in os.environ.get("AGENTTEAMS_EGRESS_ALLOW", "").split(",") if h.strip()]


def agent_egress(task: Task, agent: Agent, env: dict) -> list[str] | None:
    """The only hosts an agent sandbox may reach, or None for open internet.

    Offline by default (2026-10-19): the instruction-level "no internet" rule was not enforced and
    agents broke it (formalization agents cloned the upstream proofs). What an agent legitimately
    needs is exactly the URLs the harness hands it — JUDGE_URL (the verifier tunnel), BUS_URL, the
    model endpoint (ANTHROPIC_SHIM_UPSTREAM, a secret) — plus its CLI's own API host."""
    if getattr(agent, "internet", False) or getattr(task, "internet", False):
        return None
    hosts = url_hosts([*env.values(), *agent.secrets().values()])
    hosts |= set(getattr(agent, "egress_hosts", lambda: [])())
    hosts |= set(EGRESS_EXTRA)
    return sorted(hosts - {"localhost", "127.0.0.1"})


def _config_hash(task: Task, agent: Agent) -> str:
    blob = json.dumps({"task": task.id, "agent": agent.spec()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _cum_stamps(subs_text: str | None) -> list[dict]:
    """The cum_usage stamp from each submissions.jsonl row, in file (= time) order."""
    stamps: list[dict] = []
    for line in (subs_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            cu = json.loads(line).get("cum_usage")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(cu, dict):
            stamps.append(cu)
    return stamps


def _prefer_larger_usage(usage: dict, other: dict | None, source: str) -> dict:
    """Keep whichever of two usage readings accounts for more tokens; both are lower bounds of true
    spend. `usage_source` records where a replacing total came from. Harness-recorded fields the
    parser doesn't know (resume/restart counts, exit reason) are carried over."""
    if not other or (other.get("total_tokens") or 0) <= ((usage or {}).get("total_tokens") or 0):
        return usage
    other = dict(other, usage_source=source)
    for k, v in (usage or {}).items():
        other.setdefault(k, v)
    return other


def _prefer_stamped_usage(usage: dict, subs_text: str | None, model: str | None) -> dict:
    """Cross-check log-parsed usage against per-submission cum_usage stamps; keep whichever
    accounts more. codex only reports usage at end-of-turn, so a marathon turn killed at the
    deadline leaves the log without its usage event — the trial total then silently misses
    everything since the last completed turn (observed: a full final hour of spend invisible).
    Submission rows that carry the codex session rollout's cumulative usage keep counting
    through that final turn."""
    try:
        stamped = usage_from_cum_stamps(_cum_stamps(subs_text), model)
    except Exception:  # noqa: BLE001 — accounting cross-check, never load-bearing
        return usage
    return _prefer_larger_usage(usage, stamped, "submission_stamps")


def _cli_session_usage(h, agent: Agent) -> dict | None:
    """Usage from the agent CLI's own session files (CLI_USAGE_PY), also saved to CLI_USAGE_LOG on the
    Volume. None when the agent is not a CLI agent, the files hold no usage, or the sandbox can't run it."""
    if getattr(agent, "cli", None) not in ("claude", "codex"):
        return None
    try:
        text = h.exec(["python3", "-c", f"OUT = {CLI_USAGE_LOG!r}\n" + CLI_USAGE_PY],
                      timeout_s=120).stdout or ""
    except Exception:  # noqa: BLE001 — accounting cross-check, never load-bearing
        return None
    return parse_agent_log_multi(text, agent.spec().get("model")) if text.strip() else None


def _volume_usage(run_store: RunStore, paths, agent: Agent, usage: dict) -> dict:
    """Re-derive the trial-total usage from the DURABLE volume copies (agent_output.log, the CLI
    session-file copy, submissions.jsonl stamps). h.logs()/exec can read back empty after a long
    agent run — unreadable-at-teardown sandboxes zeroed trial totals — while /logs always reaches
    the volume. Best-effort: any failure returns the usage that came in, never fails the trial."""
    try:
        # Re-deriving usage would drop the harness-recorded fields (resume count, restart
        # counts, why phase 1 ended); carry them across so they stay visible.
        carry = {k: usage[k] for k in
                 ("num_resume_turns", "agent_turns", "agent_exit_code", "agent_exit_reason",
                  "preempt_restarts", "stopped_early")
                 if k in (usage or {})}
        ao = run_store.read_text(f"{paths.agent_logs_rel}/agent/agent_output.log")
        if ao and ao.strip():
            usage = parse_agent_log_multi(ao, agent.spec().get("model"))
            usage.update(carry)  # parser counts codex turns, not resumes — keep our values
        cli = run_store.read_text(f"{paths.agent_logs_rel}/agent/{Path(CLI_USAGE_LOG).name}")
        if cli and cli.strip():
            usage = _prefer_larger_usage(
                usage, parse_agent_log_multi(cli, agent.spec().get("model")), "cli_session_files")
        return _prefer_stamped_usage(
            usage, run_store.read_text(f"{paths.agent_logs_rel}/agent/submissions.jsonl"),
            agent.spec().get("model"))
    except Exception:  # noqa: BLE001 — observability, not load-bearing
        return usage


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def _read_reward(reward_txt: Path) -> float:
    """A nan reward is no grade at all, so it reads as 0. Clamping it would not:
    every nan comparison is False, so `min(1.0, nan)` returns 1.0 and a failed
    grade would be recorded as a perfect run."""
    try:
        reward = float(reward_txt.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0.0
    return max(0.0, min(1.0, reward)) if math.isfinite(reward) else 0.0


def _read_score(reward_json: Path) -> float | None:
    """The task's real metric, or None when the grade produced no score. Never fabricated
    from reward: a made-up 0.0 reads as a perfect result on min-direction tasks. A
    non-finite score is likewise no score — carrying nan through would poison every
    aggregate that touches the column."""
    try:
        data = json.loads(reward_json.read_text(encoding="utf-8"))
        score = data.get("score")
        if score is None:
            return None
        score = float(score)
        return score if math.isfinite(score) else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _finite_or_none(value: object) -> object:
    """Drop a non-finite number to None. Same reasoning as _read_score: nan is not a
    measurement, and it silently reads as a win in any comparison it takes part in."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_reward_json(reward_json: Path) -> dict:
    try:
        data = json.loads(reward_json.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _agent_tag(task: Task) -> str:
    return f"agentteams-agent/{task.id.replace('/', '__')}"


def _verifier_tag(task: Task) -> str:
    v = task.verifier
    if v is not None and v.image_tag:
        return f"agentteams-verifier/{v.image_tag}"  # per-task judge image (edgebench)
    return f"agentteams-verifier/{task.source}"


def prebuild(task: Task, backend: Backend) -> None:
    """Build the images a trial needs (idempotent — skips if they exist).

    Call this for each unique task before a parallel fan-out: workers share image
    tags (e.g. every task of a benchmark shares the verifier tag), and two concurrent
    `docker build -t <same-tag>` calls would race. Prebuilding sequentially makes
    `run_trial`'s own build calls no-ops.
    """
    backend.build(_agent_tag(task), str(task.environment))
    v = task.verifier
    if v is not None and v.image_context is not None:
        backend.build(_verifier_tag(task), v.image_context, dockerfile=v.dockerfile)


def _await_verifier_ready(verifier, url: str, *, timeout_s: int = 90) -> bool:
    """Poll an in-container health URL until the grader can actually run. Returns False on timeout
    (the caller warns, doesn't abort: the final grade + captured container log then show what failed).
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if verifier.exec(["curl", "-fsS", "-o", "/dev/null", url], timeout_s=10).exit_code == 0:
            return True
        time.sleep(2)
    return False


_NOOP = lambda _label: None  # noqa: E731 — default progress sink


def agent_judge_env(task: Task, verifier, *, judge_on: bool) -> dict | None:
    """The env that points an agent at its judge: the tunnel to its own verifier. None when the judge
    is off for this agent."""
    if not judge_on:
        return None
    if verifier is not None and task.verifier is not None:
        return {"JUDGE_URL": verifier.url(task.verifier.port)}
    return None


def start_verifier(
    task: Task,
    backend: Backend,
    *,
    net,
    verifier_logs: Path,
    judge_on: bool,
    verifier_log_mounts: list[Mount] | None = None,
    phase: Callable[[str], None] = _NOOP,
):
    """Bring up the verifier container (serves the in-trial judge + hosts the final grade).

    One per graded agent: `run_trial` starts one, and team.py one per graded member. Returns the
    handle, or None when the task has no verifier.
    """
    v = task.verifier
    if v is None:
        return None
    if v.image_context is None:
        verifier_image = _agent_tag(task)
    else:
        phase("building verifier")
        backend.build(_verifier_tag(task), v.image_context, dockerfile=v.dockerfile)
        verifier_image = _verifier_tag(task)
    vmounts = [
        (str(task.tests_dir), "/tests", True),
        *(verifier_log_mounts or [(str(verifier_logs), "/logs/verifier")]),
        *v.mounts,
    ]
    if v.mode == "shared":
        vmounts.append((str(SHIM_PATH), "/judge_shim.py", True))
    phase("starting verifier")
    serve_env = dict(v.serve_env)
    # The verifier runs agent-submitted code (kernels, Lean builds), so it gets the same offline rule:
    # nothing outbound except URLs in its own env.
    verifier_egress = None if getattr(task, "internet", False) else sorted(url_hosts(serve_env.values()) | set(EGRESS_EXTRA))
    verifier = backend.start(
        verifier_image,
        v.serve_cmd or [],
        files=vmounts,
        ports=[v.port],  # exposed so peers reach it (Modal needs it for the tunnel url())
        env=serve_env,
        network=net,
        aliases=v.aliases if judge_on else [],  # agent can't resolve "judge" when off
        resources=task.verifier_resources,  # None -> backend default
        egress=verifier_egress,
    )
    try:
        if v.ready_url:
            phase("waiting for verifier")
            if not _await_verifier_ready(verifier, v.ready_url):
                print(f"  WARNING: verifier not ready at {v.ready_url} — grading may fail "
                      f"(see verifier_container.log)")
    except BaseException:
        verifier.stop()   # the caller never receives this handle, so nothing else could stop it
        raise
    return verifier


def _exit_reason(exit_code: int | None, *, oom: bool = False, timed_out: bool = False) -> str:
    """Human-readable account of why a phase-1 turn ended, from its process exit code.

    The exit code is the single most decisive signal for telling an OOM-kill apart from a clean
    finish, a graceful stop, or a budget timeout. `128 + N` means the process was killed by signal N:
      137 = SIGKILL — the kernel OOM-killer, or an external/Modal-preemption kill. Uncatchable, so
            the process leaves NO stderr trace and emits no graceful agent-side error event.
      134 = SIGABRT — an in-process abort (e.g. a node/V8 'JavaScript heap out of memory').
      139 = SIGSEGV.
    A clean agent finish is 0; a budget timeout records None (the harness killed it at the deadline).
    """
    if timed_out:
        return "timeout (killed at budget)"
    if exit_code is None:
        return "no exit code recorded"
    if exit_code == 0:
        return "clean exit (0)"
    if oom:
        return f"OOM-killed (exit {exit_code}; container OOMKilled flag set)"
    if exit_code > 128:
        sig = exit_code - 128
        try:
            name = signal.Signals(sig).name
        except ValueError:
            name = f"signal {sig}"
        if sig == signal.SIGKILL:
            return f"killed by {name} (exit {exit_code}) — kernel OOM-killer or external/preemption kill"
        if sig == signal.SIGABRT:
            return f"killed by {name} (exit {exit_code}) — in-process abort (often heap OOM)"
        return f"killed by {name} (exit {exit_code})"
    return f"nonzero exit ({exit_code})"


def _push_resume_prompt(h, text: str) -> None:
    """Overwrite the live sandbox's RESUME_PROMPT_PATH so the NEXT resume turn reads `text`.

    The resume command re-reads `/app/.resume_prompt.md` each turn (`$(cat …)` for codex, stdin for
    claude), so pushing a fresh file here changes what the next turn reads (the OOM nudge).
    Best-effort: a failed push just leaves the prior prompt in place."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(text)
            tmp = f.name
        h.cp_in(tmp, RESUME_PROMPT_PATH)
    except Exception:  # noqa: BLE001 — injection is opportunistic, never load-bearing
        pass
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _sandbox_alive(h) -> bool:
    """True iff the sandbox itself is still up (only the exec'd agent process died). On Modal a
    process killed IN PLACE (kernel OOM-killer / SIGKILL) leaves the sandbox + /app + CLI session
    alive — so we can `resume` into it — whereas a whole-sandbox loss (preemption/infra) cannot be
    resumed (its filesystem is gone) and needs a fresh sandbox. Best-effort: unknown -> treat as not
    alive (the conservative choice — don't resume into something that may be gone). A handle the
    harness itself stop()ped (`_mark_harness_stopped`) reads as gone at once."""
    if getattr(h, "harness_stopped", False):
        return False
    try:
        return bool(h.exit_detail().get("sandbox_alive")) if hasattr(h, "exit_detail") else False
    except Exception:  # noqa: BLE001
        return False


def _mark_harness_stopped(h) -> None:
    """Record that the harness stop()ped this sandbox on purpose (the stall watchdog). For a while
    after stop(), Modal still reports the sandbox as running while it shuts down. A resume in that
    window raised "Modal Sandbox is shutting down.", which read as a bug on a live sandbox and was
    re-raised, so the member was recorded `error` with no grade (observed: 24 of 66 members in one
    pilot). A marked handle reads as gone, so the preemption-restart path recovers it instead."""
    try:
        h.harness_stopped = True
    except Exception:  # noqa: BLE001 — a handle that refuses attributes keeps the old behavior
        pass


def _run_agent_turns(backend, h, agent, task, *, budget: int, phase, resume_prompt_text: str = "",
                     max_turns: int | None = None, on_boundary=None,
                     stop_event: threading.Event | None = None) -> tuple[bool, int, int | None]:
    """Drive phase-1 turns in one live container until the time budget is (nearly) spent.

    Turn 0 is already running on `h`; this waits it out, then — when the backend keeps the sandbox
    alive after a turn exits (Modal) and the agent exposes a resume command (the oracle does not) —
    re-runs the agent in place (`h.resume`) so an agent that "finishes" early (OR is killed in place)
    keeps working in the same /app/session until the deadline. Returns (timed_out, turns, last_exit),
    where last_exit is None on a timeout.

    Resume fires after a turn that either (a) exited cleanly (0) or (b) was KILLED IN PLACE while the
    sandbox survived — kernel OOM-killer / SIGKILL (exit 137). For (b) a fresh process also resets the
    accumulated RAM that triggered the OOM, and the agent is nudged (RESUME_AFTER_KILL_NOTE) toward a
    lighter config. A whole-sandbox loss (preemption, `_sandbox_alive` False) is NOT resumable here —
    its /app is gone; run_agent_phase's restart path handles it. Consecutive killed turns are bounded
    by RESUME_MAX_CRASHES so a config that OOMs every time can't burn the whole budget.

    `max_turns` overrides RESUME_MAX_TURNS (default 600).
    `on_boundary(h, turn) -> None` (optional): called at each turn boundary while the sandbox is still
    alive (clean exit OR in-place OOM) — preemption-restart uses it to snapshot the FS so a later
    whole-sandbox loss can be recovered.
    `stop_event` (optional): the harness STOP flag (run_agent_phase's poller sets it after killing the
    turn in place). Once set this returns timed_out=True immediately — no resume — so the caller grades
    what exists, exactly as at the deadline.
    """
    cap = RESUME_MAX_TURNS if max_turns is None else max_turns
    deadline = time.monotonic() + budget
    remaining = lambda: int(deadline - time.monotonic())  # noqa: E731
    killed = lambda code: code not in (0, None)  # noqa: E731 — nonzero, non-timeout exit = killed/crashed
    stopped = lambda: stop_event is not None and stop_event.is_set()  # noqa: E731 — harness STOP flag

    timed_out = h.wait(budget)
    last_exit = h.exit_code  # None on timeout
    turns = 1
    if stopped():
        return True, turns, last_exit  # STOP: the deadline is now — no resume, grade what exists
    if killed(last_exit):
        print(f"  turn {turns} ended: exit={last_exit} sandbox_alive={_sandbox_alive(h)}")
    # Resumable when the turn did not time out AND it either exited cleanly OR was killed in place
    # (sandbox still alive). A killed turn-0 (OOM) is recovered.
    resumable = not timed_out and (last_exit == 0 or (killed(last_exit) and _sandbox_alive(h)))
    crashes = 1 if killed(last_exit) else 0
    fast_turns = 0   # consecutive sub-RESUME_MIN_TURN_S turns (see RESUME_MAX_FAST_TURNS)
    if on_boundary and not timed_out and _sandbox_alive(h):
        on_boundary(h, turns)  # snapshot after turn 0 (FS quiescent, sandbox up) for preemption-restart
    if (RESUME_ENABLED and getattr(backend, "supports_resume", False)
            and hasattr(agent, "resume_command") and resumable):
        resume_cmd = _resume_turn_command(agent, task)   # rotates on a context overflow (claude)
        while (remaining() > RESUME_MARGIN_S and turns < cap
               and crashes < RESUME_MAX_CRASHES and not stopped()):
            if killed(last_exit):
                # The turn we resume FROM was killed in place: prepend the OOM nudge for this turn.
                _push_resume_prompt(h, RESUME_AFTER_KILL_NOTE + "\n\n" + resume_prompt_text)
            phase(f"resuming agent (turn {turns + 1})")
            turn_start = time.monotonic()
            try:
                h.resume(resume_cmd)
            except Exception as exc:  # noqa: BLE001
                # The sandbox can vanish between the aliveness read and the resume exec (observed: "Modal
                # Sandbox is shutting down" — a whole-sandbox kill landing right after turn 0). Treat it as
                # the sandbox loss it is so the caller grades what exists instead of crashing the trial.
                if not _sandbox_alive(h):
                    print(f"  resume failed, sandbox gone ({type(exc).__name__}: {exc}) — ending the agent phase")
                    break
                raise
            timed_out = h.wait(remaining())
            last_exit = h.exit_code
            turns += 1
            if killed(last_exit):
                print(f"  turn {turns} ended: exit={last_exit} sandbox_alive={_sandbox_alive(h)}")
            if stopped():
                return True, turns, last_exit  # STOP flag landed on this turn — end here, grade what exists
            if timed_out:
                break  # used the full budget
            if killed(last_exit):
                if not _sandbox_alive(h):
                    break  # whole sandbox gone (preemption) — can't resume this sandbox; /app is lost
                crashes += 1  # killed in place (OOM) — resumable, but bound consecutive failures
            else:
                crashes = 0  # a clean turn clears the crash streak
            if on_boundary and _sandbox_alive(h):
                on_boundary(h, turns)  # snapshot this boundary (throttled inside) for preemption-restart
            if time.monotonic() - turn_start < RESUME_MIN_TURN_S:
                fast_turns += 1
                if fast_turns >= RESUME_MAX_FAST_TURNS:
                    print(f"  {fast_turns} consecutive turns under {RESUME_MIN_TURN_S}s — the agent is "
                          f"wedged (no real work fits in that time), not fast; ending the agent phase")
                    phase(f"wedged: {fast_turns} no-op turns — ending early")
                    break
                time.sleep(RESUME_MIN_TURN_S)  # anti-hammer: a no-op turn shouldn't spin the API
            else:
                fast_turns = 0   # a turn that did real work clears the streak
    return timed_out, turns, last_exit


def run_agent_phase(
    task: Task,
    agent: Agent,
    backend: Backend,
    *,
    net,
    tdir: Path,
    agent_logs: Path,
    artifacts: Path,
    agent_timeout_s: int | None,
    judge_on: bool,
    agent_log_mounts: list[Mount] | None = None,
    instruction_override: str | None = None,
    extra_env: dict | None = None,
    extra_file_mounts: list | None = None,
    resume_prompt: str | None = None,
    max_turns: int | None = None,
    preempt_restart: bool | None = None,
    progress_probe: Callable[[], int | None] | None = None,
    stall_timeout_s: int | None = None,
    reseed_note: str | None = None,
    stop_requested: Callable[[], bool] | None = None,
    phase: Callable[[str], None] = _NOOP,
) -> tuple[str, dict, dict]:
    """Run the agent (phase 1) and export the crossing artifacts. Returns (status, usage, crossed).

    The agent image is assumed already built. `extra_env`/`extra_file_mounts` carry a team member's
    wiring (AGENT_ID, BUS_URL, the forum or orchestrator tool); `instruction_override` lets the caller
    own the prompt (a team member's role note). The time-budget line is appended here so every agent
    sees the enforced budget.

    `preempt_restart` (Modal): snapshot the sandbox at turn boundaries and, when the whole sandbox is
    lost (preemption), recreate it from the latest snapshot — or, before any snapshot exists, start a
    fresh session whose prompt is `reseed_note` + the instruction. `progress_probe` arms the stall
    watchdog (it needs preempt_restart to recover).

    `stop_requested() -> bool` (optional): the harness STOP flag (RunStore.stop_requested — a STOP file
    at the run root). Polled every STOP_CHECK_INTERVAL_S in a daemon thread; once True the running turn
    is killed in place (AGENT_KILL_CMD, re-issued each poll while the sandbox lives) and the phase ends
    as a timeout — the deadline is now — so the caller's final grade runs on what was submitted.
    """
    agent_env = dict(task.agent_env)
    if not judge_on:
        agent_env.pop("JUDGE_URL", None)  # no endpoint handed to the agent when off
    agent_env.update(extra_env or {})
    extra_mounts = list(agent.extra_mounts(task))
    # Become the sole owner of the instruction mount so the time-budget prompt is included for both
    # parallel agents and team members.
    base_instruction = instruction_override if instruction_override is not None else task.instruction
    if TIME_BUDGET_PROMPT:
        instruction = compose_time_instruction(
            base_instruction, time_budget_s=agent_timeout_s or task.agent_timeout_s,
        )
    else:
        instruction = base_instruction.rstrip() + "\n"  # resume-driven: no sleep-to-deadline nudge
    (tdir / "instruction.md").write_text(instruction, encoding="utf-8")
    # The "keep going" prompt for auto-resume turns is mounted unconditionally (harmless when
    # resume is off / unsupported); the loop below only reads it on Modal.
    resume_prompt_body = resume_prompt or _task_resume_prompt(task)
    (tdir / ".resume_prompt.md").write_text(resume_prompt_body, encoding="utf-8")
    extra_mounts = [m for m in extra_mounts if m[1] not in (INSTRUCTION_PATH, RESUME_PROMPT_PATH)]
    extra_mounts.append((str(tdir / "instruction.md"), INSTRUCTION_PATH, True))
    extra_mounts.append((str(tdir / ".resume_prompt.md"), RESUME_PROMPT_PATH, True))
    agent_mounts = [
        *task.workspace,
        *extra_mounts,
        *(extra_file_mounts or []),
        *(agent_log_mounts or [(str(agent_logs), "/logs")]),
    ]
    egress = agent_egress(task, agent, agent_env)
    # Offline: the CLI install needs the internet, so it moves into a cached image layer.
    image_cmds = agent.image_commands() if (egress is not None and hasattr(agent, "image_commands")) else []

    def _start_from_snap(snapshot):
        """Start a sandbox FROM a filesystem snapshot and continue the prior CLI session inside it
        (preemption-restart). The snapshot already carries /app, the installed CLI and the session
        dir, so only the Volume mounts are re-attached; the resume command is wrapped so the
        turn-boundary sentinel lands in the durable log in the same shell."""
        rc = " ".join(shlex.quote(c) for c in agent.resume_command(task))
        boundary = (f'printf "\\n%s %s\\n" {shlex.quote(RESUME_SENTINEL)} '
                    f'"$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" >> {AGENT_OUTPUT_LOG} 2>/dev/null || true; ')
        return backend.start_from_snapshot(
            snapshot, ["sh", "-lc", boundary + "exec " + rc], files=agent_mounts,
            env=agent_env, network=net, secrets=agent.secrets(), resources=task.resources, egress=egress)

    h = backend.start(
        _agent_tag(task),
        agent.command(task),
        files=agent_mounts,
        env=agent_env,
        network=net,
        secrets=agent.secrets(),
        resources=task.resources,
        egress=egress,
        image_commands=image_cmds,
    )
    h_ref = [h]            # mutable handle cell so the stall watchdog always sees the CURRENT sandbox
    stall_stop = threading.Event()
    stop_event = threading.Event()   # set by the STOP-flag poller; read by _run_agent_turns + the loop below
    # try/finally so an exception mid-phase (e.g. a Modal poll hiccup during a long run, or a
    # host-side log write failure) can never leak the agent sandbox — a leaked GPU sandbox would bill
    # until MODAL_SANDBOX_TIMEOUT (24h). oom_killed()/logs()/export() must still run before stop().
    try:
        phase("running agent")
        budget = agent_timeout_s or task.agent_timeout_s
        # Preemption-restart (opt-in; Modal only): snapshot the FS at turn boundaries and, on a
        # whole-sandbox loss, recreate FROM the latest snapshot (the CLI resume reattaches its session)
        # or — before any snapshot exists — re-seed a fresh session from the durable Volume record.
        restart_on = (
            (PREEMPT_RESTART if preempt_restart is None else preempt_restart)
            and getattr(backend, "supports_resume", False)
            and hasattr(backend, "start_from_snapshot")
        )
        deadline_mono = time.monotonic() + budget
        snap_cell = [None]          # latest snapshot Image; None until the first boundary snapshot
        last_snap = [float("-inf")]  # wall-clock of the last snapshot (so the FIRST boundary always snapshots)

        def on_boundary(handle, turn):
            now = time.monotonic()
            if now - last_snap[0] < SNAPSHOT_EVERY_S or not hasattr(handle, "snapshot_filesystem"):
                return
            try:
                snap_cell[0] = handle.snapshot_filesystem(SNAPSHOT_TIMEOUT_S)
                last_snap[0] = now
                phase(f"snapshot taken (turn {turn})")
            except Exception as exc:  # noqa: BLE001 — a failed snapshot just leaves the prior one in place
                print(f"  snapshot_filesystem failed (turn {turn}): {exc}")

        boundary = on_boundary if restart_on else None

        # Stall watchdog (opt-in: needs a progress_probe AND restart capability to recover). Reads the
        # probe HOST-SIDE; if it stops increasing for `stall` while the sandbox is alive, the agent is
        # wedged (a hung job even exec can't reach) — stop() the sandbox so the preemption-restart loop
        # below recreates + re-seeds it. Runs in a daemon thread; reads only the mutable handle cell so
        # it always targets the current sandbox across restarts.
        watchdog_on = bool(progress_probe and restart_on)

        def _stall_watchdog():
            stall = stall_timeout_s or STALL_TIMEOUT_S
            last_size, last_growth = -1, time.monotonic()
            while not stall_stop.wait(STALL_CHECK_INTERVAL_S):
                try:
                    size = progress_probe()
                except Exception:  # noqa: BLE001 — a flaky probe never kills a healthy agent
                    size = None
                if size is None:
                    continue
                if size > last_size:
                    last_size, last_growth = size, time.monotonic()
                    continue
                if time.monotonic() - last_growth >= stall:
                    cur = h_ref[0]
                    frozen_min = int((time.monotonic() - last_growth) / 60)
                    try:
                        alive = _sandbox_alive(cur) if cur is not None else False
                    except Exception:  # noqa: BLE001
                        alive = False
                    if alive:
                        print(f"  stall watchdog: no completed work for ~{frozen_min}m, sandbox alive -> "
                              f"stop() to force a preemption-restart")
                        phase(f"stall watchdog: no progress for ~{frozen_min}m — restarting wedged sandbox")
                        _mark_harness_stopped(cur)   # before stop(): the main loop may read it at once
                        try:
                            cur.stop()
                        except Exception as exc:  # noqa: BLE001
                            print(f"  stall watchdog: stop() failed: {exc}")
                    last_size, last_growth = -1, time.monotonic()  # grace window for the restart to come up

        if watchdog_on:
            threading.Thread(target=_stall_watchdog, name="stall-watchdog", daemon=True).start()

        def _stop_poller():
            """Poll the run store's STOP flag; on the first sighting kill the live turn in place and keep
            re-killing every poll (a resume racing the first kill would otherwise run a whole new turn)."""
            while not stall_stop.wait(STOP_CHECK_INTERVAL_S):
                try:
                    if not stop_event.is_set() and not stop_requested():
                        continue
                except Exception as exc:  # noqa: BLE001 — a flaky store read never stops a healthy agent
                    print(f"  stop poller: read failed ({exc})")
                    continue
                first = not stop_event.is_set()
                stop_event.set()
                cur = h_ref[0]
                if first:
                    print("  STOP flag seen at the run root — ending the agent phase now (grading what exists)")
                    phase("STOP flag — ending agent phase, grading what exists")
                try:
                    r = cur.exec(AGENT_KILL_CMD, timeout_s=60)
                    print(f"  stop poller: {(r.stdout or '').strip() or r.stderr}")
                except Exception as exc:  # noqa: BLE001
                    print(f"  stop poller: kill exec failed ({exc}); stopping the sandbox instead")
                    try:
                        cur.stop()
                    except Exception:  # noqa: BLE001
                        pass

        if stop_requested is not None:
            threading.Thread(target=_stop_poller, name="stop-poller", daemon=True).start()

        def _recreate(old_h, snapshot, reseed_text):
            """Replace the (dead or to-be-terminated) handle with a fresh one: recreate FROM `snapshot`
            and resume the CLI session (full memory), or — when there is no snapshot — start a fresh
            session whose instruction.md is `reseed_text` (points the agent at its durable record)."""
            try:
                old_h.stop()  # release the old handle / force a still-running marathon turn to end
            except Exception:  # noqa: BLE001
                pass
            if snapshot is not None:
                return _start_from_snap(snapshot)
            (tdir / "instruction.md").write_text(reseed_text, encoding="utf-8")
            return backend.start(
                _agent_tag(task), agent.command(task), files=agent_mounts,
                env=agent_env, network=net, secrets=agent.secrets(), resources=task.resources,
                egress=egress, image_commands=image_cmds)

        total_turns, restarts = 0, 0
        while True:
            seg = int(deadline_mono - time.monotonic())
            try:
                timed_out, turns, last_exit = _run_agent_turns(
                    backend, h, agent, task, budget=seg, phase=phase,
                    resume_prompt_text=resume_prompt_body, max_turns=max_turns,
                    on_boundary=boundary, stop_event=stop_event)
            except Exception as exc:  # noqa: BLE001
                # A Modal op inside the turn (resume/exec/snapshot) can raise when the sandbox is
                # reclaimed mid-turn — preemption that lands OUTSIDE h.wait() (the only self-guarded
                # call). If the sandbox is gone, treat the raise as a whole-sandbox loss so the restart
                # path below recovers it, instead of letting it crash the whole agent phase. A raise
                # while the sandbox is still ALIVE is a genuine bug — re-raise so it isn't masked.
                if restart_on and not _sandbox_alive(h):
                    print(f"  turn raised on a vanished sandbox ({type(exc).__name__}: {exc}) — "
                          f"treating as preemption")
                    timed_out, turns, last_exit = False, 0, 137
                else:
                    raise
            total_turns += turns
            if stop_event.is_set():
                timed_out = True   # harness STOP: the deadline is now — no restart logic, grade below
                break
            near_deadline = (deadline_mono - time.monotonic()) <= RESUME_MARGIN_S
            # Preemption = a killed turn whose whole sandbox is GONE (not an in-place OOM, which
            # _run_agent_turns already recovers). A sandbox the stall watchdog stopped is a whole-sandbox
            # loss whatever the turn returned: the wait can time out, or see exit 0, while the sandbox is
            # still shutting down. Restart only while there is budget + headroom left.
            preempted = restart_on and (getattr(h, "harness_stopped", False) or (
                last_exit not in (0, None) and not timed_out and not _sandbox_alive(h)))
            if preempted and restarts < RESUME_MAX_RESTARTS and not near_deadline:
                restarts += 1
                have_snap = snap_cell[0] is not None
                print(f"  preemption detected (exit {last_exit}, sandbox gone) — restart "
                      f"{restarts}/{RESUME_MAX_RESTARTS} via {'snapshot' if have_snap else 'volume re-seed'}")
                phase(f"preemption — restarting (attempt {restarts}, {'snapshot' if have_snap else 're-seed'})")
                h = _recreate(h, snap_cell[0], (reseed_note or RESEED_AFTER_PREEMPT_NOTE) + "\n\n" + instruction)
                h_ref[0] = h   # keep the stall watchdog pointed at the live sandbox
                continue
            break  # near the deadline, or an unrecoverable/clean end
        turns = max(1, total_turns)
        if restarts:
            phase(f"agent ran {turns} turn(s) across {restarts + 1} sandbox(es) ({restarts} preemption restart(s))")
        # A turn-0 failure with NO recovery is a real failure; otherwise the last turn either ran to
        # the deadline (timeout — budget used) or stopped cleanly (success). A turn-0 OOM/SIGKILL is
        # RECOVERED in-place by _run_agent_turns (the sandbox survives), so it shows up as turns>1
        # rather than a turn-1 failure; only a turn-0 kill that could not be resumed (sandbox gone /
        # resume disabled) stays turns==1. A later resume-turn crash after real work is left as success
        # — the /app solution still grades. oom_killed() (local: the authoritative docker OOMKilled
        # flag; Modal: always False — read the exit code instead) must run before h.stop().
        oom = bool(turns == 1 and last_exit and not timed_out and h.oom_killed())
        if timed_out:
            status = "timeout"
        elif turns == 1 and last_exit:  # non-zero, non-None → crashed on the first turn
            status = "oom" if oom else "error"
        else:
            status = "success"
        # SINGLE source of truth: the durable, Volume-backed agent_output.log — cumulative across ALL
        # turns and restarts (the agent tees every turn there, append) WITH per-turn sentinels. Read it
        # for usage; fall back to the live entrypoint log only if the durable read is empty/fails (e.g.
        # the final sandbox was preempted).
        agent_log = ""
        try:
            agent_log = h.exec(["cat", AGENT_OUTPUT_LOG]).stdout or ""
        except Exception:  # noqa: BLE001 — never fail the trial over a log read
            pass
        if not agent_log.strip():
            agent_log = h.logs()
        usage = parse_agent_log_multi(agent_log, agent.spec().get("model"))  # tokens + cost across resume turns
        # A turn the deadline or STOP killed wrote no end-of-turn usage to that log; the CLI's own
        # session files still count it.
        usage = _prefer_larger_usage(usage, _cli_session_usage(h, agent), "cli_session_files")
        if turns > 1:
            usage["num_resume_turns"] = turns - 1
        if restarts:
            usage["preempt_restarts"] = restarts
        # Why phase 1 ended — captured for EVERY trial so a crash is diagnosable without a forensic
        # dig. The exit code is the decisive signal (137 = SIGKILL/OOM-or-preemption, 134 = in-process
        # abort, 0 = clean, None = budget timeout); see _exit_reason. Recorded on `usage` so it flows
        # to results.jsonl, and — on any nonzero exit — dumped with a log tail to a durable
        # agent_crash.json beside the trial logs.
        usage["agent_turns"] = turns
        usage["agent_exit_code"] = last_exit
        usage["agent_exit_reason"] = _exit_reason(last_exit, oom=oom, timed_out=timed_out)
        if stop_event.is_set():
            usage["stopped_early"] = True   # harness STOP flag ended this phase before its budget
            usage["agent_exit_reason"] = "harness STOP flag (ended early) — " + usage["agent_exit_reason"]
        if last_exit and not timed_out:
            detail = h.exit_detail() if hasattr(h, "exit_detail") else {}
            # sandbox_alive (Modal): True -> the agent PROCESS was killed in place (OOM-killer);
            # False -> the whole sandbox/worker went down (preemption/infra).
            if detail.get("sandbox_alive") is False:
                usage["agent_exit_reason"] += " [sandbox terminated -> preemption/infra]"
            elif detail.get("sandbox_alive") is True:
                usage["agent_exit_reason"] += " [sandbox still alive -> process-level OOM-kill]"
            print(f"  agent phase-1 ended: turn {turns} — {usage['agent_exit_reason']} (status={status})")
            try:
                (tdir / "agent_crash.json").write_text(json.dumps({
                    "turn": turns,
                    "exit_code": last_exit,
                    "reason": usage["agent_exit_reason"],
                    "status": status,
                    "oom_killed_flag": oom,
                    "exit_detail": detail,
                    "log_tail": "\n".join((agent_log or "").splitlines()[-40:]),
                }, indent=2), encoding="utf-8")
            except Exception:  # noqa: BLE001 — diagnostics must never fail the trial
                pass
        # Per-turn cumulative usage over the run, keyed by the resume sentinel's sandbox timestamp —
        # places each submission's cumulative cost/tokens on the run timeline. Best-effort.
        try:
            timeline = usage_timeline(agent_log, agent.spec().get("model"))
            if timeline:
                (tdir / layout.USAGE_TIMELINE).write_text(
                    "".join(json.dumps(entry) + "\n" for entry in timeline), encoding="utf-8")
        except Exception:  # noqa: BLE001 — observability artifact, not load-bearing
            pass
        # REPORT is exported but never copied into the verifier — it never informs the grade. The
        # submission log is only a transient crossing input for the final grader; its durable source of
        # truth is agent_logs/agent/submissions.jsonl.
        crossed = h.export([task.artifact, REPORT], str(artifacts))
        crossing = tdir / ".crossing"
        crossed.update(h.export([SUBMISSIONS], str(crossing)))
        # Accounting cross-check: the submit tooling stamps cum_usage on each submission row;
        # when the final turn was killed at the deadline those stamps account for spend the log
        # never saw. Uses the just-exported crossing copy (best-effort).
        if crossed.get(SUBMISSIONS):
            try:
                subs_text = Path(crossed[SUBMISSIONS]).read_text(encoding="utf-8")
            except OSError:
                subs_text = None
            usage = _prefer_stamped_usage(usage, subs_text, agent.spec().get("model"))
    finally:
        stall_stop.set()   # stop the watchdog before teardown so it can't stop() a sandbox we're done with
        h.stop()
    return status, usage, crossed


def final_grade(
    verifier,
    task: Task,
    *,
    crossed: dict,
    verifier_logs: Path,
    tdir: Path,
) -> tuple[float, float | None, bool, dict]:
    """Phase 2 — run the PRISTINE tests/test.sh inside `verifier` against the crossed artifact.

    The agent never had a shell in `verifier`, so the grade is untamperable. Returns
    (reward, score, ok); `ok` is False when no reward file appeared (caller marks it error).
    """
    verifier.exec(["mkdir", "-p", "/logs/agent", "/logs/verifier"])  # /logs/verifier: no host
    # bind-mount on Modal, so the grader's dir must exist in-container before test.sh runs.
    # The agent's LAST in-trial self-check may still be running (the agent deadline doesn't
    # wait for it), and every self-check writes /logs/verifier/reward.{txt,json} — a straggler
    # racing the pristine grade leaves a stale/partial reward for the read below (observed
    # 2026-08-25 mlsbench smoke: row reward 0.0 while the straggler's 0.379 landed on the
    # volume after). Kill stragglers and clear old reward files so the read can only see THIS
    # grade's output; a final grade that then writes nothing fails loud (ok=False -> error).
    if task.source == "kernelbench":
        # GPU workers/compiler children run in independent process groups; killing
        # test.sh alone leaves them competing with final-grade timing.
        cancelled = verifier.exec(["python3", "/tests/cancel.py"], timeout_s=30)
        if cancelled.exit_code:
            raise RuntimeError(f"Could not stop previous GPU evaluation: {cancelled.stderr}")
    verifier.exec(["bash", "-c",
                   "pkill -f '/tests/test.sh' 2>/dev/null; sleep 1; "
                   "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json"])
    if task.artifact in crossed:
        verifier.cp_in(crossed[task.artifact], task.artifact)
    else:
        verifier.exec(["rm", "-f", task.artifact])  # no stale in-trial submission grades
    if SUBMISSIONS in crossed:
        verifier.cp_in(crossed[SUBMISSIONS], SUBMISSIONS)
    exec_env = {**task.verifier_env, "JUDGE_URL": f"http://127.0.0.1:{task.verifier.port}"}
    result = verifier.exec(["bash", "/tests/test.sh"], env=exec_env, timeout_s=task.verifier_timeout_s)
    (tdir / "verifier.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    # Capture the verifier container's own logs (go-judge startup etc.) so a sandbox failure
    # is visible instead of silently scoring 0.
    (tdir / "verifier_container.log").write_text(verifier.logs(), encoding="utf-8")
    # Pull the score files out of the verifier. On local the /logs/verifier bind-mount already
    # surfaced them on the host; on Modal there is no bind-mount, so this explicit cross is the
    # only way they reach `verifier_logs`. Idempotent on local (same file).
    verifier.export(["/logs/verifier/reward.txt", "/logs/verifier/reward.json"], str(verifier_logs))
    reward_txt = verifier_logs / "reward.txt"
    ok = reward_txt.exists()
    reward = _read_reward(reward_txt)
    reward_data = _read_reward_json(verifier_logs / "reward.json")
    score = _read_score(verifier_logs / "reward.json")
    return reward, score, ok, reward_data


def rotate_wrapper(resume_cmd: str, fresh_cmd: str, log: str = AGENT_OUTPUT_LOG,
                   rotate_py: str = "/tmp/_rotate.py") -> str:
    """Shell that runs `resume_cmd`, and rotates to a fresh session if IT died on rehydration.

    Both arguments are already shell-quoted command strings. The shape matters:
      * we cannot `exec` the CLI — the whole point is to outlive it and inspect how it died;
      * only the bytes THIS turn appended to the durable log are searched, so a signature left by
        an earlier turn cannot re-trigger a rotation;
      * the elapsed-time guard means only a turn that died on ARRIVAL counts. A long, productive
        turn that merely quotes the error text (an agent reading its own logs) is left alone;
      * the rotate script is heredoc'd in rather than mounted: a sandbox restarted from an OLD
        snapshot predates any new bind mount, so a mounted helper would simply not be there.
    Exit status is the CLI's, so the caller's turn accounting is unchanged.
    """
    patterns = " ".join(f"-e {shlex.quote(s)}" for s in ROTATE_SIGNATURES)
    return (
        "__t0=$(date +%s); "
        f"__m=$(wc -c < {log} 2>/dev/null || echo 0); "
        + resume_cmd + "; __rc=$?; "
        "__el=$(( $(date +%s) - __t0 )); "
        f'if [ "$__el" -lt {ROTATE_MAX_TURN_S} ] && '
        f"tail -c +$((__m+1)) {log} 2>/dev/null | "
        f"grep -q -F {patterns}; then "
        'echo "rotate: --continue overflowed the context window after ${__el}s — '
        'rotating to a fresh session"; '
        f"cat > {rotate_py} <<'PYEOF'\n" + SESSION_ROTATE_PY + "\nPYEOF\n"
        f"python3 {rotate_py} && {{ " + fresh_cmd + "; __rc=$?; }; "
        "fi; exit $__rc"
    )


def _resume_turn_command(agent: Agent, task: Task) -> list[str]:
    """The command for an in-place resume turn (h.resume in _run_agent_turns).

    A claude agent's `--continue` runs inside rotate_wrapper, so a turn that dies on arrival with a
    context overflow continues in a fresh session (seeded from the last compaction summary) instead of
    repeating until RESUME_MAX_FAST_TURNS ends the agent. Limits:
      * claude only: SESSION_ROTATE_PY reads claude's session files; for codex it would find nothing
        and do nothing, so codex keeps the plain command;
      * the fresh session reads instruction.md, whose time-budget line counts from the task start;
      * a SHORT turn (< ROTATE_MAX_TURN_S) whose tool output happens to contain a signature (e.g. an
        agent that runs sglang itself) is rotated too. Its conversation is lost; /app is not.
    AGENTTEAMS_ROTATE_ON_OVERFLOW=0 turns this off."""
    cmd = agent.resume_command(task)
    if not ROTATE_ON_OVERFLOW or getattr(agent, "cli", None) != "claude":
        return cmd
    # fresh = the turn-0 command: it reads /app/instruction.md, which SESSION_ROTATE_PY has just
    # rebuilt with the hand-off, and re-installs the CLI only if the image lacks it.
    fresh = agent.command(task)
    return ["sh", "-lc", rotate_wrapper(shlex.join(cmd), shlex.join(fresh))]


def run_trial(
    task: Task,
    agent: Agent,
    backend: Backend,
    *,
    run_dir: Path | None = None,
    run_store: RunStore | None = None,
    agent_timeout_s: int | None = None,
    on_phase: Callable[[str], None] | None = None,
    instruction_override: str | None = None,
    trial_id: str | None = None,
    record_task_id: str | None = None,
) -> Trial:
    phase = on_phase or (lambda _label: None)  # presentation seam: caller shows progress
    # `record_task_id` (real id + optional `-variant`) is what we persist as the trial's task_id — the
    # grouping key in results. It defaults to the real task id.
    record_task_id = record_task_id or task.id
    # `trial_id` gives each replica a unique dir (the default id collides when the same
    # (task, agent) runs N times).
    trial_id = trial_id or layout.trial_id(record_task_id, agent.name)
    if run_store is None:
        if run_dir is None:
            raise ValueError("run_trial requires run_store or run_dir")
        run_store = LocalRunStore(Path(run_dir))
    paths = run_store.init_trial(trial_id)
    tdir = paths.root
    agent_logs = paths.agent_logs
    artifacts = paths.artifacts
    verifier_logs = paths.verifier_logs

    started = time.time()
    started_at = _utc_iso(started)
    judge_on = bool(getattr(agent, "uses_judge", False))  # in-trial judge toggle (agent-spec level)
    status, reward, score, usage = "success", 0.0, None, {}
    reward_data = {}

    with backend.network() as net:
        verifier = None
        try:
            phase("building agent image")
            backend.build(_agent_tag(task), str(task.environment))
            # The verifier is up the whole trial: it serves the in-trial judge (when judge_on)
            # and hosts the final grade.
            verifier = start_verifier(
                task, backend, net=net, verifier_logs=verifier_logs, judge_on=judge_on,
                verifier_log_mounts=run_store.mounts_for_verifier(paths.trial_id), phase=phase
            )
            # Address the in-trial judge through the live verifier handle, not the
            # compose-baked alias, so it's backend-agnostic (local: http://judge:<port>;
            # Modal: the encrypted tunnel URL). Only when the judge is actually on.
            judge_env = agent_judge_env(task, verifier, judge_on=judge_on)
            status, usage, crossed = run_agent_phase(
                task, agent, backend, net=net, tdir=tdir, agent_logs=agent_logs,
                artifacts=artifacts, agent_log_mounts=run_store.mounts_for_agent(paths.trial_id),
                agent_timeout_s=agent_timeout_s, judge_on=judge_on,
                instruction_override=instruction_override, extra_env=judge_env, phase=phase,
                stop_requested=getattr(run_store, "stop_requested", None),
            )
            phase("verifying")
            if verifier is None:
                status = "error"
            else:
                reward, score, ok, reward_data = final_grade(
                    verifier, task, crossed=crossed, verifier_logs=verifier_logs, tdir=tdir
                )
                if not ok:
                    status = "error"
        finally:
            if verifier is not None:
                verifier.stop()
    run_store.finalize_trial(paths)

    ended = time.time()
    return Trial(
        id=paths.trial_id,
        config_hash=_config_hash(task, agent),
        task_id=record_task_id,
        agent=agent.spec(),
        reward=reward,
        score=score,
        status=status,
        usage=usage,
        duration_s=round(ended - started, 2),
        artifact_path=str(artifacts),
        backend=getattr(backend, "backend_name", "local"),
        started_at=started_at,
        ended_at=_utc_iso(ended),
        normalized_score=_finite_or_none(reward_data.get("normalized_score")),
        normalized_score_unbounded=_finite_or_none(
            reward_data.get("normalized_score_unbounded")),
        score_name=reward_data.get("score_name"),
        score_direction=reward_data.get("score_direction"),
    )
