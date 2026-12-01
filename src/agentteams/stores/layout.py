"""Canonical run-store path layout."""

from __future__ import annotations

import json
import re

CONFIG_FILE = "config.json"
RESULTS_FILE = "results.jsonl"
HEARTBEAT_FILE = "heartbeat.json"  # liveness beacon written by the runner (see runner.Heartbeat)
# Harness STOP flag: its presence at the run-store root ends every agent phase of the run as if the
# deadline were now (trial.run_agent_phase polls RunStore.stop_requested). Write it by hand or from a
# watcher (e.g. once a task is solved); the run still grades normally.
STOP_FILE = "STOP"
# Written at the run root when a restarted runner refuses to re-run a team (some member
# left no MEMBER_RESULT_FILE): why, which members, and the manual recovery steps. See team.run_team.
RECOVERY_FILE = "NEEDS_RECOVERY.json"
BUS_DIR = "bus"
# bus/<base>/launch.json: written by team.run_team just before the team's first sandbox starts (with the
# run's salted bus URL). A restart that finds none, in a run whose config.json has TEAM_LAUNCH_RECORDS,
# knows that team never launched and starts it; with one, the team is rebuilt or refused, never re-run.
TEAM_LAUNCH_FILE = "launch.json"
TEAM_LAUNCH_RECORDS = "team_launch_records"   # config.json key: this harness writes launch records

USAGE_TIMELINE = "usage_timeline.jsonl"  # per-turn cumulative token/cost over the run (trial root)
# A team member's finished result (trial root, outside every sandbox mount): written by the member's
# thread once its agent phase and inline grade are done. A restarted runner rebuilds the member's
# results.jsonl row from it instead of re-running the team (team._restart_members).
MEMBER_RESULT_FILE = "member_result.json"
VERIFIER_LOG = "verifier.log"
VERIFIER_CONTAINER_LOG = "verifier_container.log"

AGENT_LOGS_DIR = "agent_logs"
ARTIFACTS_DIR = "artifacts"
VERIFIER_LOGS_DIR = "verifier_logs"
SUBMISSIONS_REL = f"{AGENT_LOGS_DIR}/agent/submissions.jsonl"
# The durable, cumulative CLI trace — the agent tees every turn here (on the Volume / bind mount).
# This is the SINGLE source of truth for the trace + token/cost (the old trial-root agent.log, an
# ephemeral per-sandbox export that only held the last epoch across restarts, has been removed).
AGENT_OUTPUT_LOG_REL = f"{AGENT_LOGS_DIR}/agent/agent_output.log"

AGENT_LOGS_CONTAINER = "/logs"
VERIFIER_LOGS_CONTAINER = "/logs/verifier"

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.=-]+")


def sanitize_component(value: str) -> str:
    """Return a single safe path component while preserving existing readable IDs."""
    cleaned = _SAFE_COMPONENT_RE.sub("_", value.replace("/", "__").replace("\\", "__"))
    cleaned = cleaned.strip("._")
    return cleaned or "run"


def runner_of(doc: dict | None) -> dict:
    """The runner identity (host, pid, modal_call_id) in a config.json or heartbeat.json. The runner is
    the process that drives a run. Files written before the key was renamed call it `orchestrator`; a
    run started then must still be recognised when Modal restarts its runner."""
    doc = doc if isinstance(doc, dict) else {}
    return doc.get("runner") or doc.get("orchestrator") or {}


def trial_id(task_id: str, agent_name: str, *suffixes: str) -> str:
    """Canonical persisted trial id.

    Trial ids are also path/API keys, so construct them in their storage-safe form
    up front instead of relying on store-specific path sanitization later.
    """
    raw = "__".join((task_id.replace("/", "__"), agent_name, *suffixes))
    return sanitize_component(raw)


def trial_root(trial_id: str) -> str:
    return sanitize_component(trial_id)


def trial_agent_logs(trial_id: str) -> str:
    return f"{trial_root(trial_id)}/{AGENT_LOGS_DIR}"


def trial_artifacts(trial_id: str) -> str:
    return f"{trial_root(trial_id)}/{ARTIFACTS_DIR}"


def trial_verifier_logs(trial_id: str) -> str:
    return f"{trial_root(trial_id)}/{VERIFIER_LOGS_DIR}"


def result_rows(results_text: str | None) -> dict[str, dict]:
    """results.jsonl rows by trial id (the last row for an id wins, as for every reader). Blank lines,
    torn lines and rows without a string id are skipped."""
    rows: dict[str, dict] = {}
    for line in (results_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        tid = row.get("id") if isinstance(row, dict) else None
        if isinstance(tid, str):
            rows[tid] = row
    return rows


def final_score(row: dict | None):
    """The score to show for a results.jsonl row. A verifier that reports only a reward (the MLS-Bench
    tasks) leaves `score` empty, and the reward is then the score."""
    row = row or {}
    return row.get("reward") if row.get("score") is None else row.get("score")


def finished_trial_ids(results_text: str | None) -> set[str]:
    """The ids of trials that already have a results.jsonl row (i.e. finished — the harness only
    appends a row when a trial completes). Used to skip re-running finished trials when an
    runner resumes a run (e.g. after a Modal preemption restarted it on the same input)."""
    return set(result_rows(results_text))
