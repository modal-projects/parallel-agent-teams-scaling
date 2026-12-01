"""One agent team: k agents on the same task, each in its own sandbox, sharing one channel.

Each member runs the same agent phase as a parallel agent (trial.run_agent_phase: auto-resume,
preemption restart, stall watchdog) for the full time budget, plus the team channel (channels.py):

  forum         flat team: every member can post and read titled notes; nobody manages anybody.
  orchestrator  agent_0 plans and assigns work; agent_1..k-1 are workers that do it and report
                back. Workers never hear from each other. agent_0 submits nothing and is not graded.

Every graded member gets its own verifier and its own final grade, exactly like a parallel agent.
The team's score is its best member's score (the summary's best_score).

Nothing is pushed into a member's sandbox during the run: the role note in its first prompt is the
only mention of the channel it ever gets. The host mirrors the channel into the run store every
`mirror_every_s` seconds and once at the end.

Durability. A team runs for many hours, and Modal can restart the orchestrating function on the same
input. A restarted team is never launched a second time (that would double the cost and overwrite
the first team's trial dirs): just before its first sandbox the team writes bus/<team>/launch.json,
and each member leaves member_result.json once its agent phase and grade are done. A restart rebuilds
the rows from those files, or, when any member left none, refuses (NEEDS_RECOVERY.json, heartbeat
`needs_recovery`) so no scheduler relaunches it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NoReturn

from .agents.cli_agent import Agent
from .agents.prompt import (
    compose_forum_instruction,
    compose_orchestrator_instruction,
    compose_worker_instruction,
    resume_instruction,
)
from .backends.base import Backend
from .channels import CHANNELS, FORUM_TOOL, ORCH_TOOL, ChannelRef, mirror, open_channel, orch_summary
from .stores import layout
from .stores.base import RunStore
from .stores.local import LocalRunStore
from .task import Task, Trial
from .trial import (
    SUBMISSIONS,
    _agent_tag,
    _config_hash,
    _finite_or_none,
    _utc_iso,
    _volume_usage,
    agent_judge_env,
    final_grade,
    run_agent_phase,
    start_verifier,
)

OnTrial = Callable[[Trial], None]   # append to results.jsonl + print
OnEvent = Callable[[str], None]     # narration

MAX_TURNS = 600   # per-member resume cap; same as a parallel agent's (trial.RESUME_MAX_TURNS)
# The close-out waits for every member thread, but never past budget + this grace. A thread wedged in a
# hung infrastructure call would otherwise hold the whole run (observed: DNS failures during a
# 328-sandbox wave). A wedged member is recorded from the volume (_wedged_member).
FINALIZE_GRACE_S = int(os.environ.get("AGENTTEAMS_FINALIZE_GRACE_S", "3600"))

ORCH_RESUME_PROMPT = "resume_prompt_orchestrator.md"
WORKER_RESUME_PROMPT = "resume_prompt_worker.md"
ORCH_RESEED_NOTE = (
    "**Your previous sandbox was reclaimed by the infrastructure (preemption), so this is a FRESH "
    "session — but nothing of the team's work is lost: every assignment and report is on the bus.** "
    "Start with `python3 /app/orch.py history --full` and `python3 /app/orch.py status` to recover "
    "the plan and each worker's state, then continue orchestrating."
)
WORKER_RESEED_NOTE = (
    "**Your previous sandbox was reclaimed by the infrastructure (preemption), so this is a FRESH "
    "session.** Your submission history is on the durable volume at /logs/agent/submissions.jsonl "
    "(the code behind every scored submission at /logs/agent/runs/<submission_uuid>.<ext>), and every "
    "message you exchanged with the orchestrator is on the bus: `python3 /app/orch.py history --full`. "
    "Restore your best submission, re-read your current assignment, and continue it."
)


def _coerce_store(run_dir: Path | None, run_store: RunStore | None) -> RunStore:
    if run_store is not None:
        return run_store
    if run_dir is None:
        raise ValueError("run_team requires run_store or run_dir")
    return LocalRunStore(Path(run_dir))


class _Mirror:
    """Copies the team channel into the run store every `every_s` seconds in a daemon thread. A mirror
    that is still running when the next one is due is skipped; the next one, or the final one, carries
    those rows."""

    def __init__(self, run_store: RunStore, team: str, channel: str, ref: ChannelRef, every_s: int, say):
        self._args = (run_store, team, channel, ref, say)
        self._every_s = every_s
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="channel-mirror", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        n = 0
        while not self._stop.wait(self._every_s):
            n += 1
            if not self._busy.acquire(blocking=False):
                continue
            try:
                mirror(*self._args[:4], self._args[4], when=f"periodic {n}")
            except Exception as exc:  # noqa: BLE001 — provenance never fails the run
                self._args[4](f"mirror {n} failed: {exc}")
            finally:
                self._busy.release()


def _crossing_fill(run_store: RunStore, paths, tdir: Path, task: Task, crossed: dict) -> dict:
    """Fill crossing entries a dead-at-teardown sandbox failed to export, from the DURABLE volume
    (the submit tooling mirrors submissions.jsonl + per-submission code snapshots to /logs). The
    artifact falls back to the LAST valid submission's snapshot — the newest solution state the
    judge actually scored. No-op when the live export already produced both entries."""
    if task.artifact in crossed and SUBMISSIONS in crossed:
        return crossed
    vol = getattr(run_store, "volume", None)
    if vol is not None:
        try:
            vol.reload()
        except Exception:  # noqa: BLE001 — best-effort freshness
            pass
    stage = tdir / ".crossing"
    stage.mkdir(parents=True, exist_ok=True)
    subs_txt = run_store.read_text(f"{paths.agent_logs_rel}/agent/submissions.jsonl")
    if not subs_txt:
        return crossed
    if SUBMISSIONS not in crossed:
        p = stage / "submissions.jsonl"
        p.write_text(subs_txt, encoding="utf-8")
        crossed[SUBMISSIONS] = str(p)
    if task.artifact not in crossed:
        for line in reversed(subs_txt.splitlines()):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not (rec.get("valid") and rec.get("snapshot")):
                continue
            code = run_store.read_text(f"{paths.agent_logs_rel}/agent/{rec['snapshot']}")
            if code:
                p = stage / Path(task.artifact).name
                p.write_text(code, encoding="utf-8")
                crossed[task.artifact] = str(p)
            break
    return crossed


def _staggered_submit(ex, fn, n: int, gap_s: float, *, sleep=time.sleep) -> list:
    """Submit fn(0), fn(1), ... fn(n-1) to the executor `gap_s` seconds apart.

    Every member opens an agent sandbox and, on the kernel tasks, a dedicated GPU judge. Requesting
    30 judges in one burst lost three of them once, and a team never retries a dead member, so the
    64/100-member teams spawn 6 s apart. A member's budget clock starts at its own spawn, so the
    stagger lengthens the run's wall clock by (n-1)*gap_s and shortens nobody's budget.
    """
    futures = []
    for i in range(n):
        if i and gap_s > 0:
            sleep(gap_s)
        futures.append(ex.submit(fn, i))
    return futures


def _collect_members(futures: list, ids: list[str], *, deadline_s: float | None, say) -> tuple[list, list[int]]:
    """Gather member results as they finish, but never wait past `deadline_s` (None = forever).
    Returns (done, stuck): the results collected and the indexes of members whose thread had still
    not returned at the deadline."""
    done = []
    try:
        for f in as_completed(futures, timeout=deadline_s):
            try:
                done.append(f.result())
            except Exception as exc:  # noqa: BLE001
                say(f"a member thread crashed before recording, dropping it: {exc}")
    except TimeoutError:
        pass
    stuck = [i for i, f in enumerate(futures) if not f.done()]
    if stuck:
        say(f"finalize deadline reached with {len(stuck)} member thread(s) still wedged: "
            f"{', '.join(ids[i] for i in stuck)} — recording them from the volume and finalizing without them")
    return done, stuck


def _wedged_member(me: str, trial_id: str, run_store: RunStore, *, started: float, say) -> tuple:
    """The result tuple for a member whose thread never returned. Its verdict may already be on the
    volume (the verifier writes reward.json before the harness copies anything back), so that is read
    first; otherwise the member is an error row. Never init_trial here: on the Modal store that wipes
    the member's directory."""
    paths = run_store.trial_paths(trial_id)
    verdict = None
    try:
        txt = run_store.read_text(f"{paths.root_rel}/verifier_logs/reward.json")
        verdict = json.loads(txt) if txt else None
    except Exception:  # noqa: BLE001
        verdict = None
    note = "member thread wedged past the team deadline (hung infrastructure call); recorded by the close-out"
    if isinstance(verdict, dict) and verdict.get("reward") is not None:
        score = verdict.get("score")
        if score is None:
            score = (verdict.get("metrics") or {}).get("score")
        say(f"{me}: wedged after grading — verdict recovered from the volume (score={score})")
        return (me, trial_id, paths, "timeout", {"wedged": note}, started, _utc_iso(started),
                time.time() - started, (float(verdict["reward"]), score, verdict))
    say(f"{me}: wedged without a verdict — recorded as error")
    return (me, trial_id, paths, "error", {"error": note}, started, _utc_iso(started),
            time.time() - started, None)


# ----------------------------------------------------------------------- restart (same call id)

class TeamNeedsRecovery(RuntimeError):
    """A restarted runner refused to re-run its team because some member left no durable result.
    The CLI stamps heartbeat.json with `heartbeat_status` instead of "error", because a scheduler that
    relaunches `error` runs would launch the second team this refusal prevents."""

    heartbeat_status = "needs_recovery"


_TRIAL_FIELDS = {f.name for f in dataclasses.fields(Trial)}


def _save_member_result(run_store: RunStore, paths, rec: dict, say) -> bool:
    """Make a finished member durable: upload its staged trial files, then write member_result.json
    (the close-out's inputs for this member), so a restarted runner can rebuild its row.
    Returns whether the trial files were uploaded."""
    me = rec.get("member")
    uploaded = True
    try:
        run_store.finalize_trial(paths)
    except Exception as exc:  # noqa: BLE001 — the close-out uploads them again
        uploaded = False
        say(f"{me}: trial file upload failed (the close-out retries it): {exc}")
    try:
        run_store.write_text(f"{paths.root_rel}/{layout.MEMBER_RESULT_FILE}", json.dumps(rec, default=str))
    except Exception as exc:  # noqa: BLE001
        say(f"{me}: could not write {layout.MEMBER_RESULT_FILE}, so a restart cannot rebuild this member: {exc}")
    return uploaded


def _read_json_strict(run_store: RunStore, rel: str) -> dict | None:
    """The JSON object at `rel`: None when the file is absent, {} when it does not parse to an object.
    A store error raises, because the caller decides whether a restart may launch sandboxes and must
    not mistake an outage for an absent file."""
    text = run_store.read_text_strict(rel)
    if text is None:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def _trial_from_row(row: dict) -> Trial:
    """A results.jsonl row as a Trial, for a restart's run summary."""
    kw = {k: v for k, v in row.items() if k in _TRIAL_FIELDS}
    kw["usage"] = kw["usage"] if isinstance(kw.get("usage"), dict) else {}
    defaults = {"config_hash": "", "task_id": "", "agent": {}, "reward": 0.0, "score": None,
                "status": "error", "duration_s": 0.0, "artifact_path": "", "backend": ""}
    return Trial(**{**defaults, **kw})


def _restart_members(run_store: RunStore, base: str, ids: list[str]) -> tuple[list, dict, list[str]]:
    """Sort a restarted team's members by what the first execution left on the run store:

      recorded  results.jsonl has its row, so it is not recorded again;
      finished  member_result.json exists: the agent phase and the grade are done, and the file holds
                exactly what the close-out needs, so the row is rebuilt as the close-out would;
      missing   neither. The member may still be running in an orphaned sandbox, or its thread died
                first. Its verifier_logs/reward.json proves nothing: on shared-judge tasks every
                in-run self-check rewrites that file.

    Returns (finished members as result tuples, recorded members as Trials, missing member names)."""
    rows = layout.result_rows(run_store.read_text(layout.RESULTS_FILE))
    done: list = []
    recorded: dict[str, Trial] = {}
    missing: list[str] = []
    for me in ids:
        trial_id = f"{base}__{me}"
        if trial_id in rows:
            recorded[me] = _trial_from_row(rows[trial_id])
            continue
        paths = run_store.trial_paths(trial_id)   # never init_trial: on Modal it wipes the member's dir
        try:
            rec = json.loads(run_store.read_text(f"{paths.root_rel}/{layout.MEMBER_RESULT_FILE}") or "null")
            usage, grade = rec.get("usage") or {}, rec.get("grade")
            if not isinstance(usage, dict):
                raise TypeError("usage is not an object")
            if grade is not None:   # (reward, score, reward_data)
                reward, score, reward_data = grade
                grade = (float(reward), None if score is None else float(score), dict(reward_data))
            member = (me, trial_id, paths, str(rec["status"]), usage, float(rec["started"]),
                      str(rec["started_at"]), float(rec["agent_wall"]), grade)
        except (ValueError, TypeError, KeyError, AttributeError):   # absent (null) or malformed
            missing.append(me)
            continue
        done.append(member)
    return done, recorded, missing


def _refuse_restart(run_store: RunStore, base: str, ids: list[str], *, finished: list[str],
                    recorded: list[str], missing: list[str], say, reason: str | None = None) -> NoReturn:
    """Stop a restarted runner that cannot rebuild every member (`missing`), or whose rebuild
    failed (`reason`). Writes NEEDS_RECOVERY.json at the run root (why, which members, the manual
    steps), says so loudly, and raises TeamNeedsRecovery."""
    run_rel = run_store.run_id
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", run_rel.rsplit("/", 1)[-1])[:63]
    steps = [
        f"Stop the first execution's leftover sandboxes (agents and judges bill until their 24 h timeout): "
        f"every sandbox of this run carries the tag run={run_name}.",
        "Rebuild the missing rows from each member's verifier_logs/reward.json on the run store, or "
        "relaunch the run under a new name. On shared-judge tasks a member's reward.json can be its last "
        "in-run self-check rather than the final grade.",
        "Then stamp heartbeat.json `finished`.",
    ]
    why = reason or (f"{len(missing)} of {len(ids)} member(s) left no {layout.MEMBER_RESULT_FILE} "
                     f"({', '.join(missing)})")
    msg = (f"NEEDS MANUAL RECOVERY: this runner call was restarted after team {base} had launched, "
           f"and {why}. Refusing to re-run the team, because that would launch a second "
           f"{len(ids)}-agent team and overwrite the first one's trial dirs. Heartbeat -> "
           f"{TeamNeedsRecovery.heartbeat_status}.")
    report = {"ts": _utc_iso(time.time()), "run": run_rel, "team": base, "reason": msg,
              "members": len(ids), "recorded": recorded, "finished": finished, "missing": missing,
              "next_steps": steps}
    try:
        run_store.write_text(layout.RECOVERY_FILE, json.dumps(report, indent=2) + "\n")
    except Exception as exc:  # noqa: BLE001 — the heartbeat and the log still carry it
        say(f"could not write {layout.RECOVERY_FILE}: {exc}")
    bar = "!" * 100
    for line in (bar, msg, *(f"  {i}. {s}" for i, s in enumerate(steps, 1)), bar):
        say(line)
    raise TeamNeedsRecovery(msg)


# ----------------------------------------------------------------------------------- the team

def run_team(
    task: Task,
    agent: Agent,
    backend: Backend,
    *,
    run_dir: Path | None = None,
    run_store: RunStore | None = None,
    size: int,
    channel: str,
    agent_timeout_s: int | None,
    mirror_every_s: int = 1800,
    orchestrator_wait_s: int = 240,
    orchestrator_idle_wake_s: int = 60,
    spawn_stagger_s: float = 0.0,
    record_task_id: str | None = None,
    replica: int | None = None,
    restarted: bool = False,
    on_trial: OnTrial,
    on_event: OnEvent | None = None,
) -> dict:
    """Run one team of `size` agents on `task` over `channel` ("forum" | "orchestrator").

    Every member's row goes to `on_trial` (results.jsonl); the return value is the team summary,
    whose `best_score` is the team's score. `replica` distinguishes independent teams of one
    experiment (`repeat:`). `restarted` is set when Modal restarted this runner call and it
    re-attached to its own run dir (see the module docstring)."""
    say = on_event or (lambda _m: None)
    run_store = _coerce_store(run_dir, run_store)
    if channel not in CHANNELS:
        raise SystemExit(f"team channel must be one of {CHANNELS} (got {channel!r})")
    if not getattr(backend, "supports_resume", False):
        raise SystemExit("a team needs a backend that keeps a sandbox alive between agent turns "
                         "(Modal); the docker backend runs one turn per agent")
    if size < 2:
        raise SystemExit("a team needs at least 2 agents; use a parallel-agent run (no `team:`) for k=1")
    orch = channel == "orchestrator"
    judge_on = bool(getattr(agent, "uses_judge", False))
    record_task_id = record_task_id or task.id
    base = layout.trial_id(record_task_id, agent.name, *([f"rep{replica}"] if replica is not None else []))
    ids = [f"agent_{i}" for i in range(size)]
    slot = {me: i for i, me in enumerate(ids)}
    orch_id = ids[0] if orch else None
    budget_s = agent_timeout_s or task.agent_timeout_s
    members: dict[str, Trial] = {}

    def _member_agent(me: str) -> dict:
        """The row's `agent` field (also stored in member_result.json, so a rebuilt row matches)."""
        return {**agent.spec(), "member": me, "team_size": size, "channel": channel,
                **({"role": "orchestrator" if me == orch_id else "worker"} if orch else {})}

    uploaded: set[str] = set()   # members whose trial files were uploaded when their result was saved

    def _persist(m: tuple) -> None:
        me, trial_id, paths, status, usage, started, started_at, agent_wall, grade = m
        if _save_member_result(run_store, paths, {
                "member": me, "trial_id": trial_id, "task_id": record_task_id,
                "config_hash": _config_hash(task, agent), "agent": _member_agent(me),
                "status": status, "usage": usage, "started": started, "started_at": started_at,
                "agent_wall": agent_wall, "grade": grade, "written_at": _utc_iso(time.time())}, say):
            uploaded.add(me)

    def _record(done: list, *, recovered_at: str | None = None) -> None:
        for (me, trial_id, paths, status, usage, started, started_at, agent_wall, grade) in sorted(
            done, key=lambda m: slot[m[0]]
        ):
            reward, score, reward_data = grade if grade is not None else (0.0, None, {})
            if me not in uploaded:
                run_store.finalize_trial(paths)
            ended = time.time()
            if recovered_at is not None:
                # A rebuilt row ends when its member's thread did, not when the restart rebuilt it.
                ended = started + agent_wall
                usage = {**(usage or {}), "recovered_after_restart": recovered_at}
            trial = Trial(
                id=trial_id, config_hash=_config_hash(task, agent), task_id=record_task_id,
                agent=_member_agent(me), reward=reward, score=score, status=status, usage=usage,
                duration_s=round(ended - started, 2), artifact_path=str(paths.artifacts),
                backend=getattr(backend, "backend_name", "local"),
                started_at=started_at, ended_at=_utc_iso(ended),
                normalized_score=_finite_or_none(reward_data.get("normalized_score")),
                normalized_score_unbounded=_finite_or_none(reward_data.get("normalized_score_unbounded")),
                score_name=reward_data.get("score_name"),
                score_direction=reward_data.get("score_direction"),
            )
            members[me] = trial
            on_trial(trial)

    def _summary(ref: ChannelRef | None, orch_rows, **extra) -> dict:
        graded = [t for t in members.values() if t.score is not None]
        direction = next((t.score_direction for t in graded if t.score_direction), "max")
        best = (max if direction == "max" else min)(graded, default=None, key=lambda t: t.score)
        return {
            "task_id": record_task_id, "team": base, "agent": agent.spec(), "team_size": size,
            "channel": channel, "channel_url": ref.url if ref is not None else None,
            "orchestrator": orch_summary(orch_rows) if orch else None,
            **extra,
            "best_reward": best.reward if best else 0.0,
            "best_score": best.score if best else None,
            "best_member": best.id if best else None,
            "total_cost_usd": round(sum(float(t.usage.get("cost_usd") or 0.0) for t in members.values()), 4),
        }

    def _final_mirror(ref: ChannelRef | None):
        # The authoritative copy: mirror once more after every member is done.
        return mirror(run_store, base, channel, ref, say, when="final") if ref is not None else None

    launch = None
    if restarted:
        # Modal restarted THIS runner call and the CLI re-attached it to its own run dir. A team
        # that never launched simply starts now; one that did is rebuilt from what it left, never re-run.
        never_launched = False
        try:
            launch = _read_json_strict(run_store, f"bus/{base}/{layout.TEAM_LAUNCH_FILE}")
            never_launched = launch is None and bool(
                (_read_json_strict(run_store, layout.CONFIG_FILE) or {}).get(layout.TEAM_LAUNCH_RECORDS))
        except Exception as exc:  # noqa: BLE001 — an outage must not read as "never launched"
            _refuse_restart(run_store, base, ids, finished=[], recorded=[], missing=[], say=say,
                            reason=f"the run store could not be read ({type(exc).__name__}: {exc})")
        if never_launched:
            say(f"restart: team {base} never launched in the first execution (no "
                f"{layout.TEAM_LAUNCH_FILE}), so it launches now")
            restarted = False
    if restarted:
        done, recorded, missing = _restart_members(run_store, base, ids)
        finished = sorted(m[0] for m in done)
        if missing:
            _refuse_restart(run_store, base, ids, finished=finished, recorded=sorted(recorded),
                            missing=missing, say=say)   # raises TeamNeedsRecovery
        url = (launch or {}).get("bus_url")
        ref = ChannelRef(url=url) if url else None
        recovered_at = _utc_iso(time.time())
        say(f"RESTART RECOVERY: this runner call was restarted after team {base} had launched. "
            f"No sandbox is relaunched. Rebuilding {len(done)} member row(s) from {layout.MEMBER_RESULT_FILE}"
            + (f"; {len(recorded)} already in results.jsonl" if recorded else ""))
        members.update(recorded)
        try:
            orch_rows = _final_mirror(ref)
            _record(done, recovered_at=recovered_at)
        except Exception as exc:  # noqa: BLE001 — an `error` heartbeat here would be relaunched
            _refuse_restart(run_store, base, ids, finished=finished, recorded=sorted(recorded), missing=[],
                            reason=f"rebuilding the rows failed ({type(exc).__name__}: {exc})", say=say)
        return _summary(ref, orch_rows, restart_recovery={"at": recovered_at, "rebuilt": finished,
                                                          "already_recorded": sorted(recorded)})

    # The channel: a salted namespace on the shared service (the endpoint is public, so the namespace
    # must not be derivable from run or task names).
    ref = open_channel(backend, namespace=f"{run_store.run_id}__{base}__{secrets.token_hex(6)}", say=say)
    if orch:
        # Register the roster BEFORE any sandbox launches: a service without the /orch routes should
        # abort the run here, not strand idle workers for hours.
        resp = ref.orch_open(orch_id, ids[1:])
        if resp is None or not resp.get("ok"):
            raise SystemExit(f"orchestrator: could not open the channel "
                             f"({(resp or {}).get('error', 'service unreachable')})")
        say(f"orchestrator: channel open — {orch_id} orchestrates {', '.join(ids[1:])}")

    wait_min = max(1, round(orchestrator_wait_s / 60))
    task_resume = task.root / "resume_prompt.md"   # same task-override rule as trial.py
    static_resume = (task_resume.read_text(encoding="utf-8") if task_resume.exists() else resume_instruction())

    def _instruction(me: str) -> str:
        if not orch:
            return compose_forum_instruction(task.instruction, n_peers=size, metric="score")
        if me == orch_id:
            return compose_orchestrator_instruction(task.instruction, me=me, workers=ids[1:], wait_min=wait_min)
        return compose_worker_instruction(task.instruction, me=me, orchestrator=orch_id,
                                          n_workers=size - 1, wait_min=wait_min)

    def _resume(me: str) -> str:
        if not orch:
            return static_resume
        return resume_instruction(ORCH_RESUME_PROMPT if me == orch_id else WORKER_RESUME_PROMPT)

    def _reseed(me: str) -> str | None:
        if not orch:
            return None   # trial.RESEED_AFTER_PREEMPT_NOTE
        return ORCH_RESEED_NOTE if me == orch_id else WORKER_RESEED_NOTE

    tool = ORCH_TOOL if orch else FORUM_TOOL
    channel_env = {"BUS_URL": ref.url}
    if orch:
        channel_env |= {"ORCH_ID": orch_id, "ORCH_WAIT_S": str(orchestrator_wait_s),
                        "ORCH_IDLE_WAKE_S": str(orchestrator_idle_wake_s), "ORCH_BUDGET_S": str(budget_s)}

    with backend.network() as net:
        say("building agent image")
        backend.build(_agent_tag(task), str(task.environment))

        def _member(i: int):
            me = ids[i]
            trial_id = f"{base}__{me}"
            paths = run_store.init_trial(trial_id)
            started = time.time()
            started_at = _utc_iso(started)
            verifier = None
            grade = None   # (reward, score, reward_data)
            is_orch = me == orch_id   # it plans; it submits nothing and is not graded
            try:
                logs_rel = paths.agent_logs_rel

                def _progress(_rel=logs_rel):
                    """Stall-watchdog probe: completed tool calls in the member's durable log, read
                    host-side off the volume (no exec, so it still reports on a wedged node). Raw log
                    size is not a stall signal: a wedged agent can keep narrating. claude's stream-json
                    marks completion with tool results; codex with "status":"completed" items."""
                    try:
                        vol = getattr(run_store, "volume", None)
                        if vol is not None:
                            try:
                                vol.reload()
                            except Exception:  # noqa: BLE001 — a runner on a laptop can't reload; read anyway
                                pass
                        txt = run_store.read_text(f"{_rel}/agent/agent_output.log")
                        return (txt.count('"status":"completed"') + txt.count('"type":"tool_result"')) if txt else 0
                    except Exception:  # noqa: BLE001
                        return None

                if not is_orch:
                    # This member's OWN verifier is up for its whole life: it serves the judge the
                    # member's submit tool scores against, and hosts the final grade.
                    verifier = start_verifier(
                        task, backend, net=net, verifier_logs=paths.verifier_logs, judge_on=judge_on,
                        verifier_log_mounts=run_store.mounts_for_verifier(trial_id),
                        phase=lambda m, _me=me: say(f"{_me}: {m}"),
                    )
                member_env = {**(agent_judge_env(task, verifier, judge_on=judge_on and not is_orch) or {}),
                              "AGENT_ID": me, **channel_env}
                status, usage, crossed = run_agent_phase(
                    task, agent, backend, net=net, tdir=paths.root, agent_logs=paths.agent_logs,
                    artifacts=paths.artifacts, agent_timeout_s=agent_timeout_s, judge_on=judge_on,
                    agent_log_mounts=run_store.mounts_for_agent(trial_id),
                    extra_env=member_env,
                    extra_file_mounts=[(tool[0], tool[1], True)],
                    instruction_override=_instruction(me),
                    resume_prompt=_resume(me),
                    reseed_note=_reseed(me),
                    max_turns=MAX_TURNS,
                    preempt_restart=True,
                    progress_probe=_progress,
                    stop_requested=getattr(run_store, "stop_requested", None),
                    phase=lambda m, _me=me: say(f"{_me}: {m}"),
                )
                if is_orch:
                    # The orchestrator's row records its usage/cost and phase status only: no artifact,
                    # no verifier, no grade (score None; analysis filters role=orchestrator).
                    say(f"{me}: orchestrator — not graded")
                    grade = (0.0, None, {})
                else:
                    # Grade now, on this member's own verifier — the crossed artifact is the member's final
                    # solution, same as a parallel agent. Fill any teardown-lost crossing from the durable
                    # volume first, and re-derive usage from the volume log + stamps.
                    say(f"{me}: final grade")
                    crossed = _crossing_fill(run_store, paths, paths.root, task, crossed)
                    if verifier is None:
                        status = "error"
                    else:
                        reward, score, ok, reward_data = final_grade(
                            verifier, task, crossed=crossed, verifier_logs=paths.verifier_logs, tdir=paths.root)
                        if not ok:
                            status = "error"
                        grade = (reward, score, reward_data)
                usage = _volume_usage(run_store, paths, agent, usage)
            except Exception as exc:  # noqa: BLE001 — one agent's failure must never crash the team
                say(f"{me}: agent phase crashed, recording as error: {exc}")
                status, usage = "error", {"error": str(exc)}
            finally:
                # Only the verifier is ours to stop: run_agent_phase stops its agent sandbox, and a
                # sandbox whose launch raised was terminated by backend.start / start_verifier.
                if verifier is not None:
                    try:
                        verifier.stop()
                    except Exception:  # noqa: BLE001 — teardown must never mask the member's result
                        pass
            agent_wall = time.time() - started
            result = (me, trial_id, paths, status, usage, started, started_at, agent_wall, grade)
            _persist(result)   # durable before returning: a restart of this runner rebuilds the row
            return result

        say(f"launching a team of {size} on {record_task_id}; channel={channel}"
            + (f"; spawn stagger {spawn_stagger_s:g}s" if spawn_stagger_s > 0 else ""))
        # The launch record, before the first sandbox: from here on a restart of this runner call
        # rebuilds or refuses this team, never re-runs it. It also keeps the salted channel URL for the
        # restart's final mirror. Without it no sandbox may start: a restart could not tell.
        try:
            run_store.write_text(f"bus/{base}/{layout.TEAM_LAUNCH_FILE}", json.dumps({
                "at": _utc_iso(time.time()), "members": ids, "bus_url": ref.url}))
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"team: could not write bus/{base}/{layout.TEAM_LAUNCH_FILE} ({exc}); "
                             f"no sandbox was started") from exc
        mirrorer = _Mirror(run_store, base, channel, ref, mirror_every_s, say)
        mirrorer.start()
        team_started = time.time()
        # Every member's budget has passed once the LAST-spawned one's has; as_completed starts when the
        # staggered submit returns (that member's spawn), so the deadline is one budget + grace.
        deadline_s = (budget_s + FINALIZE_GRACE_S) if budget_s else None
        ex = ThreadPoolExecutor(max_workers=size)
        done: list = []
        try:
            futures = _staggered_submit(ex, _member, size, spawn_stagger_s)
            done, stuck = _collect_members(futures, ids, deadline_s=deadline_s, say=say)
            for i in stuck:
                wedged = _wedged_member(ids[i], f"{base}__{ids[i]}", run_store, started=team_started, say=say)
                _persist(wedged)   # the close-out's verdict, so a restart during the close-out keeps it
                done.append(wedged)
        finally:
            # wait=False: a wedged thread must never hold the close-out hostage; the container's exit
            # reaps it.
            ex.shutdown(wait=False, cancel_futures=True)
            mirrorer.stop()

        orch_rows = _final_mirror(ref)
        _record(done)

    return _summary(ref, orch_rows)
