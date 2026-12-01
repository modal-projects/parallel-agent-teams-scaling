"""Fakes for driving team.run_team (and runner.execute_teams) without sandboxes.

`fake_members` swaps the sandbox-facing seams team.py imports from trial.py (run_agent_phase,
start_verifier, final_grade, _volume_usage) for fakes. Each fake member talks to the REAL channel
service over HTTP with its OWN env (so BUS_URL must be the team's salted namespace): on the forum it
posts one note; on the orchestrator channel the orchestrator assigns work to all and each worker
reports. Every agent and verifier launch is counted.
"""

from __future__ import annotations

import contextlib
import json
import urllib.error
import urllib.request

from agentteams import team

SERVICES = ("agentteams-services", "channels")


class FakeBackend:
    supports_resume = True
    backend_name = "modal"

    def __init__(self, url: str):
        self.url = url

    def service_url(self, app: str, fn: str) -> str:
        assert (app, fn) == SERVICES
        return self.url

    def network(self):
        return contextlib.nullcontext()

    def build(self, *_a, **_k):
        return None


class FakeVerifier:
    def url(self, port):
        return f"http://judge:{port}"

    def stop(self):
        pass


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def get(url: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def member_score(me: str) -> float:
    """agent_i scores 40 + i, so the best member is the last one."""
    return 40.0 + int(me.rsplit("_", 1)[-1])


@contextlib.contextmanager
def fake_members(calls: dict, *, launches: dict | None = None, score=member_score, cost_usd: float = 1.5):
    """Swap team.py's sandbox seams for fakes; `calls[member]` records what each member was launched
    with, `launches` counts agent and verifier starts."""
    launches = launches if launches is not None else {}
    launches.setdefault("agent", 0)
    launches.setdefault("verifier", 0)
    names = ("run_agent_phase", "start_verifier", "final_grade", "_volume_usage")
    saved = {k: getattr(team, k) for k in names}

    def fake_phase1(task, agent, backend, *, extra_env=None, extra_file_mounts=None, instruction_override=None,
                    resume_prompt=None, reseed_note=None, max_turns=None, preempt_restart=None,
                    progress_probe=None, stop_requested=None, judge_on=None, **_kw):
        launches["agent"] += 1
        env = dict(extra_env)
        me, bus = env["AGENT_ID"], env["BUS_URL"]
        orch_status = get(bus + "/orch/state")[0] if env.get("ORCH_ID") else None
        calls[me] = {"env": env, "mounts": [tuple(m[:2]) for m in extra_file_mounts or []],
                     "instruction": instruction_override, "resume_prompt": resume_prompt,
                     "reseed_note": reseed_note, "max_turns": max_turns, "preempt_restart": preempt_restart,
                     "progress_probe": progress_probe is not None, "stop_requested": stop_requested,
                     "orch_state_at_launch": orch_status}
        if env.get("ORCH_ID") is None:
            post(bus + "/forum/post", {"author": me, "uuid": me, "title": f"note from {me}", "body": "what I found"})
        elif me == env["ORCH_ID"]:
            post(bus + "/orch/send", {"author": me, "to": "all", "kind": "assign", "uuid": "a1",
                                      "title": "baseline", "body": "run the starter"})
        else:
            post(bus + "/orch/send", {"author": me, "to": env["ORCH_ID"], "kind": "report", "uuid": me,
                                      "title": f"report from {me}", "body": "numbers"})
        return "success", {"cost_usd": cost_usd}, {}

    def fake_start_verifier(*_a, **_k):
        launches["verifier"] += 1
        return FakeVerifier()

    def fake_final_grade(verifier, task, *, crossed, verifier_logs, tdir):
        return 0.5, score(tdir.name.rsplit("__", 1)[-1]), True, {"score_direction": "max", "score_name": "score"}

    team.run_agent_phase = fake_phase1
    team.start_verifier = fake_start_verifier
    team.final_grade = fake_final_grade
    team._volume_usage = lambda run_store, paths, agent, usage: usage or {}
    try:
        yield calls, launches
    finally:
        for k, v in saved.items():
            setattr(team, k, v)
