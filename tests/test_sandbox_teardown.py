"""A sandbox whose launch fails must never outlive it (the 2026-10-04 leak).

Eight team members died ~20 s after launch. For each one Modal took 35-41 s to start
the container of a sandbox it had just created, and the first exec into it — ModalBackend.start running
the judge server (seven verifiers) or the agent command (one agent) right after Sandbox.create — raised
"Modal Sandbox with container ID ta-... not found. This means this Sandbox has already shut down." The
member was recorded as `error`, but start() had dropped the only handle to the sandbox it created: the
container started 15-20 s later and idled (seven of them on an H100) for 12.5 h until terminated by hand.
The member's other half was fine — its thread already stopped a verifier it held.

These tests run the real ModalBackend, start_verifier, run_agent_phase, run_team and run_trial over a
fake `modal` module whose sandbox can fail its first exec the same way:
  1. ModalBackend.start terminates a sandbox whose first exec raises, then re-raises; a healthy start
     hands the live sandbox to its caller;
  2. a team member whose agent sandbox dies right after launch: both of its sandboxes are terminated
     and it is recorded as `error`; one whose verifier dies right after launch: the verifier is
     terminated and no agent sandbox starts;
  3. the same two launches in a parallel agent (run_trial), which had the same leak.
"""

from __future__ import annotations

import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentteams.agents.cli_agent import OracleAgent
from agentteams.backends.modal import ModalBackend
from agentteams.stores import layout
from agentteams.task import load_task
from agentteams.team import run_team
from agentteams.trial import run_trial

REPO = Path(__file__).resolve().parents[1]

KDA = REPO / "tasks/kernelbench/kda-chunk-forward"   # agent sandbox (CPU) + its own H100 judge sandbox
GONE = "Modal Sandbox with container ID ta-TEST not found. This means this Sandbox has already shut down."


class NotFoundError(Exception):
    """modal.exception.NotFoundError, as the first exec into a not-yet-started sandbox raised it."""


class _Proc:
    """An exec'd process that has already exited 0 (the judge server, the readiness curl)."""

    returncode = 0

    def __init__(self):
        self.stdout, self.stderr = io.StringIO(""), io.StringIO("")

    def wait(self):
        return 0

    def poll(self):
        return 0


class _Image:
    def add_local_dir(self, *_a, **_k):
        return self

    def add_local_file(self, *_a, **_k):
        return self


class _Sandbox:
    def __init__(self, fake: _FakeModal, cmd_kwargs: dict):
        self.fake, self.kwargs = fake, cmd_kwargs
        self.object_id = f"sb-{len(fake.sandboxes)}"
        self.role = "verifier" if cmd_kwargs.get("gpu") else "agent"   # kda: only the judge has a GPU
        self.execs: list[tuple] = []
        self.terminated = False

    def exec(self, *args, **_kw):
        if not self.execs and self.fake.kill == self.role:
            # The launch exec into a sandbox whose container has not started yet (Modal's answer).
            raise NotFoundError(GONE)
        self.execs.append(args)
        return _Proc()

    def tunnels(self):
        # An IP literal: the agent's offline allowlist (resolve_egress) takes the judge's host from this
        # URL, and a made-up hostname would fail DNS for 30 s before the launch under test even begins.
        n = self.object_id.removeprefix("sb-")
        return {p: SimpleNamespace(url=f"https://10.0.0.{n}") for p in self.kwargs["encrypted_ports"]}

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True


class _FakeModal:
    """The slice of the `modal` module ModalBackend touches. `kill` names the role ("agent" or
    "verifier") whose sandbox dies right after launch: its first exec raises NotFoundError.
    `channel_url` is where the deployed channel service answers (ModalBackend.service_url)."""

    def __init__(self, kill: str | None = None, channel_url: str = "http://unused"):
        self.kill = kill
        self.sandboxes: list[_Sandbox] = []
        self.Image = SimpleNamespace(from_dockerfile=lambda *_a, **_k: _Image())
        self.Secret = SimpleNamespace(from_dict=lambda d: SimpleNamespace(env=d))
        self.Sandbox = SimpleNamespace(create=self._create)
        fn = SimpleNamespace(get_web_url=lambda: channel_url)
        self.Function = SimpleNamespace(from_name=lambda app, name, environment_name=None: fn)

    def _create(self, *_entrypoint, **kwargs):
        sb = _Sandbox(self, kwargs)
        self.sandboxes.append(sb)
        return sb

    def roles(self) -> list[tuple[str, bool]]:
        return [(sb.role, sb.terminated) for sb in self.sandboxes]


def _backend(fake: _FakeModal) -> ModalBackend:
    b = ModalBackend.__new__(ModalBackend)   # skip __init__: it imports modal and looks up the app
    b.modal, b.environment_name, b.app = fake, None, object()
    b._images, b._volumes = {}, {}
    return b


def _team(fake: _FakeModal, tmp: Path) -> tuple[list, list[str], Path]:
    trials, said = [], []
    run_dir = tmp / "run"
    run_team(load_task(KDA), OracleAgent(uses_judge=True), _backend(fake), run_dir=run_dir, size=2,
             channel="forum", agent_timeout_s=60, on_trial=trials.append, on_event=said.append)
    return trials, said, run_dir


def test_start_terminates_a_sandbox_whose_first_exec_fails():
    fake = _FakeModal(kill="verifier")
    backend = _backend(fake)
    backend.build("judge", str(KDA / "environment"))
    try:
        backend.start("judge", ["python3", "/judge_shim.py"], ports=[8082], resources={"gpus": 1, "gpu_type": "H100!"})
        raise AssertionError("start() must re-raise the failed launch exec")
    except NotFoundError as exc:
        assert "already shut down" in str(exc)
    assert fake.roles() == [("verifier", True)], "the sandbox start() created was left running"
    fake.kill = None
    h = backend.start("judge", ["python3", "/judge_shim.py"], ports=[8082], resources={"gpus": 1, "gpu_type": "H100!"})
    assert h.sb is fake.sandboxes[-1] and not h.sb.terminated, "a healthy start hands its live sandbox back"
    h.stop()
    assert h.sb.terminated
    print("ok: ModalBackend.start terminates a sandbox whose launch exec fails, and returns a healthy one")


@pytest.mark.parametrize("kill,per_member", [
    ("agent", [("verifier", True), ("agent", True)]),   # one agent sandbox died at launch
    ("verifier", [("verifier", True)]),                 # the other seven: the judge died at launch
])
def test_team_member_dying_at_launch_leaves_no_sandbox(channel_service, kill, per_member):
    fake = _FakeModal(kill=kill, channel_url=channel_service)
    with tempfile.TemporaryDirectory() as d:
        trials, said, run_dir = _team(fake, Path(d))
        assert Counter(fake.roles()) == Counter(per_member * 2), (kill, fake.roles())
        assert len(trials) == 2
        for t in trials:
            assert t.status == "error" and "already shut down" in t.usage["error"], (kill, t)
        recs = [json.loads(p.read_text()) for p in run_dir.glob(f"*/{layout.MEMBER_RESULT_FILE}")]
        assert [r["status"] for r in recs] == ["error", "error"], recs
        assert sum("agent phase crashed, recording as error" in m for m in said) == 2, said


def test_parallel_agent_dying_at_launch_leaves_no_sandbox():
    for kill, want in (("agent", [("verifier", True), ("agent", True)]),
                       ("verifier", [("verifier", True)])):
        fake = _FakeModal(kill=kill)
        with tempfile.TemporaryDirectory() as d:
            try:
                run_trial(load_task(KDA), OracleAgent(uses_judge=True), _backend(fake), run_dir=Path(d) / "parallel",
                          agent_timeout_s=60)
                raise AssertionError("the launch failure must surface from run_trial")
            except NotFoundError:
                pass
            assert fake.roles() == want, (kill, fake.roles())
    print("ok: a parallel agent whose agent or verifier dies at launch leaves no live sandbox")

