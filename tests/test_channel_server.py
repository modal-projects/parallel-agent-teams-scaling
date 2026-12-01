"""The channel service (services/channel_server.py) and its clients, without Modal.

Covers:
  1. durability batching: every write path only marks the state dirty; the lifespan committer
     coalesces writes into one commit per tick, retries a failed commit, keeps a write that lands
     mid-commit, and flushes once more on shutdown (even when it cancelled a commit in flight);
  2. the route cores: forum post validation, dedupe and id minting; orchestrator roster open,
     send (role routing, caps, uuid dedupe, seq), inbox filtering, derived worker status; torn lines;
  3. the client/server contract over real HTTP: build_app() served by uvicorn, driven by the real
     sandbox tools (sandbox_tools/comm.py and orch.py) and the host side (channels.ChannelRef,
     open_channel, mirror, orch_summary).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import time
import types
from pathlib import Path

import pytest

from agentteams import channels
from agentteams.services import channel_server as cs
from agentteams.stores.local import LocalRunStore

TOOLS = Path(__file__).resolve().parents[1] / "src" / "agentteams" / "sandbox_tools"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(cs, "_dirty", False)
    return tmp_path / "data"


# --------------------------------------------------------------------------- 1. durability batching

class _FakeCommit:
    """The async `commit` hook build_app() takes (on Modal: volume.commit.aio)."""

    def __init__(self, fail_times: int = 0, hang_first: bool = False):
        self.commits = 0
        self.calls = 0
        self.fail_times = fail_times
        self.hang_first = hang_first
        self.entered = asyncio.Event()
        self.release: asyncio.Event | None = None   # set by a test to hold a commit open

    async def __call__(self):
        self.calls += 1
        self.entered.set()
        if self.hang_first and self.calls == 1:
            await asyncio.Event().wait()   # never set: only a cancel gets us out
        if self.release is not None:
            await self.release.wait()
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("volume unavailable")
        self.commits += 1


def _lifespan(commit):
    web = cs.build_app(commit=commit)
    return web.router.lifespan_context(web)


async def _until(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.005)


@pytest.fixture
def fast_ticks(monkeypatch):
    monkeypatch.setattr(cs, "COMMIT_INTERVAL_S", 0.01)


def test_every_write_path_marks_dirty(data_dir):
    _, code = cs._forum_post_core("r1", {"author": "agent_0", "title": "t", "body": "b", "uuid": "u1"})
    assert code == 200 and cs._dirty, "a forum post must mark dirty"
    cs._dirty = False
    _, code = cs._orch_open_core("r1", {"orchestrator": "agent_0", "workers": ["agent_1"]})
    assert code == 200 and cs._dirty, "an orchestrator roster open must mark dirty"
    cs._dirty = False
    _, code = cs._orch_send_core("r1", {"author": "agent_0", "to": "agent_1", "kind": "assign",
                                        "title": "t", "body": "b", "uuid": "u2"})
    assert code == 200 and cs._dirty, "an orchestrator send must mark dirty"
    cs._dirty = False
    # A rejected write and a dedup hit write nothing, so they leave nothing to commit.
    _, code = cs._forum_post_core("r1", {"author": "agent_0", "title": "t", "body": "b", "uuid": "u1"})
    assert code == 200 and not cs._dirty
    _, code = cs._forum_post_core("r1", {"author": "agent_0", "title": "", "body": "b", "uuid": "u3"})
    assert code == 400 and not cs._dirty

    # No write path commits inline: `commit` is awaited only by the committer (periodic + final flush).
    code = [ln.split("#", 1)[0].strip() for ln in Path(cs.__file__).read_text(encoding="utf-8").splitlines()]
    assert [ln for ln in code if "commit()" in ln] == ["await commit()", "await commit()"]


def test_committer_coalesces_and_idles(fast_ticks, monkeypatch):
    async def go():
        commit = _FakeCommit()
        async with _lifespan(commit):
            for _ in range(5):
                cs._commit_soon()
            await _until(lambda: commit.commits == 1)
            await asyncio.sleep(0.05)              # several idle ticks
            assert commit.commits == 1 and not cs._dirty, "5 writes -> exactly one commit; idle ticks are free"
        assert commit.commits == 2, "shutdown flushes once more"

    monkeypatch.setattr(cs, "_dirty", False)
    asyncio.run(go())


def test_failed_commit_keeps_batch_pending(fast_ticks, monkeypatch):
    async def go():
        commit = _FakeCommit(fail_times=1)
        async with _lifespan(commit):
            cs._commit_soon()
            await _until(lambda: commit.commits == 1)
            assert commit.calls == 2 and not cs._dirty, "a failed commit re-arms the batch and the next tick retries"

    monkeypatch.setattr(cs, "_dirty", False)
    asyncio.run(go())


def test_write_during_commit_is_not_lost(fast_ticks, monkeypatch):
    async def go():
        commit = _FakeCommit()
        commit.release = asyncio.Event()
        async with _lifespan(commit):
            cs._commit_soon()
            await commit.entered.wait()            # the commit is now held open
            assert not cs._dirty, "the flag is cleared before the commit runs"
            cs._commit_soon()                      # lands while the commit is in flight
            commit.release.set()
            await _until(lambda: commit.commits == 2)

    monkeypatch.setattr(cs, "_dirty", False)
    asyncio.run(go())


def test_lifespan_flushes_on_shutdown_even_mid_commit(fast_ticks, monkeypatch):
    async def go():
        commit = _FakeCommit(hang_first=True)
        async with _lifespan(commit):
            cs._commit_soon()
            await commit.entered.wait()            # the committer is stuck inside its first commit
            assert not cs._dirty
        # the cancel cut that commit short; the unconditional final flush still lands
        assert commit.calls == 2 and commit.commits == 1

    monkeypatch.setattr(cs, "_dirty", False)
    asyncio.run(go())


def test_no_commit_hook_means_no_committer(fast_ticks, monkeypatch):
    # Run without a commit hook (a self-hosted service on a plain disk): writes still mark dirty and
    # the app starts and stops cleanly.
    async def go():
        async with _lifespan(None):
            cs._commit_soon()
            await asyncio.sleep(0.05)
            assert cs._dirty, "nothing consumes the flag without a committer"

    monkeypatch.setattr(cs, "_dirty", False)
    asyncio.run(go())


# --------------------------------------------------------------------------- 2. route cores

def test_forum_post_validation_dedupe_and_ids(data_dir):
    def post(**kw):
        p = {"author": "agent_1", "title": "tied embeddings", "body": "details", "uuid": "u"} | kw
        return cs._forum_post_core("ns", p)

    for bad, why in (({"title": ""}, "title must be a non-empty string"),
                     ({"title": "two\nlines"}, "control characters"),
                     ({"author": "a\tb"}, "control characters"),
                     ({"author": "x" * 65}, "author exceeds 64"),
                     ({"title": "x" * (cs.FORUM_TITLE_CAP + 1)}, "title exceeds"),
                     ({"body": "x" * (cs.FORUM_BODY_CAP + 1)}, "body exceeds"),
                     ({"best_score": "high"}, "best_score must be a number"),
                     ({"best_score": float("nan")}, "best_score must be finite")):
        r, code = post(**bad)
        assert code == 400 and why in r["error"], (bad, r)
    r, code = cs._forum_post_core("ns", ["not", "a", "dict"])
    assert code == 400

    r, code = post(uuid="a", best_score=71.4)
    assert code == 200 and r == {"ok": True, "id": "p00000", "dedup": False}
    r, code = post(uuid="a")
    assert code == 200 and r["dedup"] and r["id"] == "p00000", "a retried post never double-lands"
    r, _ = post(uuid="b", title="second", body="x" * 10)
    assert r["id"] == "p00001"
    index = cs._forum_index("ns", "")
    assert [p["id"] for p in index] == ["p00000", "p00001"]
    assert index[0]["best_score"] == 71.4 and index[1]["body_chars"] == 10
    assert all("body" not in p for p in index), "the index never carries bodies"
    assert [p["id"] for p in cs._forum_index("ns", "p00000")] == ["p00001"], "since is exclusive"

    # A torn trailing line: the next id comes from the last VALID row and the append starts a fresh line.
    with cs._forum_path("ns").open("a", encoding="utf-8") as f:
        f.write('{"id": "p00009", "ts"')
    r, _ = post(uuid="c")
    assert r["id"] == "p00002", r
    assert [x["id"] for x in cs._rows_tolerant(cs._forum_path("ns"))] == ["p00000", "p00001", "p00002"]


def test_namespace_is_path_sanitized(data_dir):
    assert cs._ns_dir("../../etc").parent == data_dir
    assert cs._ns_dir("").name == "default"


def test_orch_open_send_inbox_state(data_dir):
    ns = "ns1"
    # send before open -> 400 (the channel does not exist yet)
    r, code = cs._orch_send_core(ns, {"author": "agent_0", "to": "agent_1", "kind": "assign",
                                      "title": "t", "body": "b", "uuid": "u0"})
    assert code == 400 and "not been opened" in r["error"]
    # open: validation, then success, then idempotency (the stored roster wins)
    for bad in ({"orchestrator": "agent_0", "workers": []},
                {"orchestrator": "agent_0", "workers": ["agent_1", "agent_1"]},
                {"orchestrator": "agent_0", "workers": ["agent_0", "agent_1"]},
                {"orchestrator": "bad\nid", "workers": ["agent_1"]}):
        r, code = cs._orch_open_core(ns, bad)
        assert code == 400, bad
    ok, code = cs._orch_open_core(ns, {"orchestrator": "agent_0", "workers": ["agent_1", "agent_2"]})
    assert code == 200 and ok["ok"] and not ok["dedup"]
    again, code = cs._orch_open_core(ns, {"orchestrator": "agent_9", "workers": ["x"]})
    assert code == 200 and again["dedup"] and again["orchestrator"] == "agent_0" \
        and again["workers"] == ["agent_1", "agent_2"]

    def send(author, to, kind, title="t", body="b", uuid=None):
        return cs._orch_send_core(ns, {"author": author, "to": to, "kind": kind, "title": title,
                                       "body": body, "uuid": uuid or f"{author}-{to}-{kind}-{title}"})

    # role routing rules
    for author, to, kind, why in (("agent_1", "agent_2", "assign", "workers send report|note"),
                                  ("agent_0", "agent_1", "report", "orchestrator sends assign|note"),
                                  ("agent_0", "agent_7", "assign", "unknown worker"),
                                  ("agent_1", "agent_2", "report", "only address the orchestrator"),
                                  ("intruder", "agent_0", "report", "not on this run's roster"),
                                  ("agent_0", "agent_1", "chat", "kind must be one of")):
        r, code = send(author, to, kind)
        assert code == 400 and why in r["error"], (author, to, kind, r)
    r, code = send("agent_0", "agent_1", "assign", title="bad\ntitle")
    assert code == 400 and "control" in r["error"]
    r, code = send("agent_0", "agent_1", "assign", body="x" * (cs.ORCH_BODY_CAP + 1))
    assert code == 400 and "exceeds" in r["error"]

    # happy path: seq, dedupe, inbox filtering, derived status
    r1, code = send("agent_0", "agent_1", "assign", title="sweep the prior", uuid="a1")
    assert code == 200 and r1["seq"] == 1 and not r1["dedup"]
    rd, code = send("agent_0", "agent_1", "assign", title="sweep the prior", uuid="a1")
    assert code == 200 and rd["dedup"] and rd["seq"] == 1
    st, _ = cs._orch_state_core(ns)
    by = {w["id"]: w for w in st["workers"]}
    assert by["agent_1"]["status"] == "working" and by["agent_2"]["status"] == "unassigned"
    r2, code = send("agent_0", "all", "assign", title="everyone: baseline", uuid="a2")
    assert code == 200 and r2["seq"] == 2
    r3, code = send("agent_1", "agent_0", "report", title="best 71.4", uuid="r3")
    assert code == 200 and r3["seq"] == 3
    r4, code = send("agent_1", "agent_0", "note", title="question", uuid="n4")
    assert code == 200 and r4["seq"] == 4
    # inbox: agent_1 sees the direct + the broadcast assignment, never its own rows
    ib, code = cs._orch_inbox_core(ns, "agent_1", 0)
    assert code == 200 and [m["seq"] for m in ib["msgs"]] == [1, 2]
    ib, code = cs._orch_inbox_core(ns, "agent_1", 1)
    assert [m["seq"] for m in ib["msgs"]] == [2], "since is exclusive"
    ib, _ = cs._orch_inbox_core(ns, "agent_2", 0)
    assert [m["seq"] for m in ib["msgs"]] == [2], "agent_2 only sees the broadcast"
    ib, _ = cs._orch_inbox_core(ns, "agent_0", 0)
    assert [m["seq"] for m in ib["msgs"]] == [3, 4], "the orchestrator sees the report + note"
    # status: agent_1 reported (seq 3) AFTER its newest assignment (the broadcast, seq 2) -> idle;
    # agent_2 got the broadcast and never reported -> working
    st, _ = cs._orch_state_core(ns)
    by = {w["id"]: w for w in st["workers"]}
    assert by["agent_1"]["status"] == "idle" and by["agent_1"]["reported"]["title"] == "best 71.4"
    assert by["agent_2"]["status"] == "working" and by["agent_2"]["assigned"]["seq"] == 2
    assert by["agent_1"]["n_assign"] == 2 and by["agent_1"]["n_report"] == 1
    assert st["n_msgs"] == 4 and st["last_seq"] == 4
    # unopened namespace: inbox/state are 404, not empty
    _, code = cs._orch_inbox_core("nope", "agent_1", 0)
    assert code == 404
    _, code = cs._orch_state_core("nope")
    assert code == 404


def test_orch_torn_line(data_dir):
    ns = "ns2"
    cs._orch_open_core(ns, {"orchestrator": "agent_0", "workers": ["agent_1"]})
    cs._orch_send_core(ns, {"author": "agent_0", "to": "agent_1", "kind": "assign", "title": "a",
                            "body": "b", "uuid": "u1"})
    path = cs._orch_path(ns)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"kind":"assign","seq":9')  # torn, no newline
    r, code = cs._orch_send_core(ns, {"author": "agent_1", "to": "agent_0", "kind": "report",
                                      "title": "done", "body": "b", "uuid": "u2"})
    assert code == 200 and r["seq"] == 2, r
    rows = cs._rows_tolerant(path)
    assert all(isinstance(x, dict) for x in rows) and rows[-1]["seq"] == 2


# --------------------------------------------------------------------------- 3. over real HTTP

def _load(name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, TOOLS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeClock:
    """orch.py's `wait` blocks on time.monotonic()/time.sleep(); this clock makes an empty wait return
    at once (time.time stays real: worker idleness is measured against the server's timestamps)."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s

    time = staticmethod(time.time)


class _Backend:
    """A backend that knows where the channel service is (ModalBackend.service_url on Modal)."""

    def __init__(self, base_url: str):
        self.base_url = base_url

    def service_url(self, app: str, name: str) -> str:
        assert (app, name) == (channels.SERVICES_APP, channels.CHANNEL_SERVICE)
        return self.base_url


def _run(tool, argv, prefix: str):
    """main() + the __main__ wrapper's telemetry write; returns (rc, stdout, stderr)."""
    tool._TELEMETRY.update({k: None for k in tool._TELEMETRY})
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = tool.main(argv)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 2
    key = "post_id" if prefix == "comm" else "seq"
    tool._log_activity(tool._TELEMETRY["cmd"] or argv[0], tool._TELEMETRY[key], rc == 0)
    return rc, out.getvalue(), err.getvalue()


def test_open_channel_checks_the_service_first(channel_service, monkeypatch):
    said = []
    ref = channels.open_channel(_Backend(channel_service), namespace="g/run__team__salt", say=said.append)
    assert ref.url == f"{channel_service}/g_run__team__salt", "the namespace is one sanitized path segment"
    assert ref.healthy() and said == ["channel service ready"]
    assert ref.forum_dump() == [] and ref.orch_dump() == []

    with pytest.raises(SystemExit, match="service_url"):
        channels.open_channel(object(), namespace="x", say=said.append)
    monkeypatch.setattr(channels.time, "sleep", lambda _s: None)
    with pytest.raises(SystemExit, match="not reachable"):
        channels.open_channel(_Backend("http://127.0.0.1:9"), namespace="x", say=said.append)


def test_forum_round_trip_with_comm_tool(channel_service, tmp_path, monkeypatch):
    comm = _load("comm.py", "comm_round_trip")
    ref = channels.open_channel(_Backend(channel_service), namespace="run__team__s1", say=lambda _m: None)
    monkeypatch.setenv("BUS_URL", ref.url)
    monkeypatch.delenv("FORUM_LIST_K", raising=False)

    def as_agent(who: str):
        monkeypatch.setenv("AGENT_ID", who)
        d = tmp_path / who
        d.mkdir(exist_ok=True)
        monkeypatch.setattr(comm, "CURSOR_FILE", d / ".comm_cursor")
        monkeypatch.setattr(comm, "ACTIVITY_LOG", d / "forum_activity.jsonl")
        monkeypatch.setattr(comm, "SUBMISSIONS_LOG", d / "submissions.jsonl")
        return d

    d1 = as_agent("agent_1")
    rc, out, err = _run(comm, ["list"], "comm")
    assert rc == 0 and "no posts yet" in out, (rc, out, err)
    # the best valid submission (max direction) is attached to the post automatically
    (d1 / "submissions.jsonl").write_text("\n".join(json.dumps(r) for r in (
        {"valid": True, "score": 70.1, "score_direction": "max"},
        {"valid": True, "score": 71.4, "score_direction": "max"},
        {"valid": False, "score": 99.0, "score_direction": "max"},
    )) + "\n")
    rc, out, err = _run(comm, ["post", "--title", "tau=0.3 -> 71.4", "--content", "sweep table\n"], "comm")
    assert rc == 0 and "posted p00000" in out, (rc, out, err)
    rc, out, err = _run(comm, ["post", "--title", "x" * 121, "--content", "y"], "comm")
    assert rc == 2 and "cap 120" in err, "the title cap is checked client-side"

    d2 = as_agent("agent_2")
    (d2 / "note.md").write_text("A multi-line note.\nWith a second line.\n")
    rc, out, err = _run(comm, ["post", "--title", "a dead end", "--content-file", str(d2 / "note.md")], "comm")
    assert rc == 0 and "posted p00001" in out, (rc, out, err)
    rc, out, err = _run(comm, ["list"], "comm")
    rows = [ln for ln in out.splitlines() if ln.startswith("p")]
    assert rc == 0 and len(rows) == 2 and all("NEW" in r for r in rows), out
    assert rows[0].startswith("p00000  agent_1") and "best=71.4" in rows[0] and '"tau=0.3 -> 71.4"' in rows[0]
    assert "best=-" in rows[1], "no submissions -> no best score"
    assert (d2 / ".comm_cursor").read_text().strip() == "p00001"
    rc, out, err = _run(comm, ["list"], "comm")
    assert rc == 0 and "2 post(s), 0 new" in out
    rc, out, err = _run(comm, ["read", "p00000"], "comm")
    assert rc == 0 and "p00000  agent_1" in out and "sweep table" in out
    rc, out, err = _run(comm, ["read", "p00042"], "comm")
    assert rc == 2 and "HTTP 404" in err, "an unknown post id is a server verdict (exit 2), not network trouble"
    telemetry = [json.loads(x) for x in (d2 / "forum_activity.jsonl").read_text().splitlines()]
    assert [(r["cmd"], r["post_id"], r["ok"]) for r in telemetry] == [
        ("post", "p00001", True), ("list", None, True), ("list", None, True), ("read", "p00000", True),
        ("read", "p00042", False)]

    # the host's mirror: every row with its body, written into the run store
    rows = ref.forum_dump()
    assert [(r["id"], r["author"], r["best_score"]) for r in rows] == [("p00000", "agent_1", 71.4),
                                                                        ("p00001", "agent_2", None)]
    assert rows[1]["body"].startswith("A multi-line note.")
    store = LocalRunStore(tmp_path / "run")
    said = []
    assert channels.mirror(store, "team", "forum", ref, said.append, when="final") == rows
    mirrored = [json.loads(x) for x in store.read_text("bus/team/forum/posts.jsonl").splitlines()]
    assert mirrored == rows and said == ["forum: mirrored 2 post(s) to the run store (final)"]

    # unreachable service: the mirror is skipped, never raised
    dead = channels.ChannelRef(url="http://127.0.0.1:9/ns")
    monkeypatch.setattr(channels.time, "sleep", lambda _s: None)
    assert channels.mirror(store, "team", "forum", dead, said.append, when="final") is None
    assert "mirror SKIPPED" in said[-1]


@pytest.fixture
def orch_tool(channel_service, tmp_path, monkeypatch):
    orch = _load("orch.py", "orch_round_trip")
    monkeypatch.setattr(orch, "time", _FakeClock())
    ref = channels.ChannelRef(url=f"{channel_service}/run__team__o1")
    monkeypatch.setenv("BUS_URL", ref.url)
    monkeypatch.setenv("ORCH_ID", "agent_0")
    monkeypatch.setenv("ORCH_WAIT_S", "1")
    for var in ("ORCH_IDLE_WAKE_S", "ORCH_BUDGET_S"):
        monkeypatch.delenv(var, raising=False)

    def as_agent(who: str):
        monkeypatch.setenv("AGENT_ID", who)
        d = tmp_path / who
        d.mkdir(exist_ok=True)
        monkeypatch.setattr(orch, "CURSOR_FILE", d / ".orch_cursor")
        monkeypatch.setattr(orch, "ACTIVITY_LOG", d / "orch_activity.jsonl")

    return types.SimpleNamespace(orch=orch, ref=ref, as_agent=as_agent,
                                 run=lambda argv: _run(orch, argv, "orch"))


def test_orchestrator_round_trip_with_orch_tool(orch_tool, tmp_path, monkeypatch):
    t, ref = orch_tool, orch_tool.ref
    # channel not open yet: wait/status say so with exit 2 (a verdict), not a crash
    t.as_agent("agent_1")
    rc, out, err = t.run(["wait", "--timeout", "5"])
    assert rc == 2 and "not open" in err, (rc, out, err)
    rc, out, err = t.run(["status"])
    assert rc == 2 and "not open" in err
    opened = ref.orch_open("agent_0", ["agent_1", "agent_2"])
    assert opened["ok"] and not opened["dedup"]
    assert ref.orch_open("agent_0", ["agent_1", "agent_2"])["dedup"], "a retried open returns the stored roster"
    bad = ref.orch_open("agent_0", [])
    assert bad["ok"] is False and "workers" in bad["error"], "an HTTP 400 is the server's verdict, returned as-is"

    # worker waits with nothing pending -> clean timeout, exit 0, told to wait again
    rc, out, err = t.run(["wait", "--timeout", "1"])
    assert rc == 0 and "no assignment yet" in out, (rc, out, err)
    # client-side role guard: a worker cannot assign
    rc, out, err = t.run(["assign", "agent_2", "--title", "x", "--content", "y"])
    assert rc == 2 and "only the orchestrator" in err

    # orchestrator assigns (a file body), cannot report, can note
    t.as_agent("agent_0")
    (tmp_path / "task.md").write_text("Sweep tau in {0.1,0.3,1.0}; report the best score.\n", encoding="utf-8")
    rc, out, err = t.run(["assign", "agent_1", "--title", "sweep tau", "--content-file", str(tmp_path / "task.md")])
    assert rc == 0 and "sent assign to agent_1 (seq 1)" in out, (rc, out, err)
    rc, out, err = t.run(["report", "--title", "x", "--content", "y"])
    assert rc == 2 and "does not report" in err
    rc, out, err = t.run(["note", "--title", "x", "--content", "y"])
    assert rc == 2 and "needs a recipient" in err
    rc, out, err = t.run(["assign", "agent_7", "--title", "x", "--content", "y"])
    assert rc == 2 and "unknown worker" in err, "a server-side routing rejection is exit 2"
    rc, out, err = t.run(["status"])
    assert rc == 0 and "agent_1    working" in out and "agent_2    unassigned" in out, out

    # worker: wait returns on arrival, prints the body, advances the durable cursor
    t.as_agent("agent_1")
    rc, out, err = t.run(["wait", "--timeout", "5"])
    assert rc == 0 and "ASSIGNMENT from agent_0" in out and "Sweep tau" in out and "report --title" in out, out
    assert (tmp_path / "agent_1" / ".orch_cursor").read_text().strip() == "1"
    rc, out, err = t.run(["inbox"])
    assert rc == 0 and "no new messages" in out, out
    rc, out, err = t.run(["inbox", "--all"])
    assert rc == 0 and "Sweep tau" in out, "--all re-prints without moving the cursor back"
    # agent_2 never got anything (direct assignment) — its wait times out
    t.as_agent("agent_2")
    rc, out, err = t.run(["wait", "--timeout", "1"])
    assert rc == 0 and "no assignment yet" in out
    # worker reports (inline body) and is told to wait again
    t.as_agent("agent_1")
    rc, out, err = t.run(["report", "--title", "best 71.4 at tau=0.3", "--content", "table...\n"])
    assert rc == 0 and "sent report to agent_0 (seq 2)" in out and "wait for your next assignment" in out
    rc, out, err = t.run(["note", "agent_2", "--title", "x", "--content", "y"])
    assert rc == 2 and "only address the orchestrator" in err
    # a worker's history is only its own line
    rc, out, err = t.run(["history"])
    assert rc == 0 and out.count("[seq ") == 2, out

    # orchestrator: wait returns the report + the idle roster line + the assign hint
    t.as_agent("agent_0")
    rc, out, err = t.run(["wait", "--timeout", "5"])
    assert rc == 0 and "REPORT from agent_1" in out and "best 71.4" in out, out
    assert "idle: agent_1" in out and "unassigned: agent_2" in out and "assign <worker>" in out, out
    # nothing new + idle workers -> the timeout message names them
    rc, out, err = t.run(["wait", "--timeout", "1"])
    assert rc == 0 and "no active assignment: agent_1, agent_2" in out, out
    rc, out, err = t.run(["assign", "all", "--title", "baseline", "--content", "run the starter"])
    assert rc == 0 and "sent assign to all (seq 3)" in out
    rc, out, err = t.run(["history", "--full"])
    assert rc == 0 and out.count("--- [seq ") == 3, out
    rc, out, err = t.run(["status"])
    assert "agent_1    working" in out and "agent_2    working" in out, out
    monkeypatch.setenv("ORCH_BUDGET_S", "43200")
    rc, out, err = t.run(["status"])
    assert "run clock: 0m elapsed of 12h00m (" in out, out
    rc, out, err = t.run(["wait", "--timeout", "1"])
    assert "Every worker is busy" in out and "run clock:" in out, out

    # telemetry: one row per invocation, failures included, seq stamped on sends/receives
    rows = [json.loads(x) for x in (tmp_path / "agent_0" / "orch_activity.jsonl").read_text().splitlines()]
    assert [r["cmd"] for r in rows[:3]] == ["assign", "report", "note"] and rows[0]["ok"] and rows[0]["seq"] == 1
    assert rows[1]["ok"] is False and rows[2]["ok"] is False
    rows1 = [json.loads(x) for x in (tmp_path / "agent_1" / "orch_activity.jsonl").read_text().splitlines()]
    assert any(r["cmd"] == "wait" and r["seq"] == 1 and r["ok"] for r in rows1)

    # the host's mirror and the run summary's message counts
    dump = ref.orch_dump()
    assert [r["kind"] for r in dump] == ["open", "assign", "report", "assign"]
    store = LocalRunStore(tmp_path / "run")
    said = []
    assert channels.mirror(store, "team", "orchestrator", ref, said.append, when="periodic 1") == dump
    assert [json.loads(x) for x in store.read_text("bus/team/orch/messages.jsonl").splitlines()] == dump
    assert said == ["orchestrator: mirrored 3 message(s) to the run store (periodic 1)"]
    assert channels.orch_summary(dump) == {
        "orchestrator": "agent_0", "workers": ["agent_1", "agent_2"], "messages": 3,
        "assign": 2, "report": 1, "note": 0,
        "per_worker": {"agent_1": {"assigns": 2, "reports": 1}, "agent_2": {"assigns": 1, "reports": 0}}}
    assert channels.orch_summary(None) is None


def test_orchestrator_wait_wakes_on_an_idle_worker(orch_tool, tmp_path, monkeypatch):
    """The orchestrator's `wait` must also wake on 'somebody has nothing to do'. An idle worker sends
    no message, so an inbox-only wait sleeps through exactly the event that needs a decision. Workers'
    waits are untouched — a worker never learns anything about another worker."""
    t, ref = orch_tool, orch_tool.ref
    orch = t.orch

    # --- the classifier, on synthetic state (no clock games)
    now = 1_000_000.0
    state = {"opened_at": now - 600, "workers": [
        {"id": "agent_1", "status": "working", "assigned": {"ts": now - 300}, "reported": None},
        {"id": "agent_2", "status": "idle", "assigned": {"ts": now - 400}, "reported": {"ts": now - 90}},
        {"id": "agent_3", "status": "idle", "assigned": {"ts": now - 400}, "reported": {"ts": now - 10}},
        {"id": "agent_4", "status": "unassigned", "assigned": None, "reported": None},
    ]}
    got = orch._starving(state, 60, now=now)
    assert [w for w, _, _ in got] == ["agent_4", "agent_2"], got
    assert dict((w, s) for w, s, _ in got) == {"agent_4": "unassigned", "agent_2": "idle"}
    assert got[0][2] == 600 and got[1][2] == 90, "unassigned measures from the roster open, idle from its report"
    assert orch._starving(state, 0, now=now) == [], "0 disables (the control arm)"
    assert orch._starving(None, 60, now=now) == [], "an unreachable bus must not crash the wait"
    assert orch._starving({"opened_at": now, "workers": [{"id": "a", "status": "idle", "reported": None}]},
                          60, now=now) == [], "a malformed row is skipped, not raised"

    # --- end to end against the live service
    monkeypatch.setattr(orch, "IDLE_WAKE_MIN_BLOCK_S", 0)   # the anti-busy-loop floor, not under test here
    monkeypatch.setenv("ORCH_IDLE_WAKE_S", "1")
    ref.orch_open("agent_0", ["agent_1", "agent_2"])
    t.as_agent("agent_0")
    rc, out, err = t.run(["assign", "agent_1", "--title", "go", "--content", "b"])
    assert rc == 0, err
    time.sleep(1.05)                        # agent_2 has now been unassigned longer than the threshold

    rc, out, err = t.run(["wait", "--timeout", "30"])
    assert rc == 0 and "have nothing to do" in out and "agent_2 unassigned for" in out, (rc, out)
    assert "agent_1" not in out.split("have nothing to do")[1], "a working worker is not starving"
    assert "assign <worker>" in out, "the wake must say what to do next"
    assert json.loads((tmp_path / "agent_0" / "orch_activity.jsonl").read_text().strip().splitlines()[-1]
                      )["wake"] == "idle", "the wake reason is recorded for the readout"

    # a real report still wins: it returns with the message, not the idle notice
    t.as_agent("agent_1")
    rc, out, err = t.run(["report", "--title", "done 71.4", "--content", "table"])
    assert rc == 0, err
    t.as_agent("agent_0")
    rc, out, err = t.run(["wait", "--timeout", "30"])
    assert rc == 0 and "REPORT from agent_1" in out and "have nothing to do" not in out, out

    # the control arm: 0 disables the wake, so it blocks to the timeout as before
    monkeypatch.setenv("ORCH_IDLE_WAKE_S", "0")
    rc, out, err = t.run(["wait", "--timeout", "1"])   # clamped up to the 5s floor
    assert rc == 0 and "nothing new in 5s" in out and "have nothing to do" not in out, out

    # a WORKER never gets the early return and never hears about anyone else
    monkeypatch.setenv("ORCH_IDLE_WAKE_S", "1")
    t.as_agent("agent_2")
    rc, out, err = t.run(["wait", "--timeout", "1"])
    assert rc == 0 and "no assignment yet" in out, out
    assert "agent_1" not in out and "nothing to do" not in out, "workers stay blind to each other"
