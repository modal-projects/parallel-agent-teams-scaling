"""The console (`agentteams console`): what it reads from a run store, and what its local server answers.

`sample_runs` writes two runs in the layout the harness writes (stores/layout.py, team.py): a finished forum team
of three, and two independent agents that are still running on a task where a lower score is better."""
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from agentteams.console import data, server

NOW = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
TEAM = "demo__points__claude-opus"           # the team's id: <task>__<agent>, `/` written as `__`
SOLO = "demo__fit__codex-gpt"


def _iso(start: datetime, seconds: float) -> str:
    return (start + timedelta(seconds=seconds)).isoformat()


def _write(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rows if isinstance(rows, str) else "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _claude_log(calls: list[tuple[str, str]], say: str, *, open_call: str | None = None) -> str:
    """A Claude Code stream-json log: finished tool calls, one line of text, then maybe a call with no result yet."""
    lines = []
    for i, (name, command) in enumerate(calls):
        lines.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"t{i}", "name": name, "input": {"command": command}}]}})
        lines.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}]}})
    lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": say}]}})
    if open_call:
        lines.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "open", "name": "Bash", "input": {"command": open_call}}]}})
    return "".join(json.dumps(x) + "\n" for x in lines)


def sample_runs(root, now: datetime = NOW) -> None:
    # ---- a finished forum team of three: agent_1 leads with 0.71
    start = now - timedelta(hours=30)
    run = root / "points-opus-forum3"
    _write(run / "config.json", json.dumps({
        "run_name": "points-opus-forum3", "group": None, "created_at": start.isoformat(), "backend": "modal",
        "agent": {"cli": "claude", "model": "claude-opus-5-5"}, "tasks": ["demo/points"], "agent_timeout_s": 7200,
        "team": {"size": 3, "channel": "forum", "mirror_every_s": 1800}}))
    _write(run / "heartbeat.json", json.dumps({"ts": _iso(start, 7300), "status": "finished", "trials_done": 3, "trials_total": 3}))
    finals = {0: 0.62, 1: 0.71, 2: None}
    _write(run / "results.jsonl", [
        {"id": f"{TEAM}__agent_{i}", "task_id": "demo/points", "status": "success" if s is not None else "error",
         "score": s, "score_direction": "max", "reward": s or 0.0, "usage": {"cost_usd": 1.5 + i}} for i, s in finals.items()])
    _write(run / "bus" / TEAM / "launch.json", json.dumps({"at": start.isoformat(), "members": ["agent_0", "agent_1", "agent_2"],
                                                         "bus_url": "https://channels.example/ns"}))
    posts = [("p00001", 900, "agent_0", "NEW grid start scores 0.41", "A plain 4x3 grid. `python grid.py`"),
             ("p00002", 1500, "agent_1", "CLAIM hex packing", "I take the hex layout.\n\n- rows offset by half a step"),
             ("p00003", 2400, "agent_1", "WIN hex packing 0.66", "| layout | score |\n|---|---|\n| hex | 0.66 |"),
             ("p00004", 3000, "agent_2", "DEAD random restarts", "500 restarts never beat the grid."),
             ("p00005", 4200, "agent_0", "BANKED hex plus jitter 0.62", "token=abcdefgh12345678 leaked in my shell"),
             ("p00006", 5400, "agent_1", "WIN boundary points 0.71", "Move four points onto the boundary.")]
    _write(run / "bus" / TEAM / "forum" / "posts.jsonl",
           [{"id": p, "ts": _iso(start, t), "author": a, "title": title, "body": body, "best_score": None} for p, t, a, title, body in posts])
    subs = {0: [(600, 0.41), (2000, 0.55), (4000, 0.62)], 1: [(1300, 0.48), (2300, 0.66), (5300, 0.71)], 2: [(2800, 0.39)]}
    reads = {0: ["p00002", "p00003"], 1: ["p00001", "p00004"], 2: ["p00001", "p00003", "p00003"]}
    for i in range(3):
        logs = run / f"{TEAM}__agent_{i}" / "agent_logs" / "agent"
        rows = []
        for k, (t, s) in enumerate(subs[i]):   # a task's own submit tool: a `started` row, then a `done` row
            rows.append({"ts": _iso(start, t - 40), "status": "started", "submission_uuid": f"u{i}{k}"})
            rows.append({"ts": _iso(start, t), "status": "done", "submission_uuid": f"u{i}{k}", "valid": True, "score": s,
                         "score_direction": "max", "summary": f"min distance {s}"})
        if i == 2:
            rows.append({"ts": _iso(start, 3500), "status": "cooldown"})
            rows.append({"ts": _iso(start, 3600), "status": "error", "submission_uuid": "bad", "error": "points outside the square"})
        _write(logs / "submissions.jsonl", rows)
        _write(logs / "forum_activity.jsonl",
               [{"ts": _iso(start, t), "cmd": "post", "ok": True, "post_id": p} for p, t, a, *_ in posts if a == f"agent_{i}"]
               + [{"ts": _iso(start, 3100 + 60 * k), "cmd": "read", "ok": True, "post_id": p} for k, p in enumerate(reads[i])]
               + [{"ts": _iso(start, 3000), "cmd": "read", "ok": False, "post_id": "p00009"}])
        _write(logs / "agent_output.log", _claude_log([("Bash", "python hex.py --n 12"), ("Read", "notes.md")], "The hex layout wins."))

    # ---- two independent agents, still running, on a task where lower is better; in a group
    start = now - timedelta(minutes=20)
    run = root / "sweep" / "fit-codex-solo2"
    _write(run / "config.json", json.dumps({
        "run_name": "fit-codex-solo2", "group": "sweep", "created_at": start.isoformat(), "backend": "docker",
        "agent": {"cli": "codex", "model": "gpt-5.6-sol"}, "tasks": ["demo/fit"], "agent_timeout_s": 3600, "team": None}))
    _write(run / "heartbeat.json", json.dumps({"ts": _iso(now, -10), "status": "running", "trials_done": 0, "trials_total": 2}))
    for i, scores in enumerate([[(300, 3.2), (800, 2.5)], [(500, 2.9)]]):   # the generic submit tool: one row per graded submission
        logs = run / f"{SOLO}__rep{i}" / "agent_logs" / "agent"
        _write(logs / "submissions.jsonl", [{"ts": _iso(start, t), "uuid": f"g{i}{k}", "valid": True, "score": s, "score_direction": "min"}
                                            for k, (t, s) in enumerate(scores)])
        _write(logs / "agent_output.log", "".join(json.dumps(x) + "\n" for x in [
            {"type": "item.completed", "item": {"id": "c1", "type": "command_execution", "command": "python fit.py"}},
            {"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "Trying a wider basis."}},
            {"type": "item.started", "item": {"id": "c2", "type": "command_execution", "command": "python fit.py --basis 12"}}]))


@pytest.fixture
def lib(tmp_path):
    sample_runs(tmp_path)
    return data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp)


TEAM_RUN, SOLO_RUN = "local:points-opus-forum3", "local:sweep/fit-codex-solo2"


def test_runs_are_found_at_both_depths_and_running_ones_come_first(lib):
    cards = lib.runs()
    assert [c["id"] for c in cards] == [SOLO_RUN, TEAM_RUN]
    solo, team = cards
    assert (solo["status"], solo["kind"], solo["group"], solo["agents"], solo["cli"]) == ("live", "agents", "sweep", 2, "codex")
    assert solo["lower"] and solo["best"] == 2.5 and solo["elapsed_s"] == 1200      # the best so far, from submissions
    assert (team["status"], team["kind"], team["team_size"], team["channel"]) == ("finished", "team", 3, "forum")
    assert team["best"] == 0.71 and team["graded"] == 3 and not team["lower"] and "units" not in team


def test_a_team_is_one_unit_with_its_members_curve_and_leader(lib):
    run = lib.run(TEAM_RUN)
    (unit,) = run["units"]
    assert (unit["id"], unit["kind"], unit["task"], unit["agents"], unit["posts"]) == (TEAM, "team", "demo/points", 3, 6)
    assert unit["best"] == 0.71 and unit["graded"] and unit["leader"] == f"{TEAM}__agent_1"
    assert unit["curve"] == [[600, 0.41], [1300, 0.48], [2000, 0.55], [2300, 0.66], [5300, 0.71]]
    a0, a1, a2 = unit["members"]
    assert [m["name"] for m in unit["members"]] == ["agent_0", "agent_1", "agent_2"]
    assert (a1["final"], a1["best"], a1["submissions"], a1["valid"], a1["posts"], a1["reads"]) == (0.71, 0.71, 3, 3, 3, 2)
    assert a0["read_ids"] == ["p00002", "p00003"] and a0["cost"] == 1.5 and a0["now"]["state"] == "done"
    # agent_2 failed at the end: no grade, but its own best submission and its failed one still count
    assert (a2["status"], a2["final"], a2["best"], a2["submissions"], a2["valid"]) == ("error", None, 0.39, 2, 1)
    assert run["span_s"] == 7200 and run["now_s"] is None and all(not k.startswith("_") for k in a0)


def test_independent_agents_are_one_unit_per_task_and_lower_can_be_better(lib):
    run = lib.run(SOLO_RUN)
    (unit,) = run["units"]
    assert (unit["id"], unit["kind"], unit["channel"], unit["posts"]) == ("agents:demo/fit", "agents", None, None)
    assert unit["best"] == 2.5 and not unit["graded"] and unit["leader"] == f"{SOLO}__rep0"
    assert unit["curve"] == [[300, 3.2], [500, 2.9], [800, 2.5]]
    rep0 = unit["members"][0]
    assert (rep0["name"], rep0["status"], rep0["best"], rep0["curve"]) == ("rep0", "running", 2.5, [[300, 3.2], [800, 2.5]])
    assert rep0["now"] == {"state": "tool", "label": "Running shell", "detail": "python fit.py --basis 12"}
    assert run["now_s"] == 1200 and run["status"] == "live"


def test_a_running_run_with_an_old_heartbeat_is_stalled(tmp_path):
    sample_runs(tmp_path)
    late = data.Library([data.LocalFiles(tmp_path)], now=lambda: NOW.timestamp() + 600)
    assert late.run(SOLO_RUN)["status"] == "stalled"
    assert next(c for c in late.runs() if c["id"] == SOLO_RUN)["best"] == 2.5       # still read: it may only be late
    dead = data.Library([data.LocalFiles(tmp_path)], now=lambda: NOW.timestamp() + 7200)
    card = next(c for c in dead.runs() if c["id"] == SOLO_RUN)
    assert card["status"] == "stalled" and card["best"] is None and SOLO_RUN in dead._heads   # listed as it was left
    assert dead.run(SOLO_RUN)["best"] == 2.5                                         # opening it still reads its agents
    (tmp_path / "sweep" / "fit-codex-solo2" / "STOP").write_text("stop\n")
    assert data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp).run(SOLO_RUN)["status"] == "stopping"


def test_forum_index_since_and_one_post(lib):
    posts = lib.forum(TEAM_RUN, TEAM)
    assert [p["id"] for p in posts] == [f"p0000{i}" for i in range(1, 7)]
    assert posts[2] == {"id": "p00003", "t": 2400, "author": "agent_1", "title": "WIN hex packing 0.66", "best_score": None}
    assert [p["id"] for p in lib.forum(TEAM_RUN, TEAM, since="p00004")] == ["p00005", "p00006"]
    assert lib.post(TEAM_RUN, TEAM, "p00002")["body"].startswith("I take the hex layout.")
    assert lib.post(TEAM_RUN, TEAM, "p00005")["body"] == "token=[redacted] leaked in my shell"   # credentials are blanked
    assert lib.post(TEAM_RUN, TEAM, "p00099") is None and lib.post(TEAM_RUN, TEAM, "../config") is None
    assert lib.forum(TEAM_RUN, "no-such-team") is None and lib.forum(SOLO_RUN, TEAM) is None


def test_forum_rows_with_an_id_the_service_never_gives_are_dropped(tmp_path):
    sample_runs(tmp_path)
    mirror = tmp_path / "points-opus-forum3" / "bus" / TEAM / "forum" / "posts.jsonl"
    mirror.write_text(mirror.read_text() + json.dumps({"id": "<img src=x>", "ts": NOW.isoformat(), "author": "agent_0", "title": "x"}) + "\n")
    lib = data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp)
    assert [p["id"] for p in lib.forum(TEAM_RUN, TEAM)] == [f"p0000{i}" for i in range(1, 7)]


def test_a_running_team_reads_its_forum_from_the_channel_service(tmp_path):
    sample_runs(tmp_path)
    run = tmp_path / "points-opus-forum3"
    (run / "heartbeat.json").write_text(json.dumps({"ts": NOW.isoformat(), "status": "running"}))
    asked = []

    def fetch(url):
        asked.append(url)
        return {"posts": [{"id": "p00007", "ts": NOW.isoformat(), "author": "agent_2", "title": "live post"}]}
    live = data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp, fetch=fetch)
    assert [p["id"] for p in live.forum(TEAM_RUN, TEAM, since="p00006")] == ["p00007"]
    assert asked == ["https://channels.example/ns/forum/posts?since=p00006"]

    def down(url):
        raise OSError("unreachable")
    offline = data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp, fetch=down)
    assert len(offline.forum(TEAM_RUN, TEAM)) == 6                               # the copy in the run store


def test_one_agent_has_its_submissions_activity_and_latest_steps(lib):
    a2 = lib.agent(TEAM_RUN, f"{TEAM}__agent_2")
    assert a2["submissions"] == [
        {"t0": 2760, "t": 2800, "score": 0.39, "valid": True, "note": "min distance 0.39"},
        {"t0": 3600, "t": 3600, "score": None, "valid": False, "note": "points outside the square"}]   # the cooldown row is no submission
    assert [(a["cmd"], a["post"]) for a in a2["activity"]] == [("post", "p00004"), ("read", "p00001"), ("read", "p00003"), ("read", "p00003")]
    assert a2["log"] and a2["steps"] == [
        {"k": "text", "text": "The hex layout wins."},
        {"k": "tool", "name": "Read", "text": "notes.md", "running": False},
        {"k": "tool", "name": "Bash", "text": "python hex.py --n 12", "running": False}]
    codex = lib.agent(SOLO_RUN, f"{SOLO}__rep1")
    assert codex["steps"][0] == {"k": "tool", "name": "shell", "text": "python fit.py --basis 12", "running": True}
    assert codex["steps"][1] == {"k": "text", "text": "Trying a wider basis."}


def test_an_id_that_the_listing_did_not_produce_is_never_a_path(lib, tmp_path):
    (tmp_path.parent / "secret.txt").write_text("x")
    assert lib.run("local:../secret.txt") is None and lib.run("modal:points-opus-forum3") is None and lib.run("") is None
    assert lib.agent(TEAM_RUN, "../../secret.txt") is None and lib.agent(TEAM_RUN, "bus") is None


def test_tail_steps_marks_only_the_open_call_as_running():
    steps, state = data.tail_steps(_claude_log([("Bash", "ls")], "Now the build.", open_call="make -j8"))
    assert state == "tool" and steps[0] == {"k": "tool", "name": "Bash", "text": "make -j8", "running": True}
    assert steps[-1]["running"] is False and data.tail_steps(None) == ([], None)
    assert data.tail_steps("not json\n{broken")[0] == []


def test_best_curve_and_redact():
    assert data.best_curve([(10, 1.0), (5, 0.5), (20, 0.8), (30, 2.0)]) == [[5, 0.5], [10, 1.0], [30, 2.0]]
    assert data.best_curve([(5, 3.0), (10, 4.0), (20, 2.0)], lower=True) == [[5, 3.0], [20, 2.0]]
    assert data.redact("Authorization: Bearer abcdefghijklmnop1234") == "Authorization: Bearer [redacted]"
    assert data.redact("export ANTHROPIC_API_KEY=sk-ant-abcdefghijklmnop") == "export ANTHROPIC_API_KEY=[redacted]"
    assert data.redact("plain text") == "plain text" and data.redact(None) is None


class _FakeVolume:
    """A Modal Volume stand-in: a dict of path -> bytes."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def listdir(self, path: str):
        prefix = path.strip("/") + "/" if path.strip("/") else ""
        names: dict[str, tuple[bool, int]] = {}
        for p, b in self.files.items():
            if p.startswith(prefix):
                head, _, rest = p[len(prefix):].partition("/")
                names[head] = (bool(rest), len(b))
        if prefix and not names:
            raise FileNotFoundError(path)
        return [SimpleNamespace(path=prefix + n, type=SimpleNamespace(name="DIRECTORY" if d else "FILE"), size=0 if d else s)
                for n, (d, s) in names.items()]

    def read_file(self, path: str):
        yield self.files[path.strip("/")]


def test_volume_files_find_runs_and_do_not_fetch_a_huge_log(monkeypatch):
    vol = data.VolumeFiles(_FakeVolume({
        "run-a/config.json": b"{}", "run-a/t__rep0/agent_logs/agent/agent_output.log": b"first line\nsecond line\n",
        "grp/run-b/results.jsonl": b"", "grp/notes/readme.txt": b"x", "loose.txt": b"x"}))
    assert sorted(vol.runs()) == ["grp/run-b", "run-a"]
    assert vol.read("run-a/config.json") == "{}" and vol.read("run-a/missing") is None
    assert vol.dirs("run-a") == ["t__rep0"] and vol.dirs("nowhere") == []
    log = "run-a/t__rep0/agent_logs/agent/agent_output.log"
    assert vol.tail(log, 1000) == "first line\nsecond line\n" and vol.tail(log, 8) == "second line\n"[-8:].split("\n", 1)[-1]
    monkeypatch.setattr(data, "MAX_VOLUME_LOG", 5)
    assert vol.tail(log, 1000) is None and vol.tail("run-a/none.log", 10) is None


def test_volume_listing_does_not_list_a_known_run_again():
    fake = _FakeVolume({"run-a/config.json": b"{}", "grp/run-b/results.jsonl": b"", "grp/soon/notes.txt": b"x"})
    asked = []
    real = fake.listdir
    fake.listdir = lambda path: (asked.append(path.strip("/")), real(path))[1]
    vol = data.VolumeFiles(fake)
    assert sorted(vol.runs()) == ["grp/run-b", "run-a"] and sorted(asked) == ["", "grp", "grp/run-b", "grp/soon", "run-a"]
    asked.clear()
    fake.files["grp/run-c/config.json"] = b"{}"                      # a new run in the group
    fake.files["grp/soon/config.json"] = b"{}"                       # a directory that became a run: seen after RECHECK_S
    assert sorted(vol.runs()) == ["grp/run-b", "grp/run-c", "run-a"] and sorted(asked) == ["", "grp", "grp/run-c"]
    vol._not_runs.clear()
    assert "grp/soon" in vol.runs()


def test_group_filter(tmp_path):
    sample_runs(tmp_path)
    only = data.Library([data.LocalFiles(tmp_path)], now=NOW.timestamp, group="sweep")
    assert [c["id"] for c in only.runs()] == [SOLO_RUN] and only.run(TEAM_RUN) is None


def test_a_source_that_cannot_be_listed_does_not_hide_the_other(tmp_path):
    sample_runs(tmp_path)

    class Broken:
        name = "modal"

        def where(self):
            return "Modal Volume x"

        def runs(self):
            raise RuntimeError("not logged in")
    lib = data.Library([data.LocalFiles(tmp_path), Broken()], now=NOW.timestamp)
    assert len(lib.runs()) == 2 and lib.problems == {"modal": "RuntimeError: not logged in"}


# ---------------------------------------------------------------------------- the local server
@pytest.fixture
def base(lib):
    srv = server.make_server(lib)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url: str, host: str | None = None):
    req = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.headers.get("Content-Type"), r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read().decode("utf-8")


def test_server_serves_the_page_its_files_and_the_api(base):
    status, ctype, page = _get(base + "/")
    assert status == 200 and ctype.startswith("text/html") and "/static/app.js?v=" in page and "{{v}}" not in page
    for name, kind in (("app.js", "text/javascript"), ("style.css", "text/css"), ("system.css", "text/css")):
        status, ctype, body = _get(f"{base}/static/{name}")
        assert status == 200 and ctype.startswith(kind) and body
    runs = json.loads(_get(base + "/api/runs")[2])
    assert [r["id"] for r in runs["runs"]] == [SOLO_RUN, TEAM_RUN] and runs["sources"][0]["name"] == "local"
    run = json.loads(_get(f"{base}/api/run?id={TEAM_RUN}")[2])
    assert run["units"][0]["id"] == TEAM
    assert len(json.loads(_get(f"{base}/api/forum?id={TEAM_RUN}&team={TEAM}")[2])["posts"]) == 6
    assert json.loads(_get(f"{base}/api/post?id={TEAM_RUN}&team={TEAM}&pid=p00001")[2])["author"] == "agent_0"
    assert json.loads(_get(f"{base}/api/agent?id={TEAM_RUN}&trial={TEAM}__agent_0")[2])["name"] == "agent_0"


def test_server_says_not_found_and_answers_only_as_this_machine(base):
    for path in ("/api/run?id=local:nope", "/api/run", "/api/forum?id=x&team=y", "/api/nothing", "/static/../data.py",
                 "/static/index.html", "/data.py"):
        assert _get(base + path)[0] == 404, path
    assert _get(base + "/api/runs", host="evil.example:80")[0] == 403    # a DNS name pointed at 127.0.0.1
    assert _get(base + "/api/runs", host="localhost:1234")[0] == 200


def test_every_route_is_a_read(base):
    req = urllib.request.Request(base + "/api/runs", data=b"{}", method="POST")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 501                                          # http.server: no handler for POST


def test_sources_for_reads_the_local_results_directory(tmp_path, monkeypatch):
    (only,) = server.sources_for("local", str(tmp_path))
    assert only.name == "local" and only.where() == str(tmp_path)
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "elsewhere"))
    assert server.sources_for("local", None)[0].where() == str(tmp_path / "elsewhere")


def test_the_command_is_wired():
    from agentteams import cli

    with pytest.raises(SystemExit) as stop:
        cli.main(["console", "--help"])
    assert stop.value.code == 0
