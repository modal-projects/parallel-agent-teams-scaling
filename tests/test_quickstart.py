"""The quick-start path: task new -> a task that loads and grades, the built-in submit tool, run bundles,
and the specs `launch` writes. All offline."""
import argparse
import io
import json
import runpy
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from agentteams import bundle, launch, monitor
from agentteams.experiment import load_experiment, resolve_tasks
from agentteams.scaffold import new_task
from agentteams.task import CUSTOM, SUBMIT_TOOL, load_task

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- task new / load_task

def test_new_task_loads_as_a_custom_shared_judge_task(tmp_path):
    root = new_task(tmp_path / "my-task")
    t = load_task(root)
    assert t.source == CUSTOM and t.id == f"{tmp_path.name}/my-task"
    assert t.artifact == "/app/best/points.txt"
    assert t.verifier.mode == "shared" and t.verifier.serve_env["ARTIFACT_PATH"] == t.artifact
    assert (str(SUBMIT_TOOL), "/app/submit.py", True) in t.workspace
    assert t.agent_env["ARTIFACT_PATH"] == t.artifact and t.agent_env["SCORE_DIRECTION"] == "max"
    assert (t.agent_timeout_s, t.verifier_timeout_s) == (3600, 300)
    assert t.verifier_resources == {"cpus": 1, "memory_mb": 2048}


def test_new_task_refuses_a_non_empty_dir(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f").write_text("")
    with pytest.raises(SystemExit):
        new_task(tmp_path / "x")


def test_example_grader_scores_the_reference_grid(tmp_path):
    root = new_task(tmp_path / "t")
    g = runpy.run_path(str(root / "tests" / "grade.py"), run_name="not_main")
    g["main"].__globals__["OUT"] = tmp_path
    pts = tmp_path / "points.txt"
    pts.write_text("\n".join(f"{i / 3} {j / 2}" for i in range(4) for j in range(3)))
    g["main"](str(pts))
    rj = json.loads((tmp_path / "reward.json").read_text())
    assert rj["valid"] and abs(rj["score"] - 1 / 3) < 1e-9
    assert 0 < float((tmp_path / "reward.txt").read_text()) <= 1
    pts.write_text("0 0\n2 2\n")
    g["main"](str(pts))
    assert json.loads((tmp_path / "reward.json").read_text())["valid"] is False
    assert float((tmp_path / "reward.txt").read_text()) == 0.0


def test_custom_task_needs_an_artifact_and_a_known_verifier(tmp_path):
    root = new_task(tmp_path / "t")
    toml = (root / "task.toml").read_text()
    (root / "task.toml").write_text(toml.replace('verifier = "shared_judge"', 'verifier = "nope"'))
    with pytest.raises(ValueError, match="verifier"):
        load_task(root)
    (root / "task.toml").write_text(toml.replace('artifact = "/app/best/points.txt"\n', ""))
    with pytest.raises(ValueError, match="artifact"):
        load_task(root)


def test_final_only_task_gets_no_submit_tool(tmp_path):
    root = new_task(tmp_path / "t")
    toml = (root / "task.toml").read_text()
    (root / "task.toml").write_text(toml.replace('verifier = "shared_judge"', 'verifier = "final_only"'))
    t = load_task(root)
    assert t.verifier.aliases == [] and not any(m[1] == "/app/submit.py" for m in t.workspace)


def test_paper_tasks_still_use_their_benchmark(tmp_path):
    t = load_task(ROOT / "tasks" / "topopt" / "multiscale-cantilever")
    assert t.source == "topopt" and t.id == "topopt/multiscale-cantilever"
    assert not any(m[1] == "/app/submit.py" for m in t.workspace)


# --------------------------------------------------------------------------- the built-in submit tool

class _Judge(BaseHTTPRequestHandler):
    scores: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["code"]
        score = self.scores.pop(0)
        out = {"status": "done", "score": score, "valid": score is not None, "message": f"got {score}"}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("direction,scores,best", [("max", [1.0, 3.0, 2.0], 3.0), ("min", [5.0, 2.0, 4.0], 2.0)])
def test_submit_keeps_the_best_file(tmp_path, monkeypatch, direction, scores, best):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Judge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Judge.scores = list(scores) + [None]
    tool = runpy.run_path(str(SUBMIT_TOOL), run_name="not_main")
    g = tool["main"].__globals__
    g["SUBMISSIONS"], g["RUNS_DIR"] = tmp_path / "submissions.jsonl", tmp_path / "runs"
    artifact = tmp_path / "best" / "out.txt"
    monkeypatch.setenv("JUDGE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ARTIFACT_PATH", str(artifact))
    monkeypatch.setenv("SCORE_DIRECTION", direction)
    for i, s in enumerate(scores):
        f = tmp_path / f"try{i}.txt"
        f.write_text(f"attempt {s}")
        assert tool["main"]([str(f)]) == 0
    bad = tmp_path / "bad.txt"
    bad.write_text("invalid")
    assert tool["main"]([str(bad)]) == 1                       # judge says not valid
    server.shutdown()
    rows = [json.loads(x) for x in (tmp_path / "submissions.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and [r["valid"] for r in rows] == [True, True, True, False]
    assert all(r["score_direction"] == direction for r in rows)
    assert artifact.read_text() == f"attempt {best}"
    assert len(list((tmp_path / "runs").iterdir())) == 4


def test_submit_without_a_judge_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_URL", raising=False)
    tool = runpy.run_path(str(SUBMIT_TOOL), run_name="not_main")
    f = tmp_path / "x.txt"
    f.write_text("x")
    with pytest.raises(SystemExit, match="no judge"):
        tool["main"]([str(f)])


# --------------------------------------------------------------------------- specs and bundles

def test_specs_name_tasks_by_id_or_path(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    mine = new_task(tmp_path / "mine")
    got = dict(resolve_tasks(["topopt/multiscale-cantilever", str(mine)], Path("tasks")))
    assert got["topopt/multiscale-cantilever"] == Path("tasks/topopt/multiscale-cantilever")
    assert got[str(mine)] == mine


def test_bundle_carries_the_spec_and_its_tasks(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    mine = new_task(tmp_path / "work" / "mine")
    (mine / "__pycache__").mkdir()
    (mine / "__pycache__" / "x.pyc").write_bytes(b"0")
    (mine / ".env").write_text("ANTHROPIC_API_KEY=placeholder\n")            # keys never leave the laptop
    (mine / "environment" / ".env.local").write_text("OPENAI_API_KEY=placeholder\n")
    (mine / ".env.example").write_text("ANTHROPIC_API_KEY=\n")              # the empty template may ship
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({
        "name": "b", "backend": "modal", "tasks": ["topopt/multiscale-cantilever", str(mine)],
        "agent": {"cli": "oracle"}, "task_overrides": {str(mine): {"agent_timeout_s": 60}}}))
    data = bundle.make(spec)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = tar.getnames()
    assert "tasks/work/mine/task.toml" in names and "tasks/topopt/multiscale-cantilever/task.toml" in names
    assert not any("__pycache__" in n for n in names)
    assert not any(n.endswith((".env", ".env.local")) for n in names), names
    assert "tasks/work/mine/.env.example" in names

    out = bundle.extract(data, tmp_path / "unpacked")
    doc = yaml.safe_load(out.read_text())
    assert doc["tasks"] == ["topopt/multiscale-cantilever", "work/mine"]
    assert doc["task_overrides"] == {"work/mine": {"agent_timeout_s": 60}}
    monkeypatch.chdir(out.parent)
    exp = load_experiment(out)
    assert [s.task_dir for s in exp.specs] == [Path("tasks/topopt/multiscale-cantilever"), Path("tasks/work/mine")]
    assert exp.specs[1].agent_timeout_s == 60


def test_bundle_rejects_a_missing_task(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"name": "b", "tasks": ["nowhere/at-all"], "agent": {"cli": "oracle"}}))
    with pytest.raises(FileNotFoundError):
        bundle.make(spec)


# --------------------------------------------------------------------------- launch

@pytest.mark.parametrize("task", ["mlsbench/not-downloaded", "tasks/mlsbench/not-downloaded"])
def test_launch_names_the_download_script_for_a_task_that_is_not_downloaded(task, monkeypatch):
    """`launch` takes a task id or a path. Both forms must say to run tasks/mlsbench/fetch.py."""
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit, match=r"not downloaded yet: run `python .*fetch\.py` first"):
        launch.launch(argparse.Namespace(task=task))
    with pytest.raises(SystemExit, match="no task at"):
        launch.launch(argparse.Namespace(task="tasks/topopt/not-a-task"))


def test_presets_and_custom_agents():
    assert launch.agent_block("opus", None, None) == {"cli": "claude", "model": "claude-opus-5-5", "websearch": False}
    assert launch.agent_block("qwen", None, None)["base_url"] == "${QWEN_BASE_URL}"
    assert launch.agent_block("claude", "m", "https://s")["base_url"] == "https://s"
    with pytest.raises(SystemExit):
        launch.agent_block("claude", None, None)          # a bare CLI needs --model
    with pytest.raises(SystemExit):
        launch.agent_block("codex", "m", "https://s")     # --base-url is claude-only
    with pytest.raises(SystemExit):
        launch.agent_block("gpt", None, None)


def test_claude_build_depends_on_the_model_server():
    from agentteams.agents.cli_agent import CLAUDE_API_VERSION, CLAUDE_SERVER_VERSION, CliAgent
    assert CliAgent(cli="claude", model="claude-opus-5-5").install_version == CLAUDE_API_VERSION
    assert CliAgent(cli="claude", model="m", base_url="https://s").install_version == CLAUDE_SERVER_VERSION
    assert CliAgent(cli="claude", model="m", version="2.1.300").install_version == "2.1.300"
    assert CliAgent(cli="codex", model="m").install_version is None


def test_build_spec_shapes():
    a = {"cli": "claude", "model": "m"}
    solo = launch.build_spec("t", agent=a, agents=5, team="none", teams=2, hours=0.5, name="n")
    assert (solo["repeat"], solo["workers"], solo["agent_timeout_s"]) == (10, 10, 1800) and "team" not in solo
    forum = launch.build_spec("t", agent=a, agents=4, team="forum", teams=3, hours=1, name="n")
    assert forum["team"] == {"size": 4, "channel": "forum"} and forum["repeat"] == 3
    big = launch.build_spec("t", agent=a, agents=50, team="forum", teams=1, hours=1, name="n")
    assert big["team"]["spawn_stagger_s"] == 3
    with pytest.raises(SystemExit):
        launch.build_spec("t", agent=a, agents=1, team="forum", teams=1, hours=1, name="n")
    with pytest.raises(SystemExit):
        launch.build_spec("t", agent=a, agents=2, team="orchestrator", teams=1, hours=1, name="n")


def test_launched_spec_loads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    new_task(tmp_path / "t")
    spec = launch.build_spec("t", agent=launch.agent_block("opus", None, None), agents=3, team="orchestrator",
                             teams=1, hours=1, name="n")
    p = tmp_path / "runs" / "n.yaml"
    p.parent.mkdir()
    p.write_text(yaml.safe_dump(spec))
    exp = load_experiment(p)
    assert exp.team.size == 3 and exp.team.channel == "orchestrator" and exp.backend == "modal"
    assert exp.specs[0].agent.model == "claude-opus-5-5" and exp.specs[0].task_dir.resolve() == (tmp_path / "t")
    assert "3 agent-hours" in launch.describe(spec, tmp_path / "t")


# --------------------------------------------------------------------------- monitor

def test_log_lines_read_like_a_transcript():
    text = {"type": "assistant", "message": {"content": [
        {"type": "text", "text": "Trying a hexagonal layout."},
        {"type": "tool_use", "name": "Bash", "input": {"command": "python3 /app/submit.py pts.txt\nsecond line"}}]}}
    out = monitor._pretty(json.dumps(text))
    assert "hexagonal" in out and "[Bash] python3 /app/submit.py pts.txt" in out and "second line" not in out
    assert monitor._pretty(json.dumps({"type": "system", "subtype": "init"})) is None
    assert monitor._pretty("plain text") == "plain text"
    assert monitor._pretty('[claude-code:unrecognized_model] {"model":"m"}') is None
    assert monitor._short("topopt__x__claude-m__agent_3") == "agent_3"
    assert monitor._best([{"score": 2, "valid": True}, {"score": 5, "valid": False}, {"score": 3}]) == 3


def test_final_score_is_the_reward_when_a_task_reports_no_score():
    """The MLS-Bench verifier writes a reward only. `status`, `results` and the console show it as the score."""
    from agentteams.stores import layout
    assert layout.final_score({"score": None, "reward": 0.674}) == 0.674
    assert layout.final_score({"score": 9.558, "reward": 0.905}) == 9.558
    assert layout.final_score({"score": 0.0, "reward": 0.5}) == 0.0
    assert layout.final_score(None) is None
    assert monitor._best([{"score": layout.final_score(r), "valid": True}
                          for r in ({"score": None, "reward": 0.378}, {"score": None, "reward": 0.674})]) == 0.674


def test_status_lists_local_runs_with_their_runner(tmp_path, monkeypatch, capsys):
    from datetime import datetime, timezone

    run = tmp_path / "g" / "r1"
    run.mkdir(parents=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (run / "config.json").write_text(json.dumps({"runner": {"modal_call_id": "fc-abc"}}))
    (run / "heartbeat.json").write_text(json.dumps({"ts": now, "status": "running", "trials_done": 1,
                                                    "trials_total": 4, "runner": {"modal_call_id": "fc-abc"}}))
    (run / "results.jsonl").write_text(json.dumps({"id": "t1", "status": "success"}) + "\n")
    old = tmp_path / "r0"            # a finished run whose files predate the `runner` key
    old.mkdir()
    (old / "config.json").write_text(json.dumps({"orchestrator": {"host": "laptop", "pid": 7}}))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))

    assert monitor.list_runs("local") == 0
    out = capsys.readouterr().out
    assert "RUNNER" in out and "ORCHESTRATOR" not in out
    live = next(line for line in out.splitlines() if line.endswith("local:g/r1"))
    assert live.split()[0] == "live" and "1/4" in live and "fc-abc" in live
    assert "laptop:7" in next(line for line in out.splitlines() if line.endswith("local:r0"))
    assert monitor.list_runs("local", group="g") == 0
    assert "local:r0" not in capsys.readouterr().out


# --------------------------------------------------------------------------- one command per job

@pytest.mark.parametrize("argv", [["oracle", "tasks/topopt/multiscale-cantilever"], ["runs"],
                                  ["run", "spec.yaml", "--cli", "claude"]])
def test_removed_command_forms_are_rejected(argv, capsys):
    from agentteams import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    capsys.readouterr()


def test_run_takes_a_spec_and_points_to_launch_for_a_task_dir():
    from agentteams import cli

    with pytest.raises(SystemExit, match="agentteams launch"):
        cli.main(["run", "tasks/topopt/multiscale-cantilever"])


def test_task_check_runs_the_reference_solution_of_each_task(monkeypatch):
    from agentteams import cli, runner
    from agentteams.agents import OracleAgent

    seen = {}

    def fake_execute(specs, run_name, **kw):
        seen.update(specs=specs, run_name=run_name, **kw)
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(runner, "execute", fake_execute)
    assert cli.main(["task", "check", "topopt/multiscale-cantilever", "--backend", "docker"]) == 0
    (spec,) = seen["specs"]
    assert isinstance(spec.agent, OracleAgent) and spec.task_dir.resolve() == ROOT / "tasks/topopt/multiscale-cantilever"
    assert seen["run_name"] == "task-check" and seen["backend_name"] == "docker"
    assert seen["config"]["backend"] == "docker" and "runner" in seen["config"] and "orchestrator" not in seen["config"]


def test_run_hands_the_spec_and_its_overrides_to_the_runner(tmp_path, monkeypatch):
    from agentteams import cli, runner

    seen = []

    def fake_execute(specs, run_name, **kw):
        seen.append({"specs": specs, "run_name": run_name, **kw})
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(runner, "execute", fake_execute)
    spec = tmp_path / "mine.yaml"
    spec.write_text(yaml.safe_dump({"name": "mine", "backend": "modal", "group": "from-spec", "workers": 3, "repeat": 2,
                                    "tasks": ["topopt/multiscale-cantilever"], "agent": {"cli": "oracle"}}))

    assert cli.main(["run", str(spec)]) == 0                       # the spec's own settings
    a = seen[-1]
    assert a["run_name"] == "mine__oracle" and a["group"] == "from-spec" and a["workers"] == 3
    assert a["backend_name"] == "modal" and a["if_exists"] == "suffix" and len(a["specs"]) == 2
    assert a["config"]["spec_path"] == str(spec) and a["config"]["mode"] == "mine" and a["config"]["backend"] == "modal"

    assert cli.main(["run", str(spec), "--backend", "docker", "--workers", "1", "--group", "g", "--run-name", "r",
                     "--if-exists", "replace"]) == 0              # the command line overrides them
    b = seen[-1]
    assert (b["run_name"], b["group"], b["workers"], b["backend_name"], b["if_exists"]) == ("r", "g", 1, "docker", "replace")
