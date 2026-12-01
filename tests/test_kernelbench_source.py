"""CPU contract tests; numerical correctness/latency still need the H100 smoke."""
import ast
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from agentteams.experiment import load_experiment
from agentteams.task import load_task

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tasks/kernelbench"


def module(name):
    spec = importlib.util.spec_from_file_location(name, BASE / "_shared" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["mega-kimi-linear-decode", "kda-chunk-forward"])
def test_gpu_is_on_judge_and_generated_bundles_match(name):
    task = load_task(BASE / name)
    assert task.resources["gpus"] == 0
    assert task.verifier_resources["gpus"] == 1
    # Exact-pin: a plain "H100" may be served as an H200, which the worker's hardware() gate
    # rejects, voiding every evaluation for the whole trial.
    assert task.verifier_resources["gpu_type"] == "H100!"
    assert task.artifact == "/app/best/solution.py"
    assert task.verifier.serve_env["ARTIFACT_PATH"] == task.artifact
    for file in ("evaluate.py", "worker.py", "protocol.py", "cancel.py"):
        assert (task.tests_dir / file).read_bytes() == (BASE / "_shared" / file).read_bytes()
    for file in ("Dockerfile", "submit.py"):
        assert (task.environment / file).read_bytes() == (BASE / "_shared" / file).read_bytes()


def test_score_keeps_headroom_and_rejects_invalid_timing():
    p = module("protocol")
    score, latency = p.score_latencies([100., 400.])
    assert latency == pytest.approx(200.)
    assert score == pytest.approx(5.)
    assert p.score_latencies([10., 40.])[0] == pytest.approx(score * 10)
    for bad in ([], [0], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            p.score_latencies(bad)


def test_profiler_fails_closed_and_excludes_memory_copies():
    p = module("protocol")
    with pytest.raises(ValueError, match="No CUDA kernel trace"):
        p.kernel_names({"traceEvents": [{"cat": "gpu_memcpy", "ph": "X"}]})
    assert p.kernel_names({"traceEvents": [
        {"cat": "kernel", "ph": "X", "name": "fused"},
        {"cat": "gpu_memcpy", "ph": "X", "name": "copy"},
        {"cat": "cpu_op", "ph": "X", "name": "aten::empty"}]}) == ["fused"]


def test_import_rule_checks_ast_and_mega_techniques():
    p = module("protocol")
    p.check_imports("# import reference\nimport torch\n", mega=True)
    for code in ("from reference import Model", "import fla.ops.kda"):
        with pytest.raises(ValueError):
            p.check_imports(code, mega=False)
    with pytest.raises(ValueError):
        p.check_imports("torch.cuda.CUDAGraph()", mega=True)


def test_best_artifact_survives_invalid_and_regressed_candidates(tmp_path, monkeypatch):
    submit = module("submit")
    monkeypatch.setattr(submit, "BEST_DIR", tmp_path)
    assert submit.promote("good", 3., "a")
    for score in (0, -1, float("nan"), float("inf"), 2., 3.):
        assert not submit.promote("bad", score, "b")
        assert (tmp_path / "solution.py").read_text() == "good"
    assert submit.promote("better", 4., "c")
    assert (tmp_path / "solution.py").read_text() == "better"
    assert json.loads((tmp_path / "result.json").read_text())["submission_uuid"] == "c"


def test_failure_overwrites_stale_valid_score(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "reward.json").write_text('{"score": 99, "valid": true}')
    import os
    run = subprocess.run([sys.executable, str(BASE / "kda-chunk-forward/tests/evaluate.py")],
                         env={**os.environ, "KERNELBENCH_ARTIFACT": str(tmp_path / "missing.py"),
                              "KERNELBENCH_LOG_DIR": str(logs)}, capture_output=True, text=True)
    assert run.returncode == 1
    result = json.loads((logs / "reward.json").read_text())
    assert result["score"] == 0 and not result["valid"]
    assert "FileNotFoundError" in result["detail"]


def test_stage_timeout_terminates_the_process_group(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BASE / "_shared"))
    evaluate = module("evaluate")
    monkeypatch.setattr(evaluate, "PID_FILE", tmp_path / "pids.json")
    import os
    with pytest.raises(RuntimeError, match="timed out"):
        evaluate.run_stage([sys.executable, "-c", "import time; time.sleep(30)"],
                           tmp_path, .1, tmp_path / "stage.log", os.environ.copy())


PAPER_SPECS = sorted((ROOT / "experiments/paper").glob("**/*.yaml"))


@pytest.mark.parametrize("path", PAPER_SPECS, ids=lambda p: str(p.relative_to(ROOT / "experiments/paper")))
def test_paper_specs_give_kernel_tasks_a_judge_and_twelve_hours(path, monkeypatch):
    """The kernel tasks of the paper's specs: the in-trial judge is on (it is the only way an agent can
    time a kernel), every agent gets 12 h, and the judge keeps the task's pinned H100."""
    for var in ("QWEN_BASE_URL", "DEEPSEEK_BASE_URL"):
        monkeypatch.setenv(var, "https://model.example")
    monkeypatch.delenv("AGENTTEAMS_BASE_URL", raising=False)
    experiment = load_experiment(path, tasks_dir=ROOT / "tasks")
    kernel = [s for s in experiment.specs if s.task_dir.parent.name == "kernelbench"]
    for spec in kernel:
        assert spec.agent_timeout_s == 43200
        assert spec.agent.uses_judge
        resources = {**(load_task(spec.task_dir).verifier_resources or {}), **(spec.verifier_resources or {})}
        assert resources["gpus"] == 1 and resources["gpu_type"] == "H100!", resources


@pytest.mark.parametrize("override,expected_cpu", [(None, 8), ({"cpus": 12}, 12)])
def test_cli_preserves_gpu_when_overriding_only_cpu(monkeypatch, override, expected_cpu):
    from agentteams import runner
    from agentteams.agents.cli_agent import OracleAgent
    from agentteams.experiment import TrialSpec
    captured = {}

    def capture(task, *args, **kwargs):
        captured.update(task.verifier_resources)
        return "captured"

    monkeypatch.setattr(runner, "run_trial", capture)
    spec = TrialSpec(task_dir=BASE / "kda-chunk-forward", agent=OracleAgent(),
                     verifier_resources=override)
    assert runner._run_one(spec, None, None, lambda *args: None) == "captured"
    assert captured == {"cpus": expected_cpu, "memory_mb": 65536, "gpus": 1, "gpu_type": "H100!"}


def test_final_grade_cancels_gpu_work_before_copying_artifact(tmp_path):
    from agentteams.backends.base import RunResult
    from agentteams.trial import final_grade
    task = load_task(BASE / "kda-chunk-forward")
    actions = []

    class Verifier:
        def exec(self, cmd, **kwargs):
            actions.append(("exec", cmd))
            return RunResult(0, "", "")

        def cp_in(self, source, destination):
            actions.append(("copy", destination))
            return True

        def logs(self):
            return ""

        def export(self, paths, dest):
            Path(dest).mkdir(parents=True, exist_ok=True)
            (Path(dest) / "reward.txt").write_text("0")
            (Path(dest) / "reward.json").write_text('{"score":0}')

    final_grade(Verifier(), task, crossed={task.artifact: "candidate.py"},
                verifier_logs=tmp_path / "logs", tdir=tmp_path)
    cancellation = actions.index(("exec", ["python3", "/tests/cancel.py"]))
    copy = actions.index(("copy", task.artifact))
    grade = actions.index(("exec", ["bash", "/tests/test.sh"]))
    assert cancellation < copy < grade


def _swinmlp_module(name):
    spec = importlib.util.spec_from_file_location(name, BASE / "_swinmlp" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_protocol_v2_strings_agree_everywhere():
    """The protocol string lives in protocol.py; the generated task.toml/instruction must carry the same one."""
    kb = module("protocol").PROTOCOL
    assert kb == "forum-kernelbench-v2.1"
    for name in ("kda-chunk-forward", "mega-kimi-linear-decode"):
        assert tomllib.loads((BASE / name / "task.toml").read_text())["metadata"]["protocol"] == kb
        assert kb in (BASE / name / "instruction.md").read_text()
    sw = _swinmlp_module("protocol").PROTOCOL
    assert sw == "forum-swinmlp-bf16-v2"
    assert tomllib.loads((BASE / "swinmlp-bf16/task.toml").read_text())["metadata"]["protocol"] == sw
    assert sw in (BASE / "swinmlp-bf16/instruction.md").read_text()
    for file in ("evaluate.py", "worker.py", "protocol.py"):
        assert (BASE / "swinmlp-bf16/tests" / file).read_bytes() == (BASE / "_swinmlp" / file).read_bytes()


def _timed_loop_calls(source, func_name, iter_marker):
    """Called names, in source order, inside the `for` loop of `func_name` whose iterable contains `iter_marker`."""
    tree = ast.parse(source)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func_name)
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For) and iter_marker in ast.unparse(n.iter))
    calls = [n for n in ast.walk(loop) if isinstance(n, ast.Call)]
    return [ast.unparse(c.func) for c in sorted(calls, key=lambda c: (c.lineno, c.col_offset))]


def test_kda_timed_loop_refills_inputs_and_checks_every_sample():
    """v2: a remembered output can never be correct inside the timed loop (see README, protocol v2)."""
    src = (BASE / "_shared/worker.py").read_text()
    timed = _timed_loop_calls(src, "kda", "range(20)")
    assert timed.index("refill_") < timed.index("torch.cuda.synchronize") < timed.index("begin.record")
    assert timed.index("end.record") < timed.index("actual.clone")   # keep each sample's output
    assert "oracle" not in timed and "compare" not in timed           # nothing heavy between samples
    checks = _timed_loop_calls(src, "kda", "enumerate(outputs)")
    assert checks.count("compare") == 1 and checks.count("oracle") == 1
    assert "kda_inputs" not in timed          # content is drawn before the sweep, not between samples


def test_swinmlp_timed_loop_refills_inputs_and_checks_every_trial():
    src = (BASE / "_swinmlp/worker.py").read_text()
    prep = _timed_loop_calls(src, "evaluate", "timing_trials")       # one fresh input + reference per trial
    assert "make_input" in prep and "oracle" in prep and "timed_call" not in prep
    timed = _timed_loop_calls(src, "evaluate", "enumerate(trials)")   # v1's loop: pairs, checks, nothing else
    assert "timed_call" in timed and "compare" in timed
    # the oracle appears once, as the timed BASELINE call; no untimed reference, input draw or copy in the loop
    assert timed.count("oracle") == 1 and "oracle(x).clone" not in timed
    assert "make_input" not in timed and "copy_" not in " ".join(timed)


def test_trace_marker_is_not_a_submission_kernel():
    """v2.1: trace_call launches a marker kernel first; kernel_names drops it, and a trace that holds
    only the marker still voids the submission."""
    protocol = module("protocol")
    def kernel(name, ts):
        return {"cat": "kernel", "ph": "X", "name": name, "ts": ts}
    marker = kernel(protocol.TRACE_MARKER, 1)
    assert protocol.TRACE_MARKER == "at::cuda::(anonymous namespace)::spin_kernel(long)"
    assert protocol.kernel_names({"traceEvents": [marker, kernel("_kda_fused", 5)]}) == ["_kda_fused"]
    # trace order is kept; the marker is found by its timestamp
    assert protocol.kernel_names({"traceEvents": [kernel("b", 9), marker, kernel("a", 5)]}) == ["b", "a"]
    with pytest.raises(ValueError, match="No CUDA kernel trace"):
        protocol.kernel_names({"traceEvents": [marker]})
    # a submission kernel named like the marker still counts: a mega step cannot hide a second kernel
    assert protocol.kernel_names({"traceEvents": [marker, kernel("spin_kernel_step", 5), kernel("x", 6)]}) == [
        "spin_kernel_step", "x"]
    assert protocol.kernel_names({"traceEvents": [marker, kernel("x", 5), kernel(protocol.TRACE_MARKER, 6)]}) == [
        "x", protocol.TRACE_MARKER]
    # the profiler lost the marker: nothing is dropped
    assert protocol.kernel_names({"traceEvents": [kernel("x", 5)]}) == ["x"]
    assert protocol.marker_index([kernel("x", 5)]) is None and protocol.marker_index([]) is None
    worker = (BASE / "_shared/worker.py").read_text()
    body = worker[worker.index("def trace_call"):worker.index("def kda_inputs")]
    # the marker runs inside the profiled session, before the call; an empty trace is retried once
    assert body.index("torch.profiler.profile(") < body.index("torch.cuda._sleep(") < body.index("call()")
    assert "for attempt in (1, 2):" in body and "if events:" in body



def stub_torch(monkeypatch):
    """Just enough of torch for worker.py to import without a GPU."""
    import types
    class Profile:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def start(self): pass
        def stop(self): pass
        def export_chrome_trace(self, path): pass
    class Event:
        def record(self): pass
        def elapsed_time(self, other): return 0.0
    torch = types.ModuleType("torch")
    torch.profiler = types.SimpleNamespace(profile=Profile, ProfilerActivity=None)
    torch.cuda = types.SimpleNamespace(synchronize=lambda: None, Event=Event, _sleep=lambda cycles: None)
    autograd_profiler = types.ModuleType("torch.autograd.profiler")
    autograd_profiler.profile = type("AutogradProfile", (Profile,), {})
    torch.autograd = types.ModuleType("torch.autograd")
    torch.autograd.profiler = autograd_profiler
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.ModuleType("torch.nn.functional")
    for name, mod in [("torch", torch), ("torch.autograd", torch.autograd), ("torch.autograd.profiler", autograd_profiler),
                      ("torch.nn", torch.nn), ("torch.nn.functional", torch.nn.functional)]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.syspath_prepend(str(BASE / "_shared"))
    spec = importlib.util.spec_from_file_location("kernelbench_worker", BASE / "_shared" / "worker.py")
    worker = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "kernelbench_worker", worker)
    spec.loader.exec_module(worker)
    return torch, worker


def test_tamper_check_voids_a_submission_that_replaces_judge_functions(monkeypatch):
    """solution.py runs in the judge process. Kimi-Linear finals replaced the profiler, its trace export
    and the file read to add kernel records to empty traces (2026-10-24); a replaced judge function,
    even a pass-through wrapper, now voids the submission."""
    import builtins
    torch, worker = stub_torch(monkeypatch)
    check = worker.tamper_check()
    check("import")
    original = torch.profiler.profile.export_chrome_trace
    replacements = [
        (torch.profiler.profile, "export_chrome_trace", lambda self, path: original(self, path),
         "torch.profiler.profile.export_chrome_trace"),
        (torch.profiler, "profile", type("Spy", (torch.profiler.profile,), {}), "torch.profiler.profile"),
        (torch.profiler, "profile", lambda *args, **kwargs: None, "torch.profiler.profile"),
        (torch.cuda, "synchronize", lambda: None, "torch.cuda.synchronize"),
        (builtins, "open", lambda *args, **kwargs: None, "builtins.open"),
        (Path, "read_text", lambda self, *args, **kwargs: "", "pathlib.Path.read_text"),
        (json, "loads", lambda text: {}, "json.loads"),
        (worker, "kernel_names", lambda trace: ["mega"], "worker.kernel_names"),
    ]
    for owner, name, value, reported in replacements:
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            with pytest.raises(ValueError, match=reported.replace(".", r"\.")):
                check("shape 1 trace 0")
        check("restored")
    # the check keeps its own reference to the snapshot code
    with monkeypatch.context() as patch:
        patch.setattr(worker, "judge_functions", lambda: [])
        patch.setattr(worker, "trace_call", lambda *args: None)
        with pytest.raises(ValueError, match=r"worker\.trace_call"):
            check("end")
    # the snapshot is taken before solution.py is imported and checked after every traced call
    src = (BASE / "_shared/worker.py").read_text()
    main = src[src.index("def main"):]
    assert main.index("check = tamper_check()") < main.index("import solution") < main.index('check("import")')
    for body in (src[src.index("def kda("):src.index("def check_state")], src[src.index("def mega("):src.index("def main")]):
        assert body.count("trace_call(") == body.count('check(f"shape {i} trace') == 1
        assert 'check(f"shape {i} timing")' in body
