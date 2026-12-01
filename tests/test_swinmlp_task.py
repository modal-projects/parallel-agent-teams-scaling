"""Task wiring and fail-closed scoring; actual BF16/CUDA checks run on the H100 judge."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentteams.experiment import load_experiment
from agentteams.task import load_task

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/kernelbench/swinmlp-bf16"
TEMPLATES = TASK.parent / "_swinmlp"


def protocol():
    spec = importlib.util.spec_from_file_location("swinmlp_protocol", TEMPLATES / "protocol.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_task_loads_with_existing_judge_and_pinned_reference():
    task = load_task(TASK)
    assert task.id == "kernelbench/swinmlp-bf16"
    assert task.artifact == "/app/best/solution.py"
    assert task.resources["gpus"] == 0
    # "H100!" is the exact pin; unpinned, Modal may serve an H200 and the judge voids the trial.
    assert task.verifier_resources == {"cpus": 8, "memory_mb": 65536, "gpus": 1, "gpu_type": "H100!"}
    assert task.verifier.serve_env["ARTIFACT_PATH"] == task.artifact
    provenance = json.loads((TASK / "UPSTREAM.json").read_text())
    assert provenance["repository"] == "https://github.com/facebookresearch/kernel_bench_verified"
    for upstream, local in [("KernelBench/level3/29_SwinMLP.py", "reference.py"),
                            ("hidden_tests/level3/29_hidden.py", "29_hidden.py"), ("LICENSE", "LICENSE")]:
        assert hashlib.sha256((TASK / "tests/upstream" / local).read_bytes()).hexdigest() == provenance["files_sha256"][upstream]
    assert not (TASK / "environment/problem/29_hidden.py").exists()
    source = (TASK / "environment/solution.py").read_text()
    assert source.replace("class ModelNew(nn.Module):", "class Model(nn.Module):") == (TASK / "tests/upstream/reference.py").read_text()
    protocol().check_submission(source)


def test_paper_parallel_and_team_specs_use_same_task_model_and_budget(monkeypatch):
    monkeypatch.setenv("QWEN_BASE_URL", "https://model.example")
    monkeypatch.delenv("AGENTTEAMS_BASE_URL", raising=False)

    def swinmlp(name):
        exp = load_experiment(ROOT / f"experiments/paper/qwen38/{name}.yaml", tasks_dir=ROOT / "tasks")
        return exp, [s for s in exp.specs if s.task_dir.resolve() == TASK]

    solo, solo_specs = swinmlp("parallel")
    forum, forum_specs = swinmlp("forum10")
    assert solo_specs and forum_specs
    assert {s.agent.model for s in solo_specs + forum_specs} == {"Qwen/Qwen3.8-27B"}
    assert {s.agent_timeout_s for s in solo_specs + forum_specs} == {43200}
    assert all(s.agent.uses_judge for s in solo_specs + forum_specs)
    assert solo.team is None and forum.team.channel == "forum" and forum.team.size == 10


def test_speedup_is_uncapped_and_requires_correctness_and_gpu_evidence():
    p = protocol()
    metrics = {"protocol": p.PROTOCOL, "correctness": {"passed": True},
               "baseline_median_us": 4000., "candidate_median_us": 1000., "candidate_kernel_count": 2}
    assert p.score_metrics(metrics) == 4.
    assert p.score_metrics({**metrics, "candidate_median_us": 10.}) == 400.
    for patch in [{"candidate_median_us": v} for v in (0, -1, float("nan"), float("inf"))] + [
        {"baseline_median_us": 0}, {"baseline_median_us": float("nan")},
        {"correctness": {"passed": False}}, {"protocol": "different"}, {"candidate_kernel_count": 0}]:
        with pytest.raises(ValueError):
            p.score_metrics({**metrics, **patch})


@pytest.mark.parametrize("source", ["from reference import Model", "from problem.reference import Model",
    "import timm", "from .helper import kernel", "model = torch.compile(model)",
    "g = torch.cuda.CUDAGraph()", "with torch.cuda.graph(g): pass"])
def test_reference_dispatch_and_compiler_shortcuts_rejected(source):
    with pytest.raises(ValueError):
        protocol().check_submission(source)


def test_partial_replacement_and_inline_kernels_allowed():
    protocol().check_submission("import torch\nfrom torch.utils.cpp_extension import load_inline\n"
                                "import triton\nimport triton.language as tl\n")


def test_missing_candidate_clears_previous_score_and_evidence(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "reward.json").write_text('{"score": 20, "valid": true}')
    (logs / "trace-candidate.json").write_text("stale trace")
    proc = subprocess.run([sys.executable, str(TASK / "tests/evaluate.py")], capture_output=True, text=True,
        env={**os.environ, "KERNELBENCH_ARTIFACT": str(tmp_path / "missing.py"), "KERNELBENCH_LOG_DIR": str(logs)})
    assert proc.returncode == 1
    result = json.loads((logs / "reward.json").read_text())
    assert result["score"] == result["reward"] == 0 and result["valid"] is False
    assert "FileNotFoundError" in result["detail"]
    assert not (logs / "trace-candidate.json").exists()


def test_generated_worker_and_check_bundle_are_current():
    for file in ("evaluate.py", "worker.py", "protocol.py"):
        assert (TASK / "tests" / file).read_bytes() == (TEMPLATES / file).read_bytes()
    config = json.loads((TASK / "tests/config.json").read_text())
    assert config["input_shape"] == [10, 3, 224, 224]
    assert config["timing_trials"] >= 20 and len(set(config["weight_seeds"])) >= 2
    assert {"standard", "large", "small", "negated", "normal", "zero"} <= set(config["correctness_variants"])
