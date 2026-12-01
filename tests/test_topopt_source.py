"""topopt source + the multiscale-cantilever task — harness wiring and grader invariants.

CPU-only and fast (each FEM solve is ~1 s at 320x160). Guards what would silently break grading on
Modal: the shared-shim verifier (ARTIFACT_PATH = the promoted best design), the judge and the agent
running byte-identical evaluator copies, the as-built rules that make the score un-gameable
(checkerboards die, corner pins get filled, floating material is void), the constraint gates, and
the reference lattice scoring exactly 1.0.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

try:   # the grader's own dependencies; the harness-wiring tests below need neither
    import numpy as np
    import scipy  # noqa: F401
except ImportError:
    np = None

from agentteams.experiment import load_experiment  # noqa: E402
from agentteams.sources import SOURCES, shared_judge  # noqa: E402
from agentteams.task import load_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "tasks" / "topopt" / "multiscale-cantilever"
ENV = TASK_DIR / "environment"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture(scope="module")
def te():
    if np is None:
        pytest.skip("the topopt grader needs numpy and scipy")
    return _module("topopt_eval_under_test", ENV / "topopt_eval.py")


@pytest.fixture(scope="module")
def problem(te):
    return te.load_problem(ENV / "problem.json")


@pytest.fixture(scope="module")
def analyzer(te, problem):
    return te.Analyzer(problem)


@pytest.fixture(scope="module")
def lattice(te, problem):
    sys.path.insert(0, str(ENV))
    try:
        starter = _module("topopt_starter_under_test", ENV / "starter.py")
    finally:
        sys.path.remove(str(ENV))
    return starter.lattice(problem)


# ------------------------------------------------------------------------------------ harness wiring
def test_task_loads_on_the_shared_shim_with_the_promoted_artifact():
    task = load_task(TASK_DIR)
    assert task.source == "topopt" and task.id == "topopt/multiscale-cantilever"
    assert task.artifact == "/app/best/design.txt"
    assert task.agent_timeout_s == 43200 and task.verifier_timeout_s == 900
    v = task.verifier
    assert v is not None and v.mode == "shared" and v.image_context is None
    assert v.serve_cmd == ["python3", "/judge_shim.py"]
    assert v.serve_env["ARTIFACT_PATH"] == task.artifact, "the shim must write submissions where the grader reads"
    assert v.ready_url == "http://127.0.0.1:8082/health"
    assert task.agent_env["JUDGE_URL"] == "http://judge:8082"
    assert task.resources["gpus"] == 0 and task.verifier_resources == {"cpus": 4, "memory_mb": 8192}
    assert task.internet is False


def test_source_registered_with_the_shared_judge():
    assert "topopt" in SOURCES and SOURCES["topopt"].make_verifier is shared_judge
    assert SOURCES["topopt"].artifact == "/app/best/design.txt"


def test_judge_and_agent_run_byte_identical_evaluators():
    for name in ("topopt_eval.py", "problem.json"):
        assert (TASK_DIR / "tests" / name).read_bytes() == (ENV / name).read_bytes(), name
    # the Dockerfile ships every agent-side tool and pre-seeds the reference design
    dockerfile = (ENV / "Dockerfile").read_text()
    for name in ("problem.json", "topopt_eval.py", "evaluate.py", "starter.py", "submit.py", "submit.sh"):
        assert name in dockerfile
    assert "starter.py /app/design.txt" in dockerfile


def test_submit_script_carries_the_harness_seams():
    src = (ENV / "submit.py").read_text()
    for seam in ('"submissions.jsonl"', 'runs / f"{uid}.txt"', "valid=valid", 'BEST_DIR = Path("/app/best")'):
        assert seam in src, seam
    submit = _module("topopt_submit_under_test", ENV / "submit.py")
    assert submit.promote.__doc__ and submit.DEFAULT_DESIGN == "/app/design.txt"


def test_promote_keeps_the_best_valid_design(tmp_path, monkeypatch):
    submit = _module("topopt_submit_under_test2", ENV / "submit.py")
    monkeypatch.setattr(submit, "BEST_DIR", tmp_path)
    assert submit.promote("good", 1.5, "a")
    for score in (0.0, -1.0, float("nan"), float("inf"), 1.2, 1.5):
        assert not submit.promote("bad", score, "b")
        assert (tmp_path / "design.txt").read_text() == "good"
    assert submit.promote("better", 2.0, "c")
    assert json.loads((tmp_path / "result.json").read_text())["score"] == 2.0


def test_smoke_specs_point_at_the_task(monkeypatch):
    monkeypatch.delenv("AGENTTEAMS_BASE_URL", raising=False)
    for name in ("smoke.yaml", "smoke_team.yaml"):
        d = yaml.safe_load((ROOT / "experiments" / name).read_text())
        assert d["tasks"] == ["topopt/multiscale-cantilever"] and d["agent"]["websearch"] is False
        assert "base_url" not in d["agent"], "the smoke tests run with an API key alone, no model server"
        exp = load_experiment(ROOT / "experiments" / name, tasks_dir=ROOT / "tasks")
        assert len(exp.specs) == 1 and exp.specs[0].task_dir.resolve() == TASK_DIR
        assert all(spec.agent.uses_judge for spec in exp.specs)
    team = load_experiment(ROOT / "experiments" / "smoke_team.yaml", tasks_dir=ROOT / "tasks").team
    assert team is not None and team.size == 2 and team.channel == "forum"


# --------------------------------------------------------------------------------------- the grader
def test_element_stiffness_matches_the_88_line_closed_form(te):
    nu = 0.3
    A11 = np.array([[12, 3, -6, -3], [3, 12, 3, 0], [-6, 3, 12, -3], [-3, 0, -3, 12]])
    A12 = np.array([[-6, -3, 0, 3], [-3, -6, -3, -6], [0, -3, -6, 3], [3, -6, 3, -6]])
    B11 = np.array([[-4, 3, -2, 9], [3, -4, -9, 4], [-2, -9, -4, -3], [9, 4, -3, -4]])
    B12 = np.array([[2, -3, 4, -9], [-3, 2, 9, -2], [4, 9, 2, 3], [-9, -2, 3, 2]])
    KE88 = 1 / (1 - nu ** 2) / 24 * (np.block([[A11, A12], [A12.T, A11]]) + nu * np.block([[B11, B12], [B12.T, B11]]))
    assert np.abs(te.element_stiffness(1.0, nu) - KE88).max() < 1e-12


def test_reference_lattice_scores_exactly_one(te, problem, analyzer, lattice):
    r = te.evaluate(lattice, problem, analyzer)
    assert r["valid"] and r["opened_removed_px"] == 0 and r["repaired_px"] == 0
    assert r["n_components"] == r["n_anchored_components"] == 1
    assert r["volume_fraction"] <= problem["volfrac_max"]
    assert r["max_local_volume_fraction"] <= problem["local_volfrac_max"]
    assert r["score"] == pytest.approx(1.0, rel=1e-6)
    assert r["reward"] == pytest.approx(0.5, rel=1e-6)
    assert r["score_name"] == "stiffness_ratio" and r["score_direction"] == "max"


def test_design_text_round_trips_both_formats(te, problem, lattice):
    nelx, nely = problem["nelx"], problem["nely"]
    txt = te.format_design(lattice)
    assert txt.count("\n") == nely and set(txt) <= {"0", "1", "\n"}
    assert np.array_equal(te.parse_design_text(txt, nelx, nely), lattice)
    gray = np.clip(lattice * 0.7 + 0.2, 0, 1)
    assert np.abs(te.parse_design_text(te.format_design(gray), nelx, nely) - gray).max() < 1e-12
    # the file's first row is the TOP of the domain
    top = np.zeros((nely, nelx)); top[-1, :] = 1.0
    assert te.format_design(top).splitlines()[0] == "1" * nelx
    for bad, msg in (("0" * nelx + "\n", "rows"), (("0" * nelx + "\n") * (nely - 1) + "0" * (nelx - 1) + "\n", "values per row"),
                     (("0.5," * (nelx - 1) + "1.5\n") + ("0" * nelx + "\n") * (nely - 1), "[0, 1]")):
        with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
            te.parse_design_text(bad, nelx, nely)


def test_checkerboards_die_and_corner_pins_get_filled(te):
    cb = (np.indices((40, 60)).sum(0) % 2 == 0)
    assert not te.open_2x2(cb).any()
    hair = np.zeros((10, 10), bool); hair[5, :] = True            # 1-px line
    assert not te.open_2x2(hair).any()
    bar = np.zeros((10, 10), bool); bar[4:6, :] = True            # 2-px bar survives intact
    assert np.array_equal(te.open_2x2(bar), bar)
    d = np.zeros((6, 6), bool); d[0:2, 0:2] = True; d[2:4, 2:4] = True
    rep, added = te.repair_diagonal_contacts(d)
    assert added == 2 and rep[1, 2] and rep[2, 1]
    assert te.repair_diagonal_contacts(rep)[1] == 0                  # fixed point
    ok = np.zeros((6, 6), bool); ok[0:2, 0:2] = True; ok[1:3, 2:4] = True   # edge-sharing blocks: untouched
    assert te.repair_diagonal_contacts(ok)[1] == 0


def test_floating_material_is_void_but_counts_toward_volume(te, problem, analyzer, lattice):
    base = te.evaluate(lattice, problem, analyzer)
    island = lattice.copy(); island[8:12, 8:12] = 1.0             # inside a cell, touching no bar
    r = te.evaluate(island, problem, analyzer)
    assert r["valid"] and r["n_components"] == 2 and r["n_anchored_components"] == 1
    assert r["compliance"] == pytest.approx(base["compliance"])   # island adds no stiffness
    assert r["volume_fraction"] > base["volume_fraction"]          # ...but it is paid for


def test_constraint_gates_invalidate_with_reasons(te, problem, analyzer, lattice):
    solid = np.ones((problem["nely"], problem["nelx"]))
    r = te.evaluate(solid, problem, analyzer)
    assert not r["valid"] and r["score"] == 0.0 and "volume fraction" in r["detail"]
    hot = lattice.copy(); hot[20:40, 20:40] = 1.0                 # one solid cell
    r = te.evaluate(hot, problem, analyzer)
    assert not r["valid"] and "local volume cap" in r["detail"] and r["local_violations"] == 1
    cut = lattice.copy(); cut[:, 300:] = 0.0                       # load hangs in the void
    r = te.evaluate(cut, problem, analyzer)
    assert not r["valid"] and "load node" in r["detail"]
    r = te.evaluate(np.zeros_like(lattice), problem, analyzer)
    assert not r["valid"] and "no material" in r["detail"]


def test_more_material_where_it_matters_scores_higher(te, problem, analyzer, lattice):
    # thicken the top and bottom flanges from 2 px to 3 px (volume 0.296, still under every cap):
    # a stiffer, still-legal design must score above the lattice
    better = lattice.copy(); better[2, :] = 1.0; better[-3, :] = 1.0
    r = te.evaluate(better, problem, analyzer)
    assert r["valid"] and r["volume_fraction"] <= problem["volfrac_max"] and r["score"] > 1.0


def test_judge_script_writes_the_reward_contract(tmp_path, lattice, te):
    logs = tmp_path / "logs"; design = tmp_path / "design.txt"
    te.save_design(lattice, design)
    env = {**os.environ, "TOPOPT_ARTIFACT": str(design), "TOPOPT_LOG_DIR": str(logs)}
    run = subprocess.run([sys.executable, str(TASK_DIR / "tests" / "evaluate.py")], env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    reward = json.loads((logs / "reward.json").read_text())
    assert reward["valid"] and reward["score"] == pytest.approx(1.0, rel=1e-6)
    assert float((logs / "reward.txt").read_text()) == pytest.approx(0.5, rel=1e-6)
    assert json.loads((logs / "evaluation_result.json").read_text())["detail"].startswith("VALID")
    # a missing artifact grades 0 and exits non-zero, never crashes
    env["TOPOPT_ARTIFACT"] = str(tmp_path / "missing.txt")
    run = subprocess.run([sys.executable, str(TASK_DIR / "tests" / "evaluate.py")], env=env,
                         capture_output=True, text=True)
    assert run.returncode == 1
    assert json.loads((logs / "reward.json").read_text())["score"] == 0.0
    assert (logs / "reward.txt").read_text().strip() == "0.0"
