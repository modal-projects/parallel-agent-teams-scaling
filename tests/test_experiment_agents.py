from pathlib import Path

from agentteams.experiment import load_experiment


def _load_oracle(tmp_path: Path, agent: str):
    spec = tmp_path / "oracle.yaml"
    spec.write_text(
        "name: oracle_test\n"
        "tasks: [topopt/multiscale-cantilever]\n"
        f"agent: {{{agent}}}\n",
        encoding="utf-8",
    )
    return load_experiment(spec).specs[0].agent


def test_oracle_keeps_legacy_no_judge_default(tmp_path: Path):
    assert _load_oracle(tmp_path, "cli: oracle").uses_judge is False


def test_oracle_honors_explicit_live_judge(tmp_path: Path):
    assert _load_oracle(
        tmp_path, "cli: oracle, judge_during_trial: true"
    ).uses_judge is True


def _load_claude(tmp_path: Path):
    spec = tmp_path / "claude.yaml"
    spec.write_text(
        "name: claude_test\n"
        "tasks: [topopt/multiscale-cantilever]\n"
        "agent:\n"
        "  cli: claude\n"
        "  model: Qwen/Qwen3.8-27B\n"
        "  base_url: ${QWEN_BASE_URL}\n",
        encoding="utf-8",
    )
    return load_experiment(spec).specs[0].agent


def test_launch_overrides_outrank_the_spec(tmp_path: Path, monkeypatch):
    # QWEN_BASE_URL unset: the override means the spec's ${QWEN_BASE_URL} is never expanded.
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    monkeypatch.setenv("AGENTTEAMS_BASE_URL", "https://other-server")
    monkeypatch.setenv("AGENTTEAMS_MODEL", "other/model")
    agent = _load_claude(tmp_path)
    assert (agent.base_url, agent.model) == ("https://other-server", "other/model")


def test_spec_model_without_overrides(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AGENTTEAMS_BASE_URL", raising=False)
    monkeypatch.delenv("AGENTTEAMS_MODEL", raising=False)
    monkeypatch.setenv("QWEN_BASE_URL", "https://qwen-server")
    agent = _load_claude(tmp_path)
    assert (agent.base_url, agent.model) == ("https://qwen-server", "Qwen/Qwen3.8-27B")


def test_detach_forwards_spec_variables():
    from agentteams.launch import launch_env

    spec = "agent: {base_url: ${QWEN_BASE_URL}}\n"
    environ = {"QWEN_BASE_URL": "https://q", "DEEPSEEK_BASE_URL": "https://d", "OPENAI_API_KEY": "k",
               "AGENTTEAMS_MAX_TURNS": "5", "AGENTTEAMS_RUNNER_SECRETS": "s"}
    assert launch_env(spec, environ) == {"QWEN_BASE_URL": "https://q", "AGENTTEAMS_MAX_TURNS": "5"}
