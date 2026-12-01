"""Run an experiment detached, entirely on Modal.

With `--backend modal` the sandboxes, verifiers and results already live on Modal. The only thing left
on your machine is the runner: the loop that polls each sandbox, resumes agents, grades and appends
results. A run can last 24 h. This module moves the runner into one small CPU-only Modal function, so you can
launch and disconnect:

    agentteams init                                      # deploys this runner (once per code change)
    agentteams launch <task> --agent opus --agents 4     # or: agentteams run <spec.yaml> --detach
    agentteams status                                    # follow it from anywhere

Each run carries its own spec and task directories (bundle.py), so a new spec or task needs no
redeploy. The image holds only the harness package: redeploy after changing the harness itself.

Credentials come from named Modal Secrets (AGENTTEAMS_RUNNER_SECRETS, comma-separated, default
"agentteams-keys", which `agentteams init` writes). Put in them what your agents need, e.g.
ANTHROPIC_API_KEY for claude on Anthropic's API, OPENAI_API_KEY or CODEX_AUTH_JSON for codex,
MODAL_PROXY_TOKEN_ID/SECRET for a model server or channel service deployed with proxy auth.
Set AGENTTEAMS_RUNNER_SECRETS="" to attach none.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import modal

APP_NAME = os.environ.get("AGENTTEAMS_RUNNER_APP") or "agentteams-runner"
PACKAGE_DIR = Path(__file__).resolve().parents[1]      # .../agentteams, in a clone or a pip install
# Modal's function-timeout maximum. The loop must outlive the longest run plus its grading.
TIMEOUT_S = int(os.environ.get("AGENTTEAMS_RUNNER_TIMEOUT_S") or 24 * 3600)
# Baked into the image env: Modal re-imports this module in the container, where the deploy shell's
# variable is unset, and the container must attach the same number of secrets the deploy did.
SECRETS = os.environ.get("AGENTTEAMS_RUNNER_SECRETS", "agentteams-keys")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("modal>=1.4.3", "pyyaml>=6", "python-dotenv>=1")
    # The whole package, prompts/*.md and sandbox_tools/ included.
    .add_local_dir(str(PACKAGE_DIR), remote_path="/app/agentteams", copy=True, ignore=["**/__pycache__"])
    .env({"PYTHONPATH": "/app", "AGENTTEAMS_RUNNER_SECRETS": SECRETS})
)

# include_source=False: the package is already in the image at /app (with its non-Python files);
# Modal's automatic copy would hold only the .py files and could shadow it.
app = modal.App(APP_NAME, image=image, include_source=False)
secrets = [modal.Secret.from_name(n.strip()) for n in SECRETS.split(",") if n.strip()]


# nonpreemptible: on a worker preemption Modal restarts a function on the same input. The runner can
# resume a run dir created by the same call id, but not restarting at all is cheaper than any recovery.
# 4 CPU / 16 GB: a team runs one host thread per member (log streaming, mirrors, grading), and a
# 100-member team puts all of them in this one process.
@app.function(timeout=TIMEOUT_S, secrets=secrets, cpu=4.0, memory=16384, retries=0, nonpreemptible=True)
def run_experiment(bundle_bytes: bytes, workers: int | None = None, group: str | None = None,
                   env: dict | None = None, run_name: str | None = None) -> int:
    """`agentteams run <spec> --backend modal`, in-process (so the agents' secrets() read this
    function's environment, where the Modal Secrets are injected), on the spec and tasks in
    `bundle_bytes` (bundle.make)."""
    # Run-specific knobs from the launching shell. Set before importing the CLI: trial.py reads
    # AGENTTEAMS_* into module constants at import time.
    for k, v in (env or {}).items():
        os.environ[str(k)] = str(v)
        print(f"[runner] env {k}={v}", flush=True)

    # codex can authenticate with a ChatGPT-subscription auth.json instead of an API key. The runner has
    # no home directory to read it from, so the secret may carry its content as CODEX_AUTH_JSON.
    auth = os.environ.get("CODEX_AUTH_JSON")
    if auth:
        home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
        home.mkdir(parents=True, exist_ok=True)
        (home / "auth.json").write_text(auth, encoding="utf-8")
        print("[runner] wrote codex auth.json from CODEX_AUTH_JSON", flush=True)

    from agentteams import bundle, cli

    work = Path(tempfile.mkdtemp(prefix="run-", dir="/tmp"))
    spec = bundle.extract(bundle_bytes, work)
    os.chdir(work)        # the spec's tasks are ids under ./tasks
    argv = ["run", str(spec), "--backend", "modal"]
    if workers is not None:
        argv += ["--workers", str(workers)]
    if group:
        argv += ["--group", group]
    if run_name:
        argv += ["--run-name", run_name]
    print(f"[runner] agentteams {' '.join(argv)}", flush=True)
    rc = cli.main(argv)
    print(f"[runner] returned {rc}", flush=True)
    return rc


def spawn(bundle_bytes: bytes, *, workers: int | None = None, group: str | None = None,
          env: dict[str, str] | None = None, run_name: str | None = None) -> str:
    """Start the DEPLOYED runner on a bundle (bundle.make) and return its call id at once. The run keeps
    going after this process exits. `env` is set in the runner before the spec loads (launch.launch_env
    picks it)."""
    env_name = (os.environ.get("MODAL_ENVIRONMENT") or "").strip() or None
    fn = modal.Function.from_name(APP_NAME, "run_experiment", environment_name=env_name)
    call = fn.spawn(bundle_bytes, workers, group, env or {}, run_name)
    return call.object_id
