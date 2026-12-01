# Adding a backend

A backend is where containers run. The harness ships two: `docker` (local, one-turn agents, no teams) and
`modal` (everything). To run on another platform (Kubernetes, SkyPilot, a Slurm cluster with a container
runtime, ...), implement the protocol in
[`src/agentteams/backends/base.py`](../src/agentteams/backends/base.py) and register it in
`runner.make_backend`. Nothing else in the harness knows which backend it is talking to.

## What to implement

**`Backend`**

| Method | Contract |
| --- | --- |
| `network()` | A context manager (`Net`) for one trial's private network, so the agent reaches its verifier by alias (`judge`). Return a no-op if your platform addresses containers by URL instead |
| `build(tag, context, dockerfile=)` | Build a Docker build context into an image. Idempotent: skip if `tag` exists |
| `run(tag, cmd, ...)` | A one-shot container: run `cmd`, return exit code, stdout, stderr |
| `start(tag, cmd, ...) -> Handle` | A long-lived container (agent or verifier) with mounts, env, secrets, ports, resources (`cpus`, `memory_mb`, `gpus`, `gpu_type`), and `egress` (None = open internet; a list = only those hosts) |

**`Handle`** (a running container): `wait(timeout_s)`, `exec(cmd, env=, timeout_s=)`, `cp_in(host, container)`,
`export(paths, dest)` (the only way files leave the agent sandbox), `url(port)` (how another container reaches
this one), `logs()`, `stop()`.

**`Mount`** sources: `LocalMount` (a host path) and `ModalVolumeMount` (a named Modal Volume). Agent logs and
submissions are mounted, not copied, so they survive a lost sandbox. A new platform needs an equivalent
durable volume and a `RunStore` that reads it (see `stores/`).

## Optional capabilities

Teams and long runs depend on three more things. A backend that lacks them still runs parallel agents, one
CLI turn each.

| Capability | Needed for | Methods |
| --- | --- | --- |
| Keep the sandbox alive between CLI turns | Auto-resume (agents that use the whole budget) | `supports_resume = True`; `Handle.resume(cmd)`, `Handle.exit_detail()`, `Handle.oom_killed()` |
| Filesystem snapshots | Restarting a preempted agent with its session intact | `Handle.snapshot_filesystem()`, `Backend.start_from_snapshot(...)` |
| A deployed channel service | Teams | `Backend.service_url(app, name) -> str`: the base URL of the channel service |

`ModalBackend` in [`modal.py`](../src/agentteams/backends/modal.py) is the reference implementation of all of
these.

## The channel service elsewhere

The service is a plain FastAPI app with no Modal dependency:

```bash
pip install -e ".[channels]"
AGENTTEAMS_CHANNEL_DATA=/var/lib/agentteams uvicorn agentteams.services.channel_server:app --workers 1
```

Run exactly one worker process: routes assign post ids without locks and rely on one event loop. Every
sandbox must reach the service's URL, and the URL must not be guessable from run names (the harness
appends a random namespace per team). For durable state, pass `build_app(commit=...)` a coroutine that
persists the data directory; it runs at most once per second after writes.

## Checking a new backend

1. `agentteams task check tasks/topopt/multiscale-cantilever --backend <yours>`: the reference solution through
   the full two-container contract, no model. Expect score 1.0.
2. `agentteams run experiments/smoke.yaml --backend <yours>`: one agent for 20 minutes.
3. With resume and `service_url`: `agentteams run experiments/smoke_team.yaml --backend <yours>`.

To accept a new name on the command line, add it to the `--backend` choices in `cli.py`, and pick its results
store in `runner.make_run_store`.
