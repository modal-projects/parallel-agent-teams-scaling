"""`agentteams init`: one-time setup on Modal.

1. Checks that Modal is logged in (`modal setup`) and picks the environment (MODAL_ENVIRONMENT or --env).
2. Stores the agent keys found in .env or the shell in the Modal Secret `agentteams-keys`. The values
   go to Modal only; they are never printed or written to disk.
3. Deploys the channel service (team forums and orchestrators) and the runner (the function that
   drives detached runs). Both cost nothing while idle. If the environment blocks public URLs, the channel
   service is deployed behind Modal proxy auth: the agents then need a proxy token, from .env
   (MODAL_PROXY_TOKEN_ID / MODAL_PROXY_TOKEN_SECRET) or from an existing Modal Secret (`--secret NAME`).

Run it again after you change a key or update agentteams.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
from pathlib import Path

SECRET_NAME = "agentteams-keys"
# What agents can need. Proxy-token values let sandboxes reach a model server or channel service that
# is deployed with Modal proxy auth.
KEYS = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "CODEX_AUTH_JSON",
        "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET")
BLOCKED = "Unauthenticated URLs are blocked"


def _say(msg: str) -> None:
    print(msg, flush=True)


def _check_modal(env: str | None) -> None:
    try:
        import modal
    except ImportError:
        raise SystemExit('Modal is not installed: pip install "agentteams[modal]"') from None
    try:
        modal.Secret.objects.list(environment_name=env, max_objects=1)
    except Exception as exc:  # noqa: BLE001 — AuthError, NotFoundError (environment), network
        raise SystemExit(f"cannot reach Modal ({type(exc).__name__}: {exc}).\n"
                         "  Log in with `modal setup`, and check that the environment exists "
                         "(`modal environment list`).") from None


def _collect_keys(interactive: bool) -> dict[str, str]:
    found = {k: os.environ[k].strip() for k in KEYS if (os.environ.get(k) or "").strip()}
    codex_auth = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "auth.json"
    if "CODEX_AUTH_JSON" not in found and "OPENAI_API_KEY" not in found and codex_auth.is_file():
        found["CODEX_AUTH_JSON"] = codex_auth.read_text(encoding="utf-8")   # a `codex login` (ChatGPT plan)
    if interactive and not ({"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"} & set(found)):
        key = getpass.getpass("Anthropic API key for opus/sonnet agents (Enter to skip): ").strip()
        if key:
            found["ANTHROPIC_API_KEY"] = key
    return found


def _store_keys(keys: dict[str, str], env: str | None, yes: bool) -> None:
    import modal

    exists = any(s.name == SECRET_NAME for s in modal.Secret.objects.list(environment_name=env))
    if not keys:
        if exists:
            _say(f"  keys: none found here; keeping the existing Secret {SECRET_NAME}")
            return
        _say("  keys: none found. Agents on an open-weight server need none; for opus/sonnet set "
             "ANTHROPIC_API_KEY, for codex OPENAI_API_KEY (or `codex login`), then run init again.")
        keys = {"AGENTTEAMS_KEYS": "none"}       # the runner needs the Secret to exist
    if exists and not yes:
        if not sys.stdin.isatty():
            raise SystemExit(f"Secret {SECRET_NAME} exists; pass --yes to replace it")
        if input(f"  Replace the Modal Secret {SECRET_NAME} with the keys found here? [y/N] ").strip().lower() \
                not in ("y", "yes"):
            _say("  keys: kept the existing Secret")
            return
    if exists:
        modal.Secret.objects.delete(SECRET_NAME, environment_name=env)
    modal.Secret.objects.create(SECRET_NAME, keys, environment_name=env)
    names = ", ".join(k for k in keys if k != "AGENTTEAMS_KEYS") or "none"
    _say(f"  keys: stored in the Modal Secret {SECRET_NAME}: {names}")


def _deploy(module: str, env: str | None, extra_env: dict[str, str]) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "modal", "deploy", "-m", module]
    full_env = {**os.environ, **extra_env}
    if env:
        full_env["MODAL_ENVIRONMENT"] = env
    proc = subprocess.run(cmd, env=full_env, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")


def _deploy_channels(env: str | None, extra_secrets: list[str]) -> None:
    ok, out = _deploy("agentteams.backends.modal_services", env, {"AGENTTEAMS_CHANNEL_AUTH": "0"})
    if not ok and BLOCKED in out:
        if not (os.environ.get("MODAL_PROXY_TOKEN_ID") and os.environ.get("MODAL_PROXY_TOKEN_SECRET")) \
                and not extra_secrets:
            raise SystemExit(
                "  channel service: this Modal environment blocks public URLs, so the service needs proxy auth.\n"
                "  Create a proxy auth token in the Modal dashboard (workspace settings, Proxy Auth Tokens) and\n"
                "  put MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET in .env, or name a Modal Secret that\n"
                "  already holds them with --secret NAME. Then run `agentteams init` again.")
        ok, out = _deploy("agentteams.backends.modal_services", env, {"AGENTTEAMS_CHANNEL_AUTH": "1"})
        if ok:
            _say("  channel service: deployed behind Modal proxy auth")
            return
    if not ok:
        raise SystemExit(f"  channel service: deploy failed:\n{out[-2000:]}")
    _say("  channel service: deployed")


def init(args) -> int:
    env = args.env or (os.environ.get("MODAL_ENVIRONMENT") or "").strip() or None
    if env:
        os.environ["MODAL_ENVIRONMENT"] = env
    _say(f"Modal environment: {env or '(your profile default)'}")
    _check_modal(env)
    _say("  login: ok")

    keys = _collect_keys(interactive=sys.stdin.isatty() and not args.yes)
    _store_keys(keys, env, args.yes)
    _deploy_channels(env, args.secret)
    runner_secrets = ",".join([SECRET_NAME, *args.secret])
    ok, out = _deploy("agentteams.backends.modal_runner", env, {"AGENTTEAMS_RUNNER_SECRETS": runner_secrets})
    if not ok:
        raise SystemExit(f"  runner: deploy failed:\n{out[-2000:]}")
    _say(f"  runner: deployed (Secrets: {runner_secrets})")

    if args.env:
        _say(f"\nAdd MODAL_ENVIRONMENT={env} to .env, so every command uses this environment.")
    _say("\nReady. Next:\n"
         "  agentteams task new my-task                 # or use a task under tasks/\n"
         "  agentteams task check my-task               # grade its reference solution\n"
         "  agentteams launch my-task --agent opus --agents 4 --team forum --hours 1")
    return 0
