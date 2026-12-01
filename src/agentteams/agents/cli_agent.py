"""Agents: what runs inside the agent sandbox.

An agent supplies the sandbox command, the secret env it needs (model API keys), and
extra mounts. Two kinds:

  CliAgent     a coding-agent CLI (Claude Code or Codex) running headless in the sandbox.
               It reads /app/instruction.md, works in /app, and scores itself through the
               task's submit tool. Open-weight models run through Claude Code pointed at an
               model server with an Anthropic Messages API (e.g. SGLang) via a small local proxy (sandbox_tools/anthropic_shim.py).
  OracleAgent  runs the task's reference solution instead of a model: an end-to-end check
               of a task, a backend and a verifier, with no API keys.
"""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..backends.base import Mount
from ..task import Task

INSTRUCTION_PATH = "/app/instruction.md"
# A short "keep going" prompt mounted for resume turns (see trial.py). The
# dot-prefix keeps it out of the agent's way; only /app/solution.py is ever graded.
RESUME_PROMPT_PATH = "/app/.resume_prompt.md"

# A ChatGPT-subscription `codex login` writes OAuth tokens here (CODEX_HOME, default ~/.codex).
# Shipping this file into the agent container lets `codex exec` auth via the subscription
# instead of an OPENAI_API_KEY. Container HOME is /root (the image runs as root).
_CODEX_HOME = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
_CODEX_AUTH = _CODEX_HOME / "auth.json"
_CONTAINER_CODEX_AUTH = "/root/.codex/auth.json"

# claude + base_url: localhost proxy between Claude Code and a third-party Anthropic Messages server
# (see sandbox_tools/anthropic_shim.py). Lives under /root so it never appears in the
# agent's task workspace.
_ANTHROPIC_SHIM = Path(__file__).resolve().parents[1] / "sandbox_tools" / "anthropic_shim.py"
_CONTAINER_ANTHROPIC_SHIM = "/root/.anthropic_shim.py"
_SHIM_PORT = 18100

# Offline runs bake the CLI into a cached image layer (the install needs the internet; the agent
# sandbox has none). The layer leaves this marker; the runtime install guard checks it, so an image
# without the layer (local backend, `internet: true`) still installs at trial time as before.
_CLI_MARKER_DIR = "/opt/agentteams-cli"
# The CLI build installed when an experiment sets no `agent.version`. The pin applies to the install only:
# `name` keeps `version` (None), so run-dir names do not move. The build that actually ran is in each
# agent_output.log's init event.
# - Claude Code against an open-weight server (base_url): 2.1.263, the build the paper's Qwen and DeepSeek
#   runs used. Later builds add ToolSearch, whose tool_reference result breaks the Qwen chat template
#   (HTTP 500 for the rest of the session).
# - Claude Code against Anthropic's API: a recent stable build. The API refuses old builds for current
#   models (2026-11-19: claude-opus-5-5 needs 2.1.280 or newer).
CLAUDE_SERVER_VERSION = "2.1.263"
CLAUDE_API_VERSION = "2.1.311"
DEFAULT_CLI_VERSIONS: dict[str, str] = {}   # other CLIs: the installer's default unless a preset pins one

# Hosts a CLI reaches when it is NOT pointed at a base_url (offline runs allow these and nothing
# else beyond the judge/bus/model URLs found in the agent's env). codex: subscription traffic goes to
# chatgpt.com, token refresh to auth.openai.com, API-key mode to api.openai.com.
_CLI_HOSTS = {
    "claude": ("api.anthropic.com",),
    "codex": ("chatgpt.com", "auth.openai.com", "api.openai.com"),
}


def _codex_subscription_auth() -> str | None:
    """Path to a ChatGPT-subscription codex login (auth.json holding OAuth `tokens`),
    or None if absent — i.e. codex would need an OPENAI_API_KEY instead."""
    try:
        data = json.loads(_CODEX_AUTH.read_text())
    except (OSError, ValueError):
        return None
    return str(_CODEX_AUTH) if data.get("tokens") else None


class AgentError(RuntimeError):
    pass


class Agent(Protocol):
    name: str
    uses_judge: bool                  # judge_during_trial: serve the in-trial judge for dev self-scoring?

    def command(self, task: Task) -> list[str]: ...
    def secrets(self) -> dict[str, str]: ...        # injected into the agent container only
    def extra_mounts(self, task: Task) -> list[Mount]: ...
    def spec(self) -> dict: ...                      # recorded on the Trial


@dataclass
class OracleAgent:
    """Agentless smoke test: run the task's reference solution.

    Replaces phase 1's agent command with `solution/solve.sh`, mounts `solution/`,
    needs no API keys and no judge. Same phase 2. Proves the contract end-to-end.
    """

    name: str = "oracle"
    uses_judge: bool = False
    internet: bool = False            # the reference solution needs no network; offline like every agent

    def command(self, task: Task) -> list[str]:
        return ["bash", "/solution/solve.sh"]

    def secrets(self) -> dict[str, str]:
        return {}

    def extra_mounts(self, task: Task) -> list[Mount]:
        return task.solution_mounts

    def spec(self) -> dict:
        return {"cli": "oracle", "judge_during_trial": self.uses_judge}

    def image_commands(self) -> list[str]:
        return []

    def egress_hosts(self) -> list[str]:
        return []


# Auth env vars the agent container expects per CLI (keys reach the agent container ONLY). claude accepts either an API key or an OAuth token.
_CLAUDE_AUTH = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
# A Modal proxy token, passed in when the host has one: for a model server or a channel service deployed
# with Modal proxy auth. The shim, comm.py and orch.py send it (sandbox_tools/).
_PROXY_AUTH = ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET")


def _env_value(name: str) -> str:
    val = (os.environ.get(name) or "").strip()
    return "" if val.startswith("#") else val  # guard against leaked .env comment placeholders


@dataclass
class CliAgent:
    """A coding-agent CLI (claude | codex) running headless *inside* the agent container.
    It reads instruction.md and writes the task's artifact in /app, optionally self-scoring
    via /app/submit.sh against the dev judge. The artifact, not stdout, is what crosses the
    boundary to the verifier.
    """

    cli: str
    model: str | None = None
    version: str | None = None        # agent CLI build to install at trial time; None -> installer default
    uses_judge: bool = True
    websearch: bool = True            # first-party web search/fetch tools enabled?
    # codex only: model_reasoning_effort written into $CODEX_HOME/config.toml (None -> the
    # model's own default, e.g. gpt-5.6-sol defaults to xhigh). Yaml key: agent.reasoning.
    reasoning: str | None = None
    # claude only: route the CLI to a model server with an Anthropic Messages API (e.g. SGLang) through
    # the local shim instead of api.anthropic.com. When set, no host API key/OAuth token is shipped.
    base_url: str | None = None
    # Open internet for the agent sandbox? Default False: the sandbox reaches only its judge, the
    # forum service and the model endpoint. Without this, agents found and copied published
    # solutions (e.g. upstream proofs for the formalization task). Yaml key: agent.internet.
    internet: bool = False

    @property
    def name(self) -> str:
        base = f"{self.cli}-{self.model}" if self.model else self.cli
        return f"{base}@{self.version}" if self.version else base

    def _env_prefix(self) -> str:
        """Shell exports that locate/run the CLI — needed on *every* turn (resume included)."""
        prefix = 'export PATH="$HOME/.local/bin:$PATH"; '
        if self.cli == "claude":
            # claude refuses --dangerously-skip-permissions as root unless it sees a
            # sandbox marker; the agent container *is* our sandbox.
            prefix += "export IS_SANDBOX=1; "
            if self.base_url:
                # Third-party endpoint: run the request-adapting shim (idempotent — resume
                # turns reuse the live one) and route the CLI through it. The real upstream
                # arrives via ANTHROPIC_SHIM_UPSTREAM (secrets()). Liveness = a bare TCP
                # connect on the shim port — NOT `pgrep -f`, which on Linux matches this very
                # wrapper script (its cmdline contains the shim path) and so never starts it.
                prefix += (
                    "mkdir -p /logs/agent; "
                    f"(exec 3<>/dev/tcp/127.0.0.1/{_SHIM_PORT}) 2>/dev/null || "
                    f"(nohup python3 {_CONTAINER_ANTHROPIC_SHIM} >> /logs/agent/anthropic_shim.log 2>&1 & sleep 1); "
                    f"export ANTHROPIC_BASE_URL=http://127.0.0.1:{_SHIM_PORT}; "
                )
        elif self.cli == "codex":
            # codex installs via npm; node (baked in the image) is its runtime, not the CLI.
            prefix += 'export NVM_DIR="/root/.nvm"; . "$NVM_DIR/nvm.sh"; '
            # Pin CODEX_HOME so codex finds the mounted subscription auth.json regardless of
            # HOME in this exec env (extra_mounts ships ~/.codex/auth.json -> /root/.codex).
            # Its session rollouts also live here, so `resume --last` re-attaches them.
            prefix += 'export CODEX_HOME="/root/.codex"; '
        return prefix

    @property
    def install_version(self) -> str | None:
        """The CLI build to install: `version`, else the default for this CLI and model server (above),
        else the installer's default."""
        if self.version:
            return self.version
        if self.cli == "claude":
            return CLAUDE_SERVER_VERSION if self.base_url else CLAUDE_API_VERSION
        return DEFAULT_CLI_VERSIONS.get(self.cli)

    def _install_cmd(self) -> str:
        """The network-needing CLI install, pinned to `install_version` (None -> the installer's default)."""
        version = self.install_version
        if self.cli == "claude":
            ver = f" {shlex.quote(version)}" if version else ""
            return f"curl -fsSL https://claude.ai/install.sh | bash -s --{ver}"
        if self.cli == "codex":
            # codex installs via npm; node comes from the image's nvm.
            pkg = "@openai/codex@" + (version or "latest")
            return f'export NVM_DIR="/root/.nvm"; . "$NVM_DIR/nvm.sh"; npm install -g {shlex.quote(pkg)}'
        raise AgentError(f"unsupported cli: {self.cli!r}")

    def _cli_marker(self) -> str:
        return f"{_CLI_MARKER_DIR}/{self.cli}@{self.install_version or 'default'}"

    def image_commands(self) -> list[str]:
        """Bake the CLI into the image (offline runs only — see _CLI_MARKER_DIR). Modal caches the
        layer per command string; with no pin at all it would freeze whatever was latest at the first build."""
        script = f"{self._install_cmd()} && mkdir -p {_CLI_MARKER_DIR} && touch {self._cli_marker()}"
        return [f"bash -lc {shlex.quote(script)}"]

    def egress_hosts(self) -> list[str]:
        """Hosts this CLI needs beyond the URLs in its env/secrets (which trial.py adds)."""
        if self.cli == "claude" and self.base_url:
            return []    # the localhost shim forwards to ANTHROPIC_SHIM_UPSTREAM (a secret)
        return list(_CLI_HOSTS.get(self.cli, ()))

    def _install_prefix(self) -> str:
        """One-time CLI install — turn 0 only. The binary persists in the live sandbox, so
        resume turns skip this (re-installing each turn would waste minutes of the budget).
        Skipped when the image already carries this exact build (offline runs, image_commands)."""
        prefix = ""
        if self.cli == "codex":
            toml_lines = []
            if not self.websearch:
                toml_lines.append('web_search = "disabled"')
            if self.reasoning:
                toml_lines.append(f'model_reasoning_effort = "{self.reasoning}"')
            if toml_lines:
                body = "\\n".join(toml_lines) + "\\n"
                prefix += f'mkdir -p "$CODEX_HOME"; printf \'{body}\' > "$CODEX_HOME/config.toml"; '
        return prefix + f"[ -f {self._cli_marker()} ] || {{ {self._install_cmd()}; }}; "

    def _inner(self, *, resume: bool) -> str:
        """The CLI invocation. resume=False reads instruction.md (turn 0); resume=True
        re-attaches the prior session and reads the continue prompt (turn n>0)."""
        if self.cli == "claude":
            # --json: claude streams stream-json so usage.py can read token spend.
            inner = "claude -p --verbose --dangerously-skip-permissions --output-format stream-json"
            if resume:
                inner += " --continue"  # continue the most recent conversation in /app
            if self.model:
                inner += f" --model {shlex.quote(self.model)}"
            if not self.websearch:
                inner += " --disallowedTools WebSearch WebFetch"
            inner += f" < {RESUME_PROMPT_PATH if resume else INSTRUCTION_PATH}"
            return inner
        if self.cli == "codex":
            if resume:
                # `resume --last` re-attaches the most recent session recorded in this cwd
                # (/app). Pass the prompt as an explicit arg (not stdin `-`) so the optional
                # [SESSION_ID] positional can't swallow it. Use the canonical bypass flag
                # (documented on the resume subcommand) rather than the `--yolo` alias.
                inner = "codex exec resume --last --json --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check"
                if self.model:
                    inner += f" --model {shlex.quote(self.model)}"
                inner += f' "$(cat {RESUME_PROMPT_PATH})"'
                return inner
            # --json: emit JSONL events (incl. token_count) so usage.py can read token spend.
            inner = "codex exec --json --yolo --skip-git-repo-check"
            if self.model:
                inner += f" --model {shlex.quote(self.model)}"
            inner += f" - < {INSTRUCTION_PATH}"
            return inner
        raise AgentError(f"unsupported cli: {self.cli!r}")

    def command(self, task: Task) -> list[str]:
        # `tee -a` (append), not truncate: for a fresh trial the durable log starts empty so this is
        # identical, but when a FORCED epoch / preemption re-seeds a fresh session (this same command
        # on a recreated sandbox), the volume-backed /logs/agent/agent_output.log already holds prior
        # epochs — appending keeps the FULL cross-epoch codex trace instead of wiping it.
        script = (
            f"{self._env_prefix()}{self._install_prefix()}"
            "mkdir -p /logs/agent; "
            f"{self._inner(resume=False)} 2>&1 | tee -a /logs/agent/agent_output.log"
        )
        return ["bash", "-lc", script]

    def resume_command(self, task: Task) -> list[str]:
        """Re-run the already-installed CLI for another turn, continuing the prior session.
        Appends to the same agent_output.log so usage/trace accumulate across turns
        (the harness writes a sentinel line between turns — see trial.py)."""
        script = (
            f"{self._env_prefix()}"
            "mkdir -p /logs/agent; "
            f"{self._inner(resume=True)} 2>&1 | tee -a /logs/agent/agent_output.log"
        )
        return ["bash", "-lc", script]

    def secrets(self) -> dict[str, str]:
        proxy = {name: _env_value(name) for name in _PROXY_AUTH if _env_value(name)}
        return {**self._cli_secrets(), **proxy}

    def _cli_secrets(self) -> dict[str, str]:
        if self.cli == "claude":
            if self.base_url:
                # Self-served model endpoint: auth is baked in server-side, so a
                # placeholder bearer token satisfies the CLI. Deliberately NOT shipping the host
                # OAuth/API keys — they must never reach a non-Anthropic endpoint (and their
                # presence would make the CLI prefer the wrong auth path). The CLI itself talks
                # to the localhost shim (_env_prefix); only the shim sees the real upstream.
                # ENABLE_TOOL_SEARCH=false: send every tool up front. With tool search on (claude
                # 2.1.30x), the CLI hides some tools behind ToolSearch, whose result carries
                # tool_reference blocks that the Qwen chat template 500s on (see anthropic_shim.py).
                out = {"ANTHROPIC_SHIM_UPSTREAM": self.base_url, "ANTHROPIC_AUTH_TOKEN": "unused",
                       "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ENABLE_TOOL_SEARCH": "false"}
                if self.model:
                    # Background/haiku calls route to the same served model (sglang ignores the
                    # requested name, but the trace should record what actually answered).
                    out["ANTHROPIC_SMALL_FAST_MODEL"] = self.model
                return out
            out = {name: _env_value(name) for name in _CLAUDE_AUTH if _env_value(name)}
            if not out:
                raise AgentError("claude agent needs ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN in .env")
            return out
        if self.cli == "codex":
            key = _env_value("OPENAI_API_KEY")
            if key:
                return {"OPENAI_API_KEY": key, "CODEX_API_KEY": key}  # codex exec uses CODEX_API_KEY
            if _codex_subscription_auth():
                return {}  # auth comes via the mounted ~/.codex/auth.json (see extra_mounts)
            raise AgentError(
                "codex agent needs OPENAI_API_KEY in .env, or a ChatGPT-subscription login "
                "(`codex login`) at ~/.codex/auth.json"
            )
        raise AgentError(f"unsupported cli: {self.cli!r}")

    def extra_mounts(self, task: Task) -> list[Mount]:
        mounts: list[Mount] = [(str(task.root / "instruction.md"), INSTRUCTION_PATH, True)]
        if self.cli == "claude" and self.base_url:
            mounts.append((str(_ANTHROPIC_SHIM), _CONTAINER_ANTHROPIC_SHIM, True))
        # No API key but a subscription login exists -> ship just auth.json (not all of
        # CODEX_HOME, which holds GBs of logs/state) so codex exec auths via the subscription.
        # Writable so codex can persist a token refresh in place.
        if self.cli == "codex" and not _env_value("OPENAI_API_KEY"):
            auth = _codex_subscription_auth()
            if auth:
                mounts.append((auth, _CONTAINER_CODEX_AUTH, False))
        return mounts

    def spec(self) -> dict:
        out = {
            "cli": self.cli,
            "model": self.model,
            "version": self.install_version,   # the build installed, default included
            "judge_during_trial": self.uses_judge,  # recorded so results/ capture the config
            "websearch": self.websearch,
        }
        # Absent on every row written before 2026-10-19 — those sandboxes all had open internet.
        out["network"] = "internet" if self.internet else "offline"
        if self.base_url:
            out["base_url"] = self.base_url
        return out
