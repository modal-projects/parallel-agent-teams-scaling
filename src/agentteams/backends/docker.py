"""Local Docker backend: the `Backend` protocol over the `docker` CLI."""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .base import LocalMount, ModalVolumeMount, Mount, Net, RunResult


def _docker(args: Sequence[str], *, timeout: int | None = None, check: bool = True, capture: bool = True):
    proc = subprocess.run(["docker", *args], text=True, capture_output=capture, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"`docker {' '.join(args)}` failed ({proc.returncode}): {proc.stderr}")
    return proc


def _local_mount_parts(m: Mount) -> tuple[str, str, bool]:
    if isinstance(m, LocalMount):
        return m.host_path, m.container_path, m.read_only
    if isinstance(m, ModalVolumeMount):
        raise RuntimeError("Modal Volume mounts can only be used with the Modal backend")
    host, container = m[0], m[1]
    read_only = len(m) > 2 and bool(m[2])
    return host, container, read_only


def _mount_args(files: Sequence[Mount]) -> list[str]:
    args: list[str] = []
    for m in files:
        host, container, read_only = _local_mount_parts(m)
        spec = f"{Path(host).resolve()}:{container}" + (":ro" if read_only else "")
        args += ["-v", spec]
    return args


def _env_args(env: dict[str, str] | None, secrets: dict[str, str] | None) -> list[str]:
    args: list[str] = []
    for source in (env, secrets):
        for key, value in (source or {}).items():
            args += ["-e", f"{key}={value}"]
    return args


def _resource_args(resources: dict | None) -> list[str]:
    if not resources:
        return []
    args: list[str] = []
    if resources.get("cpus"):
        args += ["--cpus", str(resources["cpus"])]
    if resources.get("memory_mb"):
        args += ["--memory", f"{resources['memory_mb']}m"]
    if resources.get("gpus"):
        # Pass the GPU count through to docker (needs the nvidia runtime). Previously dropped
        # silently, which let a GPU task run on CPU and "succeed" with garbage — fail loud instead.
        args += ["--gpus", str(resources["gpus"])]
    return args


@dataclass
class LocalNet:
    name: str
    backend: "LocalDockerBackend"

    def __enter__(self) -> "LocalNet":
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(["docker", "network", "rm", self.name], capture_output=True, text=True)


@dataclass
class LocalHandle:
    cid: str
    backend: "LocalDockerBackend"
    exit_code: int | None = None   # set by wait() on a non-timeout exit; None if killed at timeout
    aliases: tuple[str, ...] = ()  # network aliases this container answers to (for url())

    def url(self, port: int) -> str:
        # Peers on the same docker network reach it by alias; fall back to the container
        # id (also resolvable on a user-defined network) when started without one.
        host = self.aliases[0] if self.aliases else self.cid[:12]
        return f"http://{host}:{port}"

    def wait(self, timeout_s: int) -> bool:
        """Block until the container stops or `timeout_s` elapses. Returns True if it timed out
        (and was killed). On a normal exit, records the container's exit status in `exit_code`
        so the caller can tell a clean finish (0) from a crash / OOM-kill (non-zero)."""
        try:
            proc = subprocess.run(["docker", "wait", self.cid], timeout=timeout_s,
                                  capture_output=True, text=True)
            try:
                self.exit_code = int((proc.stdout or "").strip().splitlines()[-1])
            except (ValueError, IndexError):
                self.exit_code = None
            return False
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", self.cid], capture_output=True, text=True)
            return True

    def oom_killed(self) -> bool:
        """Whether the kernel OOM-killer reaped this container (Docker's authoritative flag).
        Must be called before stop() removes the container."""
        proc = subprocess.run(["docker", "inspect", "-f", "{{.State.OOMKilled}}", self.cid],
                              capture_output=True, text=True)
        return proc.stdout.strip() == "true"

    def exit_detail(self) -> dict:
        """Extra crash context (folded into agent_crash.json). Docker keeps the authoritative
        OOM flag and the container's own error string; read both before stop() removes it."""
        proc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.ExitCode}}|{{.State.OOMKilled}}|{{.State.Error}}", self.cid],
            capture_output=True, text=True,
        )
        parts = (proc.stdout.strip().split("|", 2) + ["", "", ""])[:3]
        return {"exit_code": self.exit_code, "oom_killed": parts[1] == "true",
                "docker_error": parts[2] or None}

    def export(self, paths: Sequence[str], dest: str) -> dict[str, str]:
        Path(dest).mkdir(parents=True, exist_ok=True)
        crossed: dict[str, str] = {}
        for path in paths:
            target = Path(dest) / Path(path).name
            proc = subprocess.run(
                ["docker", "cp", f"{self.cid}:{path}", str(target)], capture_output=True, text=True
            )
            if proc.returncode == 0:
                crossed[path] = str(target)
            else:
                print(f"  export: no {path} in the container (nothing to copy)")
        return crossed

    def cp_in(self, host: str, container: str) -> bool:
        proc = subprocess.run(
            ["docker", "cp", str(Path(host).resolve()), f"{self.cid}:{container}"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"  cp_in: failed {host} -> {container}: {proc.stderr.strip()}")
        return proc.returncode == 0

    def exec(
        self,
        cmd: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: int = 600,
        secrets: dict[str, str] | None = None,
    ) -> RunResult:
        args = ["exec", *_env_args(env, secrets), self.cid, *cmd]
        try:
            proc = _docker(args, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            return RunResult(124, exc.stdout or "", exc.stderr or "")
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def logs(self) -> str:
        proc = subprocess.run(["docker", "logs", self.cid], capture_output=True, text=True)
        return proc.stdout + proc.stderr

    def stop(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.cid], capture_output=True, text=True)


class LocalDockerBackend:
    backend_name = "local"
    supports_resume = False  # auto-resume needs a persistent idle container; deferred (Modal-only for now)

    def network(self) -> LocalNet:
        name = f"agentteams-{uuid.uuid4().hex[:12]}"
        _docker(["network", "create", name])
        return LocalNet(name, self)

    def _image_exists(self, tag: str) -> bool:
        return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0

    def build(self, tag: str, context: str, *, dockerfile: str | None = None, timeout_s: int = 1800) -> None:
        if self._image_exists(tag):
            return
        args = ["build", "-t", tag]
        if dockerfile:
            args += ["-f", str(Path(context) / dockerfile)]
        args += [str(context)]
        # Captured (not streamed) so it doesn't fight the progress spinner; the build
        # log surfaces only on failure, via the RuntimeError _docker raises with stderr.
        _docker(args, timeout=timeout_s)

    def run(
        self,
        tag: str,
        cmd: Sequence[str],
        *,
        files: Sequence[Mount] = (),
        env: dict[str, str] | None = None,
        network: Net | None = None,
        timeout_s: int = 600,
        secrets: dict[str, str] | None = None,
        resources: dict | None = None,
    ) -> RunResult:
        args = ["run", "--rm"]
        args += _mount_args(files)
        args += _env_args(env, secrets)
        args += _resource_args(resources)
        if network is not None:
            args += ["--network", network.name]
        args += [tag, *cmd]
        try:
            proc = _docker(args, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            return RunResult(124, exc.stdout or "", exc.stderr or "")
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def start(
        self,
        tag: str,
        cmd: Sequence[str],
        *,
        files: Sequence[Mount] = (),
        ports: Sequence[int] = (),
        env: dict[str, str] | None = None,
        network: Net | None = None,
        aliases: Sequence[str] = (),
        secrets: dict[str, str] | None = None,
        resources: dict | None = None,
        privileged: bool = False,
        shm_size: str | None = None,
        egress: Sequence[str] | None = None,
        image_commands: Sequence[str] = (),
    ) -> LocalHandle:
        # Local runs are dev smokes: no egress filter here (docker would need a proxy to allow just the
        # judge/model hosts), and image_commands are skipped because the agent's install guard falls
        # back to installing at runtime. Say so rather than pretend.
        if egress is not None:
            print("  NOTE: local backend does not enforce the egress allowlist (Modal-only)")
        args = ["run", "-d"]
        if privileged:
            args += ["--privileged"]
        if shm_size:
            args += ["--shm-size", shm_size]
        args += _mount_args(files)
        args += _env_args(env, secrets)
        args += _resource_args(resources)
        if network is not None:
            args += ["--network", network.name]
        for alias in aliases:
            args += ["--network-alias", alias]
        for port in ports:
            args += ["--expose", str(port)]
        args += [tag, *cmd]
        proc = _docker(args)
        return LocalHandle(proc.stdout.strip(), self, aliases=tuple(aliases))


