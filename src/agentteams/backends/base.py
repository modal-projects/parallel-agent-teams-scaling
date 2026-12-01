"""The backend seam: where sandboxes run.

Every container the harness starts (agent sandbox, verifier, oracle) goes through the `Backend`
protocol below. Two implementations ship:

  docker.py   LocalDockerBackend — shells out to the `docker` CLI, so a human can read exactly what
              runs. One-turn agents only (no auto-resume), so it is for task checks and smoke runs.
  modal.py    ModalBackend — Modal sandboxes, volumes and tunnels. Keeps a sandbox alive between
              agent turns (auto-resume), snapshots it for preemption restarts, and reaches the
              deployed forum service. Teams need this.

A new infrastructure (Kubernetes, SkyPilot, ...) implements `Backend` + `Handle` + `Net` (see
docs/add_a_backend.md). `supports_resume = True` additionally needs `Handle.resume`,
`Handle.exit_detail`, and `Backend.start_from_snapshot`; `Backend.service_url` is how a team finds
the forum service.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

# (host, container) or (host, container, read_only). Resolved to absolute on use.
LegacyMount = tuple[str, str] | tuple[str, str, bool]


@dataclass(frozen=True, kw_only=True)
class MountSpec:
    container_path: str
    read_only: bool = False


@dataclass(frozen=True, kw_only=True)
class LocalMount(MountSpec):
    host_path: str


@dataclass(frozen=True, kw_only=True)
class ModalVolumeMount(MountSpec):
    volume_name: str
    sub_path: str | None = None
    environment_name: str | None = None
    version: int | None = 2
    create_if_missing: bool = True


Mount = LegacyMount | LocalMount | ModalVolumeMount

# Outbound allowlist with no reachable entry. Modal rejects `block_network` on a sandbox with open
# ports (a judge must keep its inbound tunnel), and an empty list means "unrestricted", so a sandbox
# that may reach nothing gets this loopback-only entry instead (verified 2026-10-19: tunnel 200,
# github.com blocked).
EGRESS_NONE = ["127.0.0.1/32"]
_URL_HOST = re.compile(r"https?://([A-Za-z0-9.\-]+)")


def url_hosts(values) -> set[str]:
    """Every http(s) hostname mentioned in `values` (env values, secrets, config text)."""
    return {h.lower().rstrip(".") for v in values for h in _URL_HOST.findall(str(v or ""))}


_EGRESS_RESOLVED: dict[str, set[str]] = {}   # host -> the /32s it last resolved to, in this process


def resolve_egress(hosts: Sequence[str], *, attempts: int = 10) -> list[str]:
    """Hostnames -> sorted IPv4 /32 CIDRs for Modal's `outbound_cidr_allowlist`.

    Modal filters egress by IP only, so each host is resolved here, at sandbox creation. Checked
    2026-10-19: a sandbox resolves *.modal.run / *.modal.direct / api.anthropic.com to exactly the IPs
    the host does, and `*.w.modal.host` judge tunnels each get their own record, which can lag the
    tunnel by a few seconds (hence the retries). A host that never resolves raises: an agent that
    cannot reach its judge or model must fail at launch, not burn its whole budget.

    A host that resolved earlier in this process falls back to that answer instead of raising. A
    preemption-restart re-resolves the same judge tunnel, and on 2026-10-24 that lookup failed for
    2 of 66 team members, which ended both with no grade while their judges were still up."""
    import socket

    cidrs: set[str] = set()
    for host in sorted(set(hosts)):
        if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
            cidrs.add(f"{host}/32")
            continue
        for i in range(attempts):
            try:
                infos = socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)
                _EGRESS_RESOLVED[host] = {f"{a[4][0]}/32" for a in infos}
                cidrs |= _EGRESS_RESOLVED[host]
                break
            except socket.gaierror:
                if i < attempts - 1:
                    time.sleep(3)
                elif host in _EGRESS_RESOLVED:
                    print(f"  egress: {host!r} does not resolve now; reusing its last answer "
                          f"{sorted(_EGRESS_RESOLVED[host])}")
                    cidrs |= _EGRESS_RESOLVED[host]
                else:
                    raise RuntimeError(f"egress host {host!r} does not resolve") from None
    return sorted(cidrs)


@dataclass
class RunResult:
    exit_code: int
    stdout: str
    stderr: str


class Net(Protocol):
    name: str

    def __enter__(self) -> "Net": ...
    def __exit__(self, *exc) -> None: ...


class Handle(Protocol):
    """A long-lived container (agent or verifier)."""

    def wait(self, timeout_s: int) -> bool:
        """Block until exit; return True if it timed out (and was killed)."""

    def export(self, paths: Sequence[str], dest: str) -> dict[str, str]:
        """Copy declared container paths to host `dest`. This is the boundary —
        only paths named here cross from phase 1 to phase 2. Missing paths are
        skipped (e.g. an oracle never writes submissions.jsonl)."""

    def cp_in(self, host: str, container: str) -> bool:
        """Copy a host path into this running container (host -> container)."""

    def exec(
        self,
        cmd: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: int = 600,
        secrets: dict[str, str] | None = None,
    ) -> RunResult:
        """Run a command inside this already-running container (phase-2 grade)."""

    def url(self, port: int) -> str:
        """Base URL another container in the same run reaches this one's `port` on.

        The one addressing seam: callers never construct a URL. Local resolves it to
        `http://<network-alias>:<port>`; Modal to the encrypted-port tunnel URL."""

    def logs(self) -> str: ...
    def stop(self) -> None: ...


class Backend(Protocol):
    def network(self) -> Net: ...

    def build(
        self, tag: str, context: str, *, dockerfile: str | None = None, timeout_s: int = 1800
    ) -> None:
        """Build `context` into image `tag`. Idempotent: skip if `tag` exists."""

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
        """One-shot container (verify / oracle phase 2)."""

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
    ) -> Handle:
        """Long-lived container (agent / verifier).

        `egress`: None = unrestricted outbound network; a list = only these hostnames are reachable
        (empty list = nothing). `image_commands`: shell commands baked into a cached image layer under
        the per-start files — how an offline agent gets its CLI (the install needs the internet)."""


