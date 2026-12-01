"""Modal backend: the `Backend` protocol over Modal sandboxes.

Three Docker concepts translate:
  - bind mounts      -> `start(files=)` baked into a per-start Image layer (add_local_*), or a Modal
                        Volume mount; the crossing (export/cp_in) -> Sandbox.open()
  - network aliases  -> encrypted-port tunnels; url(port) returns the tunnel URL
  - exec / wait      -> Sandbox.exec / poll-until-timeout
`modal` is imported lazily so the Docker backend never requires it installed.
"""

from __future__ import annotations

import os
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Sequence

from .base import EGRESS_NONE, LocalMount, ModalVolumeMount, Mount, Net, RunResult, resolve_egress

# Docker images in this repo use WORKDIR /app; Modal doesn't inherit a Dockerfile
# WORKDIR for sandboxes, so set it explicitly (override per deployment if needed).
MODAL_WORKDIR = os.environ.get("MODAL_WORKDIR", "/app")
# Sandbox max lifetime ceiling; the real per-trial timeout is enforced by wait().
MODAL_SANDBOX_TIMEOUT = int(os.environ.get("MODAL_SANDBOX_TIMEOUT") or 24 * 60 * 60)
# Entrypoint stdout+stderr is redirected here so logs survive a timeout: Modal 1.4.x has no
# per-process kill, so a timed-out trial reads this file (sandbox still up) instead of the
# entrypoint stream (which would block while the runaway process is still alive). See logs().
MODAL_LOG_PATH = "/tmp/.entrypoint.log"
# The durable, Volume-backed CLI trace the agent tees to (agents/cli_agent.py). resume() writes the turn
# sentinel here too so this single file carries both the full cross-epoch output AND the per-turn
# boundaries — making it the one source for trace + token/cost (see stores/layout.AGENT_OUTPUT_LOG_REL).
AGENT_OUTPUT_LOG_CONTAINER = "/logs/agent/agent_output.log"
# A container started with `privileged=True` needs real-kernel capabilities that gVisor blocks (e.g. a
# grader's own namespace sandbox); on Modal it runs on the VM runtime instead. No task in this repo sets
# it. MODAL_VM_RUNTIME=0 opts out (e.g. before the workspace is allowlisted for VM sandboxes).
MODAL_VM_RUNTIME = os.environ.get("MODAL_VM_RUNTIME", "1").strip().lower() not in ("0", "false", "no", "")


def _modal_environment_name() -> str | None:
    name = (os.environ.get("MODAL_ENVIRONMENT") or "").strip()
    return name or None


@dataclass
class ModalNet:
    """No-op network. Modal sandboxes share no private docker network — they reach
    each other by per-port tunnel URL (see ModalHandle.url). Kept so the
    `with backend.network() as net:` shape is identical across backends."""

    name: str = "modal"

    def __enter__(self) -> "ModalNet":
        return self

    def __exit__(self, *exc) -> None:
        return None


def _modal_secrets(modal, secrets: dict[str, str] | None) -> list:
    """Ship a flat env dict to a sandbox as a single in-line Secret (keys go only to
    the containers the caller explicitly passes them to — never the verifier)."""
    return [modal.Secret.from_dict(secrets)] if secrets else []


@dataclass
class ModalHandle:
    # A Modal sandbox created WITHOUT an entrypoint command — so it stays alive (a sandbox
    # with a command terminates when that command exits, taking its filesystem with it, which
    # would defeat the export-after-exit boundary that `docker run -d` + `docker cp` gives us
    # locally). The actual command runs as an exec'd `proc` inside it; the sandbox lives until
    # stop(). `proc` is None for an idle holder.
    sb: object            # modal.Sandbox
    modal: object         # the imported modal module (lazy)
    proc: object | None = None    # the entrypoint ContainerProcess (agent cmd / verifier server)
    exit_code: int | None = None  # set by wait() on a non-timeout exit; None if killed at timeout
    _tunnels: dict | None = None
    _env: dict | None = None              # env for re-exec'd resume turns (carries the start() env)
    _secret_objs: list = field(default_factory=list)  # secrets for resume turns (same as start())

    @property
    def _fs(self):
        return self.sb.filesystem

    def url(self, port: int) -> str:
        if self._tunnels is None:
            self._tunnels = self.sb.tunnels()
        return self._tunnels[port].url

    def wait(self, timeout_s: int) -> bool:
        # Poll the entrypoint process to enforce a client-side timeout (mirrors `docker wait`).
        # Returns True if it timed out; otherwise records the exit status so a crash isn't read
        # as success. On timeout the sandbox is left RUNNING (unlike a local `docker kill`, which
        # leaves an inspectable stopped container): Modal has no per-process kill, so stop() must
        # do the teardown — but only after logs()/export() have read the still-alive sandbox.
        if self.proc is None:
            return False
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                code = self.proc.poll()
            except Exception as exc:  # noqa: BLE001
                # proc.poll() raises (e.g. modal NotFoundError) when the underlying sandbox is torn
                # down mid-wait — a preemption/infra reclaim. This MUST NOT propagate: an uncaught
                # raise here unwinds through the caller's ThreadPoolExecutor and crashes the whole
                # runner (taking every other agent with it). Confirm via the sandbox: if the
                # worker is genuinely gone, report it as a SIGKILL-style exit (137, not-timed-out) so
                # the caller's preemption-restart recovers it; if the sandbox is still up, it was a
                # transient hiccup — keep polling.
                if self._sandbox_gone():
                    print(f"  wait: sandbox gone mid-wait ({type(exc).__name__}: {exc}) -> exit 137 (preemption)")
                    self.exit_code = 137
                    return False
                time.sleep(2)
                continue
            if code is not None:
                self.exit_code = code
                return False
            time.sleep(2)
        return True

    def _sandbox_gone(self) -> bool:
        """True iff the sandbox itself has terminated (or is unreachable). Discriminates a real
        whole-sandbox loss from a transient proc.poll() error so wait() doesn't kill a live run."""
        try:
            return self.sb.poll() is not None
        except Exception:  # noqa: BLE001 — can't reach the sandbox at all -> treat as gone
            return True

    def resume(self, cmd: Sequence[str]) -> None:
        """Run another agent turn inside this still-alive sandbox (auto-resume).

        The prior turn's process has exited but the sandbox — and the agent's /app workspace
        and CLI session state (CODEX_HOME rollouts) — persist, so the new turn continues where
        the last left off. Output is appended to MODAL_LOG_PATH (not truncated) and preceded by
        a turn sentinel so usage.parse_agent_log_multi can split per-turn spend. The sentinel
        carries the sandbox wall-clock (`date` runs in-container, the same clock submissions.jsonl
        stamps) so usage.usage_timeline can place each turn's cumulative spend on the run's
        timeline. The new process replaces `proc`, so the existing wait() polls it like turn 0."""
        from ..usage import RESUME_SENTINEL  # lazy: keeps backends/ importable without the rest

        # `<sentinel> <iso-ts>` on its own line; the ts is generated in the sandbox so it shares
        # the submission clock (GNU date %3N -> millisecond ISO-8601, matching submissions.jsonl).
        # Write it to BOTH the ephemeral entrypoint log (live tails) AND the durable agent_output.log
        # (same TS) so the Volume-backed single source carries per-turn boundaries for usage/timeline.
        prefix = f"\n{RESUME_SENTINEL} "
        wrapped = ["sh", "-c",
                   f"TS=\"$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)\"; "
                   f"printf '%s%s\\n' {shlex.quote(prefix)} \"$TS\" >>{MODAL_LOG_PATH}; "
                   f"printf '%s%s\\n' {shlex.quote(prefix)} \"$TS\" >>{AGENT_OUTPUT_LOG_CONTAINER} 2>/dev/null || true; "
                   f"exec {shlex.join(cmd)} >>{MODAL_LOG_PATH} 2>&1"]
        self.proc = self.sb.exec(
            *wrapped, env=self._env or {}, secrets=self._secret_objs or [], workdir=MODAL_WORKDIR,
        )
        self.exit_code = None

    def oom_killed(self) -> bool:
        # Modal has no docker-inspect-style kernel OOM flag; a crash is just an `error`
        # here (Modal surfaces OOM out-of-band). Kept for Handle parity with local.
        return False

    def exit_detail(self) -> dict:
        """Best-effort extra context on why the exec process ended (folded into agent_crash.json).

        `sandbox_alive` is the discriminator the saved artifacts otherwise can't give us: the agent
        command runs as an exec'd proc ALONGSIDE the sandbox's `sleep infinity` keepalive, so if the
        proc died non-zero while the sandbox is still up (poll() is None) the agent PROCESS was killed
        in place — the kernel OOM-killer reaping the node process. If the sandbox itself is gone
        (poll() returns a code) the whole worker went down — a preemption/infra termination. poll()
        is non-blocking (unlike reading the log stream), so this is safe to call at crash time."""
        detail: dict = {"exit_code": self.exit_code}
        try:
            detail["sandbox_alive"] = self.sb.poll() is None
        except Exception:  # noqa: BLE001 — best-effort diagnostics
            detail["sandbox_alive"] = None
        return detail

    def snapshot_filesystem(self, timeout: int = 300):
        """Capture the sandbox's whole writable filesystem — /app (the working train_gpt.py, edits in
        flight) AND $CODEX_HOME/sessions/rollout-*.jsonl (the CLI session memory) — as a Modal Image.
        Mounted Volumes are NOT part of the snapshot (they re-attach to a fresh sandbox on their own),
        which is exactly what we want: the snapshot carries the ephemeral half, the Volume the durable
        half. Recreate from it with start_from_snapshot so `codex exec resume --last` reattaches the
        session after a preemption. Call at a turn boundary (the agent proc has exited -> FS quiescent).
        Verified on CPU (scripts/snapshot_resume_probe.py): recreate + resume recalls the prior turn."""
        return self.sb.snapshot_filesystem(timeout=timeout)

    def export(self, paths: Sequence[str], dest: str) -> dict[str, str]:
        Path(dest).mkdir(parents=True, exist_ok=True)
        crossed: dict[str, str] = {}
        for path in paths:
            target = Path(dest) / Path(path).name
            try:
                self._fs.copy_to_local(path, str(target))
            except Exception:  # noqa: BLE001 — not in container: same skip as `docker cp`
                print(f"  export: no {path} in the container (nothing to copy)")
                continue
            crossed[path] = str(target)
        return crossed

    def cp_in(self, host: str, container: str) -> bool:
        try:
            try:
                self._fs.make_directory(str(PurePosixPath(container).parent), create_parents=True)
            except Exception:  # noqa: BLE001 — already exists
                pass
            self._fs.copy_from_local(str(Path(host).resolve()), container)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  cp_in: failed {host} -> {container}: {exc}")
            return False

    def exec(
        self,
        cmd: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: int = 600,
        secrets: dict[str, str] | None = None,
    ) -> RunResult:
        try:
            p = self.sb.exec(
                *cmd, env=env or {}, secrets=_modal_secrets(self.modal, secrets),
                timeout=timeout_s, workdir=MODAL_WORKDIR,
            )
            p.wait()
            return RunResult(p.returncode or 0, p.stdout.read(), p.stderr.read())
        except Exception as exc:  # noqa: BLE001 — surface as a failed grade, don't crash the trial
            return RunResult(124, "", str(exc))

    def logs(self) -> str:
        # The entrypoint's captured output, read from MODAL_LOG_PATH rather than the process
        # stream: reading the stream blocks until the process exits, so a still-running server
        # (verifier/bus) or a timed-out-but-not-yet-stopped agent would hang. `cat` of the file
        # never blocks and works as long as the sandbox is up — which it is until stop().
        if self.proc is None:
            return ""
        return self.exec(["cat", MODAL_LOG_PATH]).stdout

    def stop(self) -> None:
        try:
            self.sb.terminate()
        except Exception:  # noqa: BLE001 — best-effort teardown
            pass


class ModalBackend:
    backend_name = "modal"
    supports_resume = True  # sandboxes stay alive after a turn exits, so resume re-execs into them

    def __init__(self, app_name: str | None = None):
        import modal  # lazy: the local backend never needs modal installed

        self.modal = modal
        self.environment_name = _modal_environment_name()
        self.app = modal.App.lookup(
            app_name or os.environ.get("MODAL_APP_NAME", "agentteams"),
            environment_name=self.environment_name,
            create_if_missing=True,
        )
        self._images: dict[str, object] = {}  # tag -> modal.Image (build is idempotent)
        self._volumes: dict[tuple[str, str | None, int | None], object] = {}

    def network(self) -> ModalNet:
        return ModalNet()

    def service_url(self, app_name: str, name: str) -> str:
        """Resolve a deployed Modal web service's URL (the forum service — see modal_services.py).
        It is deployed once (`modal deploy`), not started per run."""
        return self.modal.Function.from_name(
            app_name, name, environment_name=self.environment_name,
        ).get_web_url()

    def build(self, tag: str, context: str, *, dockerfile: str | None = None, timeout_s: int = 1800) -> None:
        if tag in self._images:
            return
        ctx = Path(context)
        dockerfile_path = ctx / (dockerfile or "Dockerfile")
        # from_dockerfile is lazy — the image builds (remotely, layer-cached) the first
        # time a sandbox uses it. COPY/ADD in the Dockerfile resolve against context_dir.
        self._images[tag] = self.modal.Image.from_dockerfile(dockerfile_path, context_dir=ctx)

    def _image_with_files(self, tag: str, files: Sequence[Mount], commands: Sequence[str] = ()):
        image = self._images.get(tag)
        if image is None:
            raise RuntimeError(f"image {tag!r} not built — call build() before start()")
        if commands:
            # Under the per-start file layers, so Modal caches it across trials (built once per
            # task image x command string, with internet, at image-build time).
            image = image.run_commands(*commands)
        # `start(files=)` carries inputs present before the entrypoint runs; bake them
        # into a thin layer (copy-after-create would race the entrypoint).
        for m in files:
            if isinstance(m, ModalVolumeMount):
                continue
            if isinstance(m, LocalMount):
                host, container = m.host_path, m.container_path
            else:
                host, container = m[0], m[1]
            p = Path(host).resolve()
            if p.is_dir():
                if not any(p.iterdir()):
                    continue  # empty output dir (e.g. /logs): created in-container, nothing to bake
                image = image.add_local_dir(str(p), container, copy=True)
            else:
                image = image.add_local_file(str(p), container, copy=True)
        return image

    def _volume_for_mount(self, mount: ModalVolumeMount):
        key = (mount.volume_name, mount.environment_name, mount.version)
        volume = self._volumes.get(key)
        if volume is None:
            volume = self.modal.Volume.from_name(
                mount.volume_name,
                environment_name=mount.environment_name,
                create_if_missing=mount.create_if_missing,
                version=mount.version,
            )
            self._volumes[key] = volume
        if mount.sub_path is not None or mount.read_only:
            return volume.with_mount_options(read_only=mount.read_only, sub_path=mount.sub_path)
        return volume

    @staticmethod
    def _sandbox_tags(files: Sequence[Mount]) -> dict[str, str]:
        """Best-effort identity tags for `modal.Sandbox.list(app_id=…, tags=…)`, derived from the trial's
        Volume mount (…/<group>/<run>/<trial>/{agent_logs,verifier_logs}) — the only per-trial identity
        start() sees. They let you find and terminate one run's sandboxes by hand (stopping the runner does
        NOT stop its agents); nothing in the harness reads them, so they are never load-bearing."""
        for m in files:
            if not isinstance(m, ModalVolumeMount):
                continue
            parts = [p for p in str(m.sub_path or "").strip("/").split("/") if p]
            if len(parts) < 3:
                return {}
            role = {"/logs": "agent", "/logs/verifier": "verifier"}.get(str(m.container_path), "other")
            san = lambda x: re.sub(r"[^A-Za-z0-9_.-]+", "-", x)[:63]  # noqa: E731 — tag-safe
            return {"role": role, "run": san(parts[-3]), "trial": san(parts[-2])}
        return {}

    def _volume_mounts(self, files: Sequence[Mount]) -> dict[str, object]:
        volumes: dict[str, object] = {}
        for m in files:
            if isinstance(m, ModalVolumeMount):
                volumes[m.container_path] = self._volume_for_mount(m)
        return volumes

    @staticmethod
    def _resources(resources: dict | None):
        r = resources or {}
        # Build Modal's GPU spec from the requested count + a per-task type. The type comes from
        # resources["gpu_type"] (task.toml [environment].gpu_type, or a YAML verifier_resources
        # override), falling back to $MODAL_GPU then A10G. A count > 1 uses Modal's "<type>:<count>"
        # syntax; a "!" suffix on the type (e.g. "H100!") pins the exact card so Modal cannot
        # silently upgrade H100->H200, which matters when a task's budget assumes specific hardware
        # (the kernel tasks' timing gate rejects any other card). gpus<=0 -> CPU-only (gpu=None).
        count = int(r.get("gpus") or 0)
        gpu = None
        if count:
            gtype = str(r.get("gpu_type") or os.environ.get("MODAL_GPU", "A10G"))
            # The "!" is parsed server-side, not by the client (parse_gpu_config only uppercases and
            # splits off ":<count>"), so it is passed through verbatim on every SDK version. Probed
            # 2026-09-07 on modal 1.4.3: gpu="H100!" is accepted and lands on an H100 80GB HBM3,
            # while a bogus type still raises InvalidError ("H999 is not a valid GPU type"). An
            # earlier version of this code stripped the "!" on the assumption that 1.4.3 rejected
            # it; that silently unpinned every task and cost 5 of 10 kernelbench kda forum members,
            # whose H200 judges failed the task's H100-only hardware gate for 12 h.
            gpu = gtype if (":" in gtype or count == 1) else f"{gtype}:{count}"
        return r.get("cpus"), r.get("memory_mb"), gpu

    def start(
        self,
        tag: str,
        cmd: Sequence[str],
        *,
        files: Sequence[Mount] = (),
        ports: Sequence[int] = (),
        env: dict[str, str] | None = None,
        network: Net | None = None,
        aliases: Sequence[str] = (),       # ignored on Modal (no private DNS; see url())
        secrets: dict[str, str] | None = None,
        resources: dict | None = None,
        privileged: bool = False,          # -> Modal VM runtime (real kernel) when MODAL_VM_RUNTIME
        shm_size: str | None = None,       # ignored on Modal (VM sandbox sizes /dev/shm off RAM)
        image: object | None = None,       # override the per-tag image (preemption-restart: a snapshot)
        egress: Sequence[str] | None = None,       # None = open; else the only reachable hosts
        image_commands: Sequence[str] = (),        # cached layer under the files (offline CLI install)
    ) -> ModalHandle:
        # `image` override (a filesystem snapshot from start_from_snapshot) skips the per-tag build and
        # the bind-mount baking — the bind-mounted files already live inside the snapshot FS; only the
        # Volume mounts in `files` are (re-)attached below, since Volumes are never part of a snapshot.
        image = image if image is not None else self._image_with_files(tag, files, image_commands)
        cpu, memory, gpu = self._resources(resources)
        secret_objs = _modal_secrets(self.modal, secrets)
        # A privileged request opts this sandbox into the VM runtime (a real kernel; see MODAL_VM_RUNTIME).
        experimental_options = {"vm_runtime": True} if (privileged and MODAL_VM_RUNTIME) else None
        # Keep the sandbox alive independently of the work we exec into it. Creating without a
        # command runs the IMAGE's own CMD/ENTRYPOINT as the sandbox's main process — needed by the
        # a verifier image that serves from its own entrypoint, but fatal for a task whose Dockerfile CMD
        # is its grader (e.g. a Harbor task's `CMD ["/tests/test.sh"]`): that CMD runs, fails (the
        # grader isn't present in the agent sandbox), the main process exits, and Modal tears the
        # whole sandbox down — taking the agent with it. So when WE have a command to run (the agent,
        # or a serve_cmd), override the image CMD with a no-op keep-alive and exec the real command
        # alongside it; when we don't (cmd empty), let the image entrypoint be the main process.
        keepalive = ["sleep", "infinity"] if cmd else []
        create_kwargs = dict(
            app=self.app,
            image=image,
            env=env or {},
            secrets=secret_objs,
            volumes=self._volume_mounts(files),
            encrypted_ports=list(ports),
            cpu=cpu,
            memory=memory,
            gpu=gpu,
            workdir=MODAL_WORKDIR,
            timeout=MODAL_SANDBOX_TIMEOUT,
            experimental_options=experimental_options,
            # No environment_name: the sandbox inherits it from `app` (looked up with
            # self.environment_name in __init__). Passing it here is deprecated (2025-07-16).
        )
        egress_note = ""
        if egress is not None:
            # Enforced by Modal outside the sandbox, so an agent running as root cannot undo it
            # (an in-sandbox iptables rule could be). See resolve_egress for the IP-only caveat.
            cidrs = resolve_egress(egress)
            create_kwargs["outbound_cidr_allowlist"] = cidrs or EGRESS_NONE
            egress_note = f" egress={len(set(egress))} hosts/{len(cidrs)} ips"
        tags = self._sandbox_tags(files)
        try:
            sb = self.modal.Sandbox.create(*keepalive, **create_kwargs, **({"tags": tags} if tags else {}))
        except Exception as exc:  # noqa: BLE001 — tags are a convenience; never let them block a launch
            # Only a TAG rejection is retried untagged; anything else (an image build failure, quota,
            # a bad GPU spec) is the real error and must surface as itself.
            if not tags or "tag" not in str(exc).lower():
                raise
            print(f"  sandbox tags rejected ({type(exc).__name__}: {exc}); creating untagged")
            sb = self.modal.Sandbox.create(*keepalive, **create_kwargs)
        print(f"  sandbox {sb.object_id} started" + (f" ({tags.get('role')} {tags.get('trial', '')[:60]})" if tags else "")
              + (f" gpu={gpu}" if gpu else "") + f" mem={memory} cpu={cpu}" + egress_note)
        proc = None
        if cmd:
            # Redirect to a file (then exec, so the shell is replaced and proc.poll() reflects
            # the real command's exit code) — logs() reads the file, which survives a timeout
            # when the entrypoint stream cannot be read (see MODAL_LOG_PATH / wait()).
            wrapped = ["sh", "-c", f"exec {shlex.join(cmd)} >{MODAL_LOG_PATH} 2>&1"]
            try:
                proc = sb.exec(*wrapped, env=env or {}, secrets=secret_objs, workdir=MODAL_WORKDIR)
            except BaseException as exc:
                # The caller never gets a handle to this sandbox, so terminate it here: its keep-alive
                # would hold it (and its GPU) until MODAL_SANDBOX_TIMEOUT. On 2026-10-04
                # Modal took 35-41 s to start eight containers, this exec gave up after ~20 s with
                # "container ... not found ... already shut down", and the eight sandboxes then ran idle
                # for 12.5 h (seven H100 judges) until they were terminated by hand.
                print(f"  sandbox {sb.object_id}: launch exec failed ({type(exc).__name__}: {exc}) — terminating it")
                try:
                    sb.terminate()
                except Exception as term_exc:  # noqa: BLE001 — the launch error is the one to raise
                    print(f"  sandbox {sb.object_id}: terminate failed too ({term_exc}); "
                          f"reap it with scripts/sandboxes.py")
                raise
        # Stash env/secrets so resume() can re-exec further turns with the same context.
        return ModalHandle(sb, self.modal, proc=proc, _env=env or {}, _secret_objs=secret_objs)

    def start_from_snapshot(
        self,
        snapshot_image: object,
        cmd: Sequence[str],
        *,
        files: Sequence[Mount] = (),
        env: dict[str, str] | None = None,
        network: Net | None = None,
        secrets: dict[str, str] | None = None,
        resources: dict | None = None,
        privileged: bool = False,
        egress: Sequence[str] | None = None,
    ) -> ModalHandle:
        """Recreate a sandbox FROM a filesystem snapshot (see ModalHandle.snapshot_filesystem) and run
        `cmd` as its first turn — preemption-restart's way to bring an agent back with its /app + CLI
        session intact. The snapshot already holds the bind-mounted files (instruction.md,
        .resume_prompt.md, auth.json, the installed CLI), so only the Volume mounts in `files` are
        re-attached. Mirrors start() exactly otherwise (same resources/env/secrets/keepalive), so the
        returned handle drives turns (wait/resume/snapshot) identically."""
        return self.start(
            "", cmd, files=files, env=env, network=network, secrets=secrets,
            resources=resources, image=snapshot_image, privileged=privileged, egress=egress,
        )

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
        # One-shot (not on the hot path — run.py uses start()+exec()). Run to completion.
        h = self.start(tag, cmd, files=files, env=env, secrets=secrets, resources=resources)
        timed_out = h.wait(timeout_s)
        out = h.logs()
        h.stop()
        return RunResult(124 if timed_out else 0, out, "")
