"""The team channel: how members of one team talk, and how the host keeps a copy.

A team uses exactly one channel:

  forum         a flat team. Every member can post titled notes and read everyone's posts
                (sandbox tool: /app/comm.py post | list | read). Nobody manages anybody.
  orchestrator  a managed team. Member agent_0 is the orchestrator: it assigns work to the other
                members (the workers) and reads their reports. Workers never hear from each other
                (sandbox tool: /app/orch.py assign | wait | report | ...).

Both channels live on one HTTP service (services/channel_server.py), shared by every run and
namespaced per team by a salted, unguessable path. Sandboxes reach it at BUS_URL. The host uses
`ChannelRef` to open the channel before any sandbox starts and to mirror every message into the run
store (bus/<team>/forum/posts.jsonl or bus/<team>/orch/messages.jsonl), so a run can be analyzed
without the service.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .backends.base import Backend
from .stores.base import RunStore

CHANNELS = ("forum", "orchestrator")

SANDBOX_TOOLS = Path(__file__).resolve().parent / "sandbox_tools"
FORUM_TOOL = (str(SANDBOX_TOOLS / "comm.py"), "/app/comm.py")   # (host path, sandbox path)
ORCH_TOOL = (str(SANDBOX_TOOLS / "orch.py"), "/app/orch.py")

# The deployed channel service (backends/modal_services.py). Override to point at your own deployment.
SERVICES_APP = os.environ.get("AGENTTEAMS_SERVICES_APP") or "agentteams-services"
CHANNEL_SERVICE = "channels"


def _auth_headers() -> dict[str, str]:
    """Modal proxy-auth headers, sent when this process has a token (see backends/modal_services.py)."""
    key, secret = os.environ.get("MODAL_PROXY_TOKEN_ID"), os.environ.get("MODAL_PROXY_TOKEN_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


@dataclass
class ChannelRef:
    """One team's namespace on the channel service. `url` carries the salted namespace: the
    endpoint is public by default, so the namespace must not be derivable from run or task names."""

    url: str

    def _get(self, path: str, *, timeout: int = 20) -> dict:
        req = urllib.request.Request(self.url + path, headers=_auth_headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def _post(self, path: str, payload: dict, *, timeout: int = 30) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **_auth_headers()})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def _dump(self, path: str, key: str, *, attempts: int = 3) -> list[dict] | None:
        """Every row under `path` (bodies included). Retries: a redeploy or a container restart makes
        the service briefly unreachable. None means unreachable; [] means empty."""
        for i in range(attempts):
            try:
                return list(self._get(path, timeout=30).get(key) or [])
            except Exception:  # noqa: BLE001
                if i + 1 < attempts:
                    time.sleep(2)
        return None

    def healthy(self, *, attempts: int = 3) -> bool:
        for i in range(attempts):
            try:
                self._get("/health", timeout=30)
                return True
            except Exception:  # noqa: BLE001
                if i + 1 < attempts:
                    time.sleep(3)
        return False

    def forum_dump(self) -> list[dict] | None:
        return self._dump("/forum/dump", "posts")

    def orch_open(self, orchestrator: str, workers: list[str], *, attempts: int = 3) -> dict | None:
        """Register the orchestrated team's roster. An HTTP error response is the server's verdict,
        returned as its body and never retried; None means unreachable."""
        for i in range(attempts):
            try:
                return self._post("/orch/open", {"orchestrator": orchestrator, "workers": list(workers)})
            except urllib.error.HTTPError as e:
                try:
                    return json.loads(e.read().decode("utf-8", errors="replace"))
                except Exception:  # noqa: BLE001
                    return {"ok": False, "error": f"HTTP {e.code}"}
            except Exception:  # noqa: BLE001 — cold start / transient network
                if i + 1 < attempts:
                    time.sleep(3)
        return None

    def orch_dump(self) -> list[dict] | None:
        return self._dump("/orch/dump", "rows")


def open_channel(backend: Backend, *, namespace: str, say: Callable[[str], None]) -> ChannelRef:
    """Resolve the deployed channel service and check it answers, before any sandbox launches: a dead
    channel should abort the run now, not surface hours later."""
    if not hasattr(backend, "service_url"):
        raise SystemExit("a team needs the deployed channel service; this backend has no service_url() "
                         "(see docs/add_a_backend.md)")
    base_url = backend.service_url(SERVICES_APP, CHANNEL_SERVICE).rstrip("/")
    ref = ChannelRef(url=f"{base_url}/{re.sub(r'[^A-Za-z0-9_.-]', '_', namespace)}")
    if not ref.healthy():
        raise SystemExit(f"channel service not reachable at {ref.url} — deploy it with "
                         "`modal deploy -m agentteams.backends.modal_services`")
    say("channel service ready")
    return ref


def mirror(run_store: RunStore, team: str, channel: str, ref: ChannelRef,
           say: Callable[[str], None], *, when: str) -> list[dict] | None:
    """Copy the team's whole channel (bodies included) into the run store. Called periodically during
    the run and once at the end. Returns the rows (None = the service was unreachable)."""
    if channel == "forum":
        rows, rel, what = ref.forum_dump(), f"bus/{team}/forum/posts.jsonl", "post"
    else:
        rows, rel, what = ref.orch_dump(), f"bus/{team}/orch/messages.jsonl", "message"
    if rows is None:
        say(f"{channel}: mirror SKIPPED ({when}) — service unreachable (the rows remain at {ref.url})")
        return None
    if not rows:
        return rows
    try:
        run_store.write_text(rel, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        n = len(rows) if channel == "forum" else sum(1 for r in rows if r.get("kind") in ("assign", "report", "note"))
        say(f"{channel}: mirrored {n} {what}(s) to the run store ({when})")
    except Exception as exc:  # noqa: BLE001 — provenance never blocks the run
        say(f"{channel}: mirror failed ({when}): {exc}")
    return rows


def orch_summary(rows: list[dict] | None) -> dict | None:
    """Message counts per kind and per worker from an orchestrator-channel dump (run summary)."""
    if rows is None:
        return None
    roster = next((r for r in rows if r.get("kind") == "open"), None)
    msgs = [r for r in rows if r.get("kind") in ("assign", "report", "note")]
    per_worker: dict[str, dict] = {}
    for w in (roster or {}).get("workers") or []:
        per_worker[w] = {"assigns": sum(1 for m in msgs if m["kind"] == "assign" and m.get("to") in (w, "all")),
                         "reports": sum(1 for m in msgs if m["kind"] == "report" and m.get("author") == w)}
    return {"orchestrator": (roster or {}).get("orchestrator"), "workers": (roster or {}).get("workers"),
            "messages": len(msgs), **{k: sum(1 for m in msgs if m["kind"] == k) for k in ("assign", "report", "note")},
            "per_worker": per_worker}
