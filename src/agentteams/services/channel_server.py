"""The channel service: the forum and the orchestrator channel, over HTTP.

One service serves every team of every run. Each team gets its own namespace, the first path segment
(`/<namespace>/forum/...`), which the harness salts so it cannot be guessed from run or task names.
State is one append-only JSONL file per namespace and channel under DATA_DIR:

  <namespace>/forum.jsonl   {id p00042, ts, author, title, body, uuid, best_score}
  <namespace>/orch.jsonl    {kind open, orchestrator, workers} then {kind assign|report|note, seq, ...}

Routes (the sandbox tools in sandbox_tools/ are the clients):

  GET  /<ns>/health
  POST /<ns>/forum/post          {author, title, body, uuid, best_score?}
  GET  /<ns>/forum/posts?since=  title index (never bodies)
  GET  /<ns>/forum/post/<id>     one full post
  GET  /<ns>/forum/dump          every row (the host's mirror)
  POST /<ns>/orch/open           {orchestrator, workers}   (the harness, before any sandbox starts)
  POST /<ns>/orch/send           {author, to, kind, title, body, uuid}
  GET  /<ns>/orch/inbox?agent=&since=
  GET  /<ns>/orch/state
  GET  /<ns>/orch/dump

Run it anywhere with one worker process (the routes serialize on one event loop; more workers would
race on id assignment):

    AGENTTEAMS_CHANNEL_DATA=/var/lib/agentteams uvicorn agentteams.services.channel_server:app --workers 1

backends/modal_services.py deploys the same app on Modal with a Volume for DATA_DIR.

Concurrency invariants: every route is `async def`, so requests serialize on the single event loop
(sync handlers would go to a thread pool and race on id assignment or tear 64 KB line writes). Write
paths have NO await between reading rows and completing the append. Durability is a separate,
optional hook (`build_app(commit=...)`): writes only mark the state dirty, and one background task
calls `commit` at most once per COMMIT_INTERVAL_S.
"""

import asyncio
import contextlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

# NOTE: deliberately no `from __future__ import annotations` — it stringifies the FastAPI route
# annotations (e.g. `request: Request`), which breaks FastAPI's dependency injection.

DATA_DIR = Path(os.environ.get("AGENTTEAMS_CHANNEL_DATA") or "./channel-data")
FORUM_TITLE_CAP = 120     # reject, never truncate — a clipped title silently misleads the index
FORUM_BODY_CAP = 64_000   # a full solution file plus prose
ORCH_TITLE_CAP = 120      # orchestrator-channel message titles: one-line, echoed in status tables
ORCH_BODY_CAP = 64_000    # bodies carry a full solution + prose (forum parity)
ORCH_KINDS = ("assign", "report", "note")
COMMIT_INTERVAL_S = 1.0

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_dirty = False  # something was written since the last commit


def _commit_soon() -> None:
    """Every write path ends here. A plain flag the committer polls, so it is safe from any thread
    and with no loop running (the unit tests drive the _core functions without the ASGI stack)."""
    global _dirty
    _dirty = True


# --------------------------------------------------------------------------- storage helpers

def _ns_dir(ns: str) -> Path:
    """The namespace's directory. `ns` is path-sanitized so it can't escape the data root."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", ns) or "default"
    d = DATA_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rows_tolerant(path: Path) -> list[dict]:
    """Every decodable row: one torn 64 KB line (a crash mid-write) must not poison every later read."""
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def _append_row(path: Path, row: dict) -> None:
    """Append one row. A crash can leave a torn trailing line with no newline; appending straight onto
    it would glue this row into the fragment, so start a fresh line first."""
    needs_nl = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_nl = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(("\n" if needs_nl else "") + json.dumps(row) + "\n")
    _commit_soon()


# --------------------------------------------------------------------------- forum

def _forum_path(ns: str) -> Path:
    return _ns_dir(ns) / "forum.jsonl"


def _forum_next_id(rows: list[dict]) -> str | None:
    """Next id from the LAST valid row's id — never len(rows), which undercounts after a skipped torn
    line and would mint a duplicate id. None past p99999: the %05d pad is what makes lexicographic
    compare == numeric (the `since=` cursor invariant), so the id space is a hard cap."""
    for r in reversed(rows):
        rid = r.get("id")
        if isinstance(rid, str) and rid.startswith("p") and rid[1:].isdigit():
            nxt = int(rid[1:]) + 1
            return f"p{nxt:05d}" if nxt <= 99_999 else None
    return "p00000"


def _forum_index(ns: str, since: str) -> list[dict]:
    """Index rows only — never bodies (the cheap-scan half of the list -> read split)."""
    out = []
    for r in _rows_tolerant(_forum_path(ns)):
        if since and r["id"] <= since:
            continue
        out.append({"id": r["id"], "ts": r["ts"], "author": r["author"], "title": r["title"],
                    "best_score": r.get("best_score"), "body_chars": len(r.get("body", ""))})
    return out


def _forum_post_core(ns: str, p) -> tuple[dict, int]:
    def bad(err: str):
        return {"ok": False, "error": err}, 400

    if not isinstance(p, dict):
        return bad("body must be a JSON object")
    fields = {k: p.get(k) for k in ("author", "title", "body", "uuid")}
    for name, val in fields.items():
        if not isinstance(val, str) or not val:
            return bad(f"{name} must be a non-empty string")
    # Titles and authors are re-echoed as ONE-LINE rows into every peer's stdout (comm.py list) — a
    # control char there forges index rows. Bodies stay raw: reading one is an explicit opt-in.
    for name in ("author", "title"):
        if _CTRL_RE.search(fields[name]):
            return bad(f"{name} must not contain newlines or control characters")
    if len(fields["author"]) > 64:
        return bad("author exceeds 64 chars")
    if len(fields["title"]) > FORUM_TITLE_CAP:
        return bad(f"title exceeds {FORUM_TITLE_CAP} chars")
    if len(fields["body"]) > FORUM_BODY_CAP:
        return bad(f"body exceeds {FORUM_BODY_CAP} chars")
    best_score = p.get("best_score")
    if best_score is not None:
        try:
            best_score = float(best_score)
        except (TypeError, ValueError):
            return bad("best_score must be a number")
        if not math.isfinite(best_score):
            # One stored NaN/Inf would 500 every later read (JSON rendering refuses NaN).
            return bad("best_score must be finite")
    # Sync from here to the return: read -> dedupe -> id -> write, atomically on the loop.
    path = _forum_path(ns)
    rows = _rows_tolerant(path)
    for r in rows:  # idempotency: a timed-out-then-retried post must not double-land
        if r.get("uuid") == fields["uuid"]:
            return {"ok": True, "id": r["id"], "dedup": True}, 200
    pid = _forum_next_id(rows)
    if pid is None:
        return bad("forum id space exhausted (p99999)")
    row = {"id": pid, "ts": datetime.now(timezone.utc).isoformat(), "author": fields["author"],
           "title": fields["title"], "body": fields["body"], "uuid": fields["uuid"], "best_score": best_score}
    _append_row(path, row)
    return {"ok": True, "id": pid, "dedup": False}, 200


# --------------------------------------------------------------------------- orchestrator channel
# Hub-and-spoke: the orchestrator sends assign|note to a worker (or "all"); a worker sends report|note
# to the orchestrator only. A worker's status is DERIVED, never stored: "working" iff its newest
# assignment is newer than its newest report.

def _orch_path(ns: str) -> Path:
    return _ns_dir(ns) / "orch.jsonl"


def _orch_roster(rows: list[dict]) -> dict | None:
    return next((r for r in rows if r.get("kind") == "open"), None)


def _orch_msgs(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("kind") in ORCH_KINDS and isinstance(r.get("seq"), int)]


def _orch_id_ok(a) -> bool:
    return isinstance(a, str) and 0 < len(a) <= 64 and not _CTRL_RE.search(a)


def _orch_open_core(ns: str, p) -> tuple[dict, int]:
    """Registers the roster once per namespace; a retried open is answered with the STORED roster."""
    if not isinstance(p, dict):
        return {"ok": False, "error": "body must be a JSON object"}, 400
    orch, workers = p.get("orchestrator"), p.get("workers")
    if not _orch_id_ok(orch):
        return {"ok": False, "error": "orchestrator must be an agent id (<=64 chars, no control chars)"}, 400
    if (not isinstance(workers, list) or not workers or not all(_orch_id_ok(w) for w in workers)
            or len(set(workers)) != len(workers) or orch in workers):
        return {"ok": False, "error": "workers must be a non-empty list of distinct agent ids, "
                                      "not including the orchestrator"}, 400
    existing = _orch_roster(_rows_tolerant(_orch_path(ns)))
    if existing is not None:
        return {"ok": True, "orchestrator": existing["orchestrator"], "workers": existing["workers"],
                "dedup": True}, 200
    _append_row(_orch_path(ns), {"kind": "open", "ts": time.time(), "orchestrator": orch, "workers": list(workers)})
    return {"ok": True, "orchestrator": orch, "workers": list(workers), "dedup": False}, 200


def _orch_send_core(ns: str, p) -> tuple[dict, int]:
    """Validates the message against the roster and the routing rules, dedupes on the client uuid,
    mints seq, appends."""
    def bad(err: str) -> tuple[dict, int]:
        return {"ok": False, "error": err}, 400

    if not isinstance(p, dict):
        return bad("body must be a JSON object")
    fields = {k: p.get(k) for k in ("author", "to", "kind", "title", "body", "uuid")}
    for name, val in fields.items():
        if not isinstance(val, str) or not val:
            return bad(f"{name} must be a non-empty string")
    if fields["kind"] not in ORCH_KINDS:
        return bad(f"kind must be one of {', '.join(ORCH_KINDS)}")
    if _CTRL_RE.search(fields["title"]):
        return bad("title must not contain newlines or control characters")
    if len(fields["title"]) > ORCH_TITLE_CAP:
        return bad(f"title exceeds {ORCH_TITLE_CAP} chars")
    if len(fields["body"]) > ORCH_BODY_CAP:
        return bad(f"body exceeds {ORCH_BODY_CAP} chars")
    if not _orch_id_ok(fields["author"]) or not _orch_id_ok(fields["to"]):
        return bad("author/to must be agent ids (<=64 chars, no control chars)")
    rows = _rows_tolerant(_orch_path(ns))
    roster = _orch_roster(rows)
    if roster is None:
        return bad("the orchestrator channel has not been opened on this run")
    orch, workers = roster["orchestrator"], roster["workers"]
    author, to, kind = fields["author"], fields["to"], fields["kind"]
    if author == orch:
        if kind == "report":
            return bad("the orchestrator sends assign|note, not report")
        if to != "all" and to not in workers:
            return bad(f"unknown worker {to!r} — workers: {', '.join(workers)} (or 'all')")
    elif author in workers:
        if kind == "assign":
            return bad("workers send report|note to the orchestrator, not assign")
        if to != orch:
            return bad(f"workers can only address the orchestrator ({orch})")
    else:
        return bad(f"{author!r} is not on this run's roster")
    msgs = _orch_msgs(rows)
    for r in msgs:  # idempotency: a timed-out-then-retried send must not double-land
        if r.get("uuid") == fields["uuid"]:
            return {"ok": True, "seq": r["seq"], "dedup": True}, 200
    # Next seq from the LAST valid message row (len() undercounts after a skipped torn line).
    row = {"kind": kind, "seq": (msgs[-1]["seq"] + 1) if msgs else 1, "ts": time.time(), "author": author,
           "to": to, "title": fields["title"], "body": fields["body"], "uuid": fields["uuid"]}
    _append_row(_orch_path(ns), row)
    return {"ok": True, "seq": row["seq"], "dedup": False}, 200


def _orch_inbox_core(ns: str, agent: str, since: int = 0) -> tuple[dict, int]:
    """The messages addressed to `agent` (or to all) with seq > since, never its own. 404 until the
    channel is opened (so the tool can tell 'not yet' from 'empty')."""
    rows = _rows_tolerant(_orch_path(ns))
    roster = _orch_roster(rows)
    if roster is None:
        return {"ok": False, "error": "the orchestrator channel has not been opened on this run"}, 404
    msgs = [r for r in _orch_msgs(rows)
            if r["seq"] > since and r.get("author") != agent and r.get("to") in (agent, "all")]
    return {"ok": True, "orchestrator": roster["orchestrator"], "workers": roster["workers"], "msgs": msgs}, 200


def _orch_state_core(ns: str) -> tuple[dict, int]:
    """The roster with each worker's DERIVED status: unassigned | working | idle."""
    rows = _rows_tolerant(_orch_path(ns))
    roster = _orch_roster(rows)
    if roster is None:
        return {"ok": False, "error": "the orchestrator channel has not been opened on this run"}, 404
    msgs = _orch_msgs(rows)
    out = []
    for w in roster["workers"]:
        assigned = next((m for m in reversed(msgs) if m["kind"] == "assign" and m["to"] in (w, "all")), None)
        reported = next((m for m in reversed(msgs) if m["kind"] == "report" and m["author"] == w), None)
        if assigned is None:
            status = "unassigned"
        elif reported is None or reported["seq"] < assigned["seq"]:
            status = "working"
        else:
            status = "idle"
        brief = lambda m: None if m is None else {"seq": m["seq"], "ts": m["ts"], "title": m["title"]}  # noqa: E731
        out.append({"id": w, "status": status, "assigned": brief(assigned), "reported": brief(reported),
                    "n_assign": sum(1 for m in msgs if m["kind"] == "assign" and m["to"] in (w, "all")),
                    "n_report": sum(1 for m in msgs if m["kind"] == "report" and m["author"] == w)})
    return {"ok": True, "orchestrator": roster["orchestrator"], "opened_at": roster["ts"],
            "workers": out, "n_msgs": len(msgs), "last_seq": msgs[-1]["seq"] if msgs else 0}, 200


# --------------------------------------------------------------------------- the app

def build_app(commit=None):
    """The FastAPI app. `commit` (optional, an async callable) makes writes durable: a background task
    calls it at most once per COMMIT_INTERVAL_S when something was written, and once at shutdown."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    @contextlib.asynccontextmanager
    async def lifespan(web):
        async def committer():
            global _dirty
            while True:
                await asyncio.sleep(COMMIT_INTERVAL_S)
                if not _dirty:
                    continue
                _dirty = False  # clear FIRST: a write landing mid-commit re-arms the next tick
                try:
                    await commit()
                except Exception as e:  # noqa: BLE001
                    _dirty = True
                    print(f"[channels] commit failed: {e!r} — retrying next tick", flush=True)

        task = asyncio.create_task(committer()) if commit is not None else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                try:
                    await commit()  # unconditional: the cancel may have cut a commit short
                except Exception as e:  # noqa: BLE001
                    print(f"[channels] final commit failed: {e!r}", flush=True)

    web = FastAPI(lifespan=lifespan)

    def reply(payload: dict, status: int):
        return payload if status == 200 else JSONResponse(payload, status_code=status)

    async def body(request: Request):
        try:
            return await request.json()
        except Exception:  # noqa: BLE001
            return None

    @web.get("/{ns}/health")
    async def health(ns: str):
        return {"status": "ok", "run": ns}

    @web.post("/{ns}/forum/post")
    async def forum_post(ns: str, request: Request):
        p = await body(request)
        if p is None:
            return reply({"ok": False, "error": "body must be JSON"}, 400)
        return reply(*_forum_post_core(ns, p))

    @web.get("/{ns}/forum/posts")
    async def forum_posts(ns: str, since: str = ""):
        return {"posts": _forum_index(ns, since)}   # `since` is exclusive

    @web.get("/{ns}/forum/post/{pid}")
    async def forum_read(ns: str, pid: str):
        for r in _rows_tolerant(_forum_path(ns)):
            if r.get("id") == pid:
                return r
        return reply({"ok": False, "error": "not found"}, 404)

    @web.get("/{ns}/forum/dump")
    async def forum_dump(ns: str):
        return {"posts": _rows_tolerant(_forum_path(ns))}

    @web.post("/{ns}/orch/open")
    async def orch_open(ns: str, request: Request):
        p = await body(request)
        if p is None:
            return reply({"ok": False, "error": "body must be JSON"}, 400)
        return reply(*_orch_open_core(ns, p))

    @web.post("/{ns}/orch/send")
    async def orch_send(ns: str, request: Request):
        p = await body(request)
        if p is None:
            return reply({"ok": False, "error": "body must be JSON"}, 400)
        return reply(*_orch_send_core(ns, p))

    @web.get("/{ns}/orch/inbox")
    async def orch_inbox(ns: str, agent: str = "", since: int = 0):
        return reply(*_orch_inbox_core(ns, agent, since))

    @web.get("/{ns}/orch/state")
    async def orch_state(ns: str):
        return reply(*_orch_state_core(ns))

    @web.get("/{ns}/orch/dump")
    async def orch_dump(ns: str):
        return {"rows": _rows_tolerant(_orch_path(ns))}

    return web


def __getattr__(name):
    # `uvicorn agentteams.services.channel_server:app` — built on first access so importing this module
    # (tests, the Modal deployment) does not require FastAPI.
    if name == "app":
        return build_app()
    raise AttributeError(name)
