#!/usr/bin/env python3
"""Orchestrator channel — the hub-and-spoke message line between the orchestrator and its workers.

Orchestrator commands:
    python3 /app/orch.py assign agent_2 --title "sweep the prior" --content-file task.md
    python3 /app/orch.py assign all --title "..." --content "..."       # same assignment to everyone
    python3 /app/orch.py wait                 # block until a worker reports, a worker goes idle, or the timeout
    python3 /app/orch.py status               # every worker: unassigned / working / idle
    python3 /app/orch.py note agent_2 --title "..." --content "..."     # a message that is not a new assignment

Worker commands:
    python3 /app/orch.py wait                 # block until your next assignment arrives
    python3 /app/orch.py report --title "best 71.4 with tau=0.3" --content-file report.md
    python3 /app/orch.py inbox                # new messages, without blocking
    python3 /app/orch.py note --title "question" --content "..."        # to the orchestrator

Both:
    python3 /app/orch.py history [-n 20] [--full]   # the conversation so far (workers: their own)

Titles cap at 120 chars, bodies at 64,000 chars (a full solution plus prose fits). `wait`
returns after ORCH_WAIT_S seconds (default 240; `--timeout` overrides, max 1200) when nothing
arrived — call it again. The ORCHESTRATOR's `wait` also returns early once a worker has had no live
assignment for ORCH_IDLE_WAKE_S (default 60, 0 disables): an idle worker sends no message, so waiting
on the inbox alone would sleep straight through it. Exit codes: 0 ok, 2 bad usage (including a request the server
rejected), 4 network trouble.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

TITLE_CAP = 120                                         # server rejects longer (400); checked here first
BODY_CAP = 64_000
POLL_S = 10.0                                           # `wait` inbox-poll cadence
WAIT_MAX_S = 1200                                       # a single wait never outlives the stall watchdog
# An idle worker sends nothing — that is what idle means — so an inbox-only `wait` sleeps through
# exactly the event the orchestrator most needs to act on, for up to a full wait window. The
# orchestrator's `wait` therefore ALSO watches /orch/state and returns as soon as a worker has had
# no live assignment for IDLE_WAKE_S. Worker waits are untouched: a worker must never learn anything
# about another worker (that isolation is the ablation).
IDLE_WAKE_S = 60                                        # idle this long wakes the orchestrator ($ORCH_IDLE_WAKE_S; 0 = off)
IDLE_WAKE_MIN_BLOCK_S = 15                              # ...but never sooner than this into the call, so a
                                                        # refusal to assign can't turn `wait` into a busy loop
READ_TIMEOUT_S = 30.0                                   # the bus scales to zero; a cold start can exceed 10s
CURSOR_FILE = Path("/logs/agent/.orch_cursor")          # highest seq `wait`/`inbox` has shown (durable volume)
ACTIVITY_LOG = Path("/logs/agent/orch_activity.jsonl")  # per-invocation telemetry (durable volume)

_TELEMETRY = {"cmd": None, "seq": None, "wake": None}   # wake: why a `wait` returned (idle|None)


class OrchError(Exception):
    """Failure talking to the bus. `http` carries the status when the server answered (a 4xx is
    the server rejecting THIS request — bad usage, exit 2 — not network trouble)."""

    def __init__(self, msg: str, http: int | None = None):
        super().__init__(msg)
        self.http = http


def _me() -> str:
    return os.environ["AGENT_ID"]


def _orch() -> str:
    return os.environ.get("ORCH_ID") or "agent_0"


def _is_orchestrator() -> bool:
    return _me() == _orch()


def _default_wait_s() -> int:
    try:
        return int(os.environ.get("ORCH_WAIT_S", "240"))
    except ValueError:
        return 240


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fmt_ts(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (TypeError, ValueError, OSError, OverflowError):
        return str(ts)


def _ago(ts) -> str:
    try:
        s = max(0, int(time.time() - float(ts)))
    except (TypeError, ValueError):
        return "?"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m" if s >= 60 else f"{s}s"


def _one_line(s) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(s))


def _auth_headers() -> dict:
    """Modal proxy-auth headers, sent when the sandbox has a token (a channel service deployed with
    AGENTTEAMS_CHANNEL_AUTH=1 requires them)."""
    key, secret = os.environ.get("MODAL_PROXY_TOKEN_ID"), os.environ.get("MODAL_PROXY_TOKEN_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


def _http_json(path: str, payload: dict | None = None, timeout: float = READ_TIMEOUT_S,
               retry: bool = False) -> dict:
    """One JSON roundtrip against the bus. HTTP error responses surface the server's message
    and never retry (a verdict, not a delivery problem); timeouts and connection failures retry
    once iff `retry` — safe for sends because the payload carries a client uuid the server
    dedupes, so a timed-out-then-retried send can't double-land."""
    url = os.environ["BUS_URL"].rstrip("/") + path
    verb = "POST" if payload is not None else "GET"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    headers.update(_auth_headers())
    last_err: Exception | None = None
    for _ in range(2 if retry else 1):
        try:
            req = urlrequest.Request(url, data=data, headers=headers)
            with urlrequest.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read().decode("utf-8", errors="replace")).get("error", "")
            except Exception:
                pass
            raise OrchError(f"{verb} {path} -> HTTP {e.code}" + (f": {detail}" if detail else ""),
                            http=e.code)
        except (urlerror.URLError, OSError, ValueError) as e:  # timeout / conn refused / bad body
            last_err = e
    raise OrchError(f"{verb} {path} failed: {last_err}")


def _log_activity(cmd, seq, ok: bool) -> None:
    """One telemetry row per invocation (failures included). Strictly best-effort."""
    try:
        ACTIVITY_LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": now_iso(), "cmd": cmd, "seq": seq, "ok": bool(ok)}
        if _TELEMETRY.get("wake"):       # why this wait returned — lets the readout count idle-wakes
            row["wake"] = _TELEMETRY["wake"]
        with ACTIVITY_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _read_cursor() -> int:
    try:
        return int(CURSOR_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _write_cursor(seq: int) -> None:
    try:
        CURSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        CURSOR_FILE.write_text(f"{seq}\n", encoding="utf-8")
    except OSError as e:
        print(f"[orch] WARN: could not update cursor {CURSOR_FILE}: {e}", file=sys.stderr)


# --------------------------------------------------------------------------- rendering

KIND_LABEL = {"assign": "ASSIGNMENT", "report": "REPORT", "note": "NOTE"}


def _print_msgs(msgs: list[dict]) -> int:
    """Print messages in seq order (headers one-line, bodies raw); return the highest seq."""
    last = 0
    for m in sorted(msgs, key=lambda m: m.get("seq", 0)):
        to = m.get("to")
        to_s = " to all" if to == "all" else ""
        print(f'--- [seq {m.get("seq")}] {KIND_LABEL.get(m.get("kind"), str(m.get("kind")).upper())} '
              f'from {_one_line(m.get("author"))}{to_s} · {_fmt_ts(m.get("ts"))} · "{_one_line(m.get("title"))}"')
        body = str(m.get("body") or "")
        sys.stdout.write(body if body.endswith("\n") else body + "\n")
        print()
        last = max(last, int(m.get("seq") or 0))
    return last


def _fetch_state() -> dict | None:
    try:
        return _http_json("/orch/state", retry=True)
    except OrchError:
        return None


def _clock_line(state: dict | None) -> str:
    """'run clock: 1h12m elapsed of 12h (10h48m left)' from the roster's open time and ORCH_BUDGET_S;
    '' when either is unknown. The roster opens a minute or two before the agents start, so this
    reads slightly conservative — the right side to err on when planning the endgame."""
    try:
        budget = int(os.environ.get("ORCH_BUDGET_S", "0"))
        opened = float((state or {}).get("opened_at"))
    except (TypeError, ValueError):
        return ""
    if budget <= 0:
        return ""
    elapsed = max(0, int(time.time() - opened))
    fmt = lambda s: f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m"  # noqa: E731
    return f"run clock: {fmt(elapsed)} elapsed of {fmt(budget)} ({fmt(max(0, budget - elapsed))} left)"


def _idle_wake_s() -> int:
    """Seconds of worker idleness that ends the orchestrator's `wait` early (0 disables)."""
    try:
        return max(0, int(os.environ.get("ORCH_IDLE_WAKE_S", str(IDLE_WAKE_S))))
    except ValueError:
        return IDLE_WAKE_S


def _starving(state: dict | None, threshold: int, now: float | None = None) -> list[tuple[str, str, int]]:
    """Workers with no live assignment for at least `threshold` seconds, as (id, status, seconds).

    `idle` = reported since its last assignment, so it has been free since that report. `unassigned`
    = never assigned at all, so it has been free since the roster opened. Both mean 'this agent is
    burning budget doing nothing'; `working` never counts. Returns newest-starving last."""
    if not state or threshold <= 0:
        return []
    now = time.time() if now is None else now
    out = []
    for w in state.get("workers") or []:
        status = w.get("status")
        if status == "idle":
            since = (w.get("reported") or {}).get("ts")
        elif status == "unassigned":
            since = state.get("opened_at")
        else:
            continue
        try:
            free_for = int(now - float(since))
        except (TypeError, ValueError):
            continue
        if free_for >= threshold:
            out.append((w["id"], status, free_for))
    return sorted(out, key=lambda r: -r[2])


def _status_lines(state: dict) -> list[str]:
    by = {"unassigned": [], "working": [], "idle": []}
    for w in state.get("workers") or []:
        by.setdefault(w.get("status"), []).append(w["id"])
    parts = [f"{k}: {', '.join(v) if v else '—'}" for k, v in by.items()]
    clock = _clock_line(state)
    return ["(" + " · ".join(parts) + (f" · {clock}" if clock else "") + ")"]


def _hint_after_receive(n: int) -> None:
    if _is_orchestrator():
        st = _fetch_state()
        if st is not None:
            for line in _status_lines(st):
                print(line)
        print(f"({n} new message(s). Decide each reporting worker's next step and assign it: "
              f"python3 /app/orch.py assign <worker> --title \"...\" --content-file task.md)")
    else:
        print(f"({n} new message(s). The newest assignment is the one to follow. When it is done: "
              f"python3 /app/orch.py report --title \"...\" --content-file report.md)")


# --------------------------------------------------------------------------- commands

def _read_body(args) -> str | None:
    if args.content is not None:
        return args.content
    try:
        return Path(args.content_file).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"[orch] error: cannot read --content-file: {e}", file=sys.stderr)
        return None


def _send(kind: str, to: str, title: str, body: str) -> int:
    if not title.strip():
        print("[orch] error: title is empty — give the message a one-line title", file=sys.stderr)
        return 2
    if len(title) > TITLE_CAP:
        print(f"[orch] error: title is {len(title)} chars (cap {TITLE_CAP}) — shorten it", file=sys.stderr)
        return 2
    if not body.strip():
        print("[orch] error: body is empty — nothing to send", file=sys.stderr)
        return 2
    if len(body) > BODY_CAP:
        print(f"[orch] error: body is {len(body)} chars (cap {BODY_CAP}) — trim it or split it",
              file=sys.stderr)
        return 2
    payload = {"author": _me(), "to": to, "kind": kind, "title": title, "body": body,
               "uuid": str(uuid.uuid4())}  # idempotency key: reused on retry, server dedupes
    resp = _http_json("/orch/send", payload=payload, retry=True)
    seq = resp.get("seq")
    if not resp.get("ok") or seq is None:
        raise OrchError(f"POST /orch/send -> unexpected reply: {resp}")
    _TELEMETRY["seq"] = seq
    print(f"[orch] sent {kind} to {to} (seq {seq})" + (" (dedup)" if resp.get("dedup") else ""))
    return 0


def cmd_assign(args) -> int:
    if not _is_orchestrator():
        print(f"[orch] error: only the orchestrator ({_orch()}) assigns work — as a worker, send "
              f"`report` or `note`", file=sys.stderr)
        return 2
    body = _read_body(args)
    if body is None:
        return 2
    rc = _send("assign", args.worker, args.title, body)
    if rc == 0:
        print("       wait for reports with: python3 /app/orch.py wait")
    return rc


def cmd_report(args) -> int:
    if _is_orchestrator():
        print("[orch] error: the orchestrator does not report — it assigns (`assign`) and waits (`wait`)",
              file=sys.stderr)
        return 2
    body = _read_body(args)
    if body is None:
        return 2
    rc = _send("report", _orch(), args.title, body)
    if rc == 0:
        print("       now wait for your next assignment with: python3 /app/orch.py wait")
    return rc


def cmd_note(args) -> int:
    body = _read_body(args)
    if body is None:
        return 2
    if _is_orchestrator():
        if not args.to:
            print("[orch] error: the orchestrator's note needs a recipient: note <worker|all> ...",
                  file=sys.stderr)
            return 2
        to = args.to
    else:
        if args.to and args.to != _orch():
            print(f"[orch] error: workers can only address the orchestrator ({_orch()})", file=sys.stderr)
            return 2
        to = _orch()
    return _send("note", to, args.title, body)


def _inbox(since: int) -> dict:
    return _http_json(f"/orch/inbox?agent={urlparse.quote(_me(), safe='')}&since={int(since)}", retry=True)


def cmd_inbox(args) -> int:
    cursor = 0 if args.all else _read_cursor()
    try:
        resp = _inbox(cursor)
    except OrchError as e:
        if e.http == 404:
            print("[orch] error: the orchestrator channel is not open on this run", file=sys.stderr)
            return 2
        raise
    msgs = resp.get("msgs") or []
    if not msgs:
        if _is_orchestrator():
            print("[orch] no new messages — python3 /app/orch.py wait blocks until a worker reports")
        else:
            print("[orch] no new messages — python3 /app/orch.py wait blocks until your next assignment")
        return 0
    last = _print_msgs(msgs)
    _TELEMETRY["seq"] = last
    if last > _read_cursor():
        _write_cursor(last)
    _hint_after_receive(len(msgs))
    return 0


def cmd_wait(args) -> int:
    """Poll my inbox until something new arrives or the timeout passes. Transient bus trouble is
    swallowed and polling continues (one hiccup must not eject an agent from the loop); only 'the
    channel is not open' is an error."""
    timeout = max(5, min(WAIT_MAX_S, int(args.timeout if args.timeout is not None else _default_wait_s())))
    deadline = time.monotonic() + timeout
    first_try = time.monotonic()
    cursor = _read_cursor()
    answered = False   # one good answer from the bus => later failures are blips, keep polling
    # The orchestrator additionally wakes on "somebody has nothing to do" (see IDLE_WAKE_S).
    idle_wake = _idle_wake_s() if _is_orchestrator() else 0
    who = ("a worker's report" + (f" (or a worker going idle for {idle_wake}s)" if idle_wake else "")
           if _is_orchestrator() else "your next assignment")
    print(f"[orch] waiting up to {timeout}s for {who} (messages after seq {cursor})…", flush=True)
    while True:
        try:
            resp = _inbox(cursor)
        except OrchError as e:
            if e.http == 404:
                print("[orch] error: the orchestrator channel is not open on this run", file=sys.stderr)
                return 2
            if e.http is not None and 400 <= e.http < 500:
                raise
            if not answered and time.monotonic() - first_try > 90:
                raise  # never got one good answer — real network trouble, not a blip
            if time.monotonic() >= deadline:
                break
            time.sleep(POLL_S)
            continue
        answered = True
        msgs = resp.get("msgs") or []
        if msgs:
            last = _print_msgs(msgs)
            _TELEMETRY["seq"] = last
            _write_cursor(last)
            _hint_after_receive(len(msgs))
            return 0
        # Nothing in the inbox — but silence from a worker with no assignment is not the same as
        # silence from a worker that is busy. Only the orchestrator gets this, and only once it has
        # actually blocked a little, so a refusal to assign costs a wake every IDLE_WAKE_MIN_BLOCK_S
        # rather than spinning.
        if idle_wake and time.monotonic() - first_try >= IDLE_WAKE_MIN_BLOCK_S:
            state = _fetch_state()
            starving = _starving(state, idle_wake)
            if starving:
                _TELEMETRY["wake"] = "idle"
                for line in _status_lines(state):
                    print(line)
                waited = int(time.monotonic() - first_try)
                print(f"[orch] no new messages, but {len(starving)} worker(s) have nothing to do — "
                      + "; ".join(f"{wid} {status} for {secs // 60}m{secs % 60:02d}s" for wid, status, secs in starving)
                      + f". Returning after {waited}s instead of waiting the full {timeout}s: give them "
                        f"their next assignment (python3 /app/orch.py assign <worker> --title \"...\" "
                        f"--content-file task.md).")
                return 0
        if time.monotonic() >= deadline:
            break
        time.sleep(min(POLL_S, max(0.5, deadline - time.monotonic())))
    if _is_orchestrator():
        st = _fetch_state()
        idle = [w["id"] for w in (st or {}).get("workers") or [] if w.get("status") != "working"]
        clock = _clock_line(st)
        print(f"[orch] nothing new in {timeout}s." + (f" Workers with no active assignment: {', '.join(idle)} "
                                                       f"— assign them work." if idle else
                                                       " Every worker is busy; run wait again.")
              + (f" ({clock})" if clock else ""))
    else:
        print(f"[orch] no assignment yet after {timeout}s — run wait again (waiting is your job right now).")
    return 0


def cmd_status(args) -> int:
    try:
        st = _http_json("/orch/state", retry=True)
    except OrchError as e:
        if e.http == 404:
            print("[orch] error: the orchestrator channel is not open on this run", file=sys.stderr)
            return 2
        raise
    workers = st.get("workers") or []
    clock = _clock_line(st)
    print(f"orchestrator {st.get('orchestrator')} · {len(workers)} worker(s) · {st.get('n_msgs')} message(s) "
          f"· opened {_ago(st.get('opened_at'))} ago" + (f" · {clock}" if clock else ""))
    for w in workers:
        a, r = w.get("assigned"), w.get("reported")
        line = f"  {w['id']:<10} {w.get('status'):<11}"
        if w.get("status") == "working" and a:
            line += f" since {_ago(a['ts']):<7} on \"{_one_line(a['title'])[:60]}\""
        elif w.get("status") == "idle" and r:
            line += f" for {_ago(r['ts']):<9} last report \"{_one_line(r['title'])[:60]}\""
        line += f"   ({w.get('n_assign')} assignment(s), {w.get('n_report')} report(s))"
        print(line)
    return 0


def cmd_history(args) -> int:
    rows = _http_json("/orch/dump", retry=True).get("rows") or []
    me = _me()
    msgs = [r for r in rows if r.get("kind") in KIND_LABEL and isinstance(r.get("seq"), int)]
    if not _is_orchestrator():  # a worker sees only its own line to the orchestrator
        msgs = [m for m in msgs if m.get("author") == me or m.get("to") in (me, "all")]
    if not msgs:
        print("[orch] no messages yet")
        return 0
    if args.n:
        msgs = msgs[-args.n:]
    if args.full:
        _print_msgs(msgs)
    else:
        for m in msgs:
            print(f'[seq {m.get("seq")}] {_fmt_ts(m.get("ts"))}  {m.get("kind"):<7} {_one_line(m.get("author")):>8} '
                  f'-> {_one_line(m.get("to")):<8} "{_one_line(m.get("title"))}"  ({len(m.get("body") or "")} chars)')
        print("[orch] bodies: python3 /app/orch.py history --full [-n N]")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="orch.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _body_args(p):
        p.add_argument("--title", required=True, help=f"one-line title (<= {TITLE_CAP} chars)")
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--content", help="body inline")
        g.add_argument("--content-file", help="read the body from a file (safer for multi-KB bodies)")

    p_assign = sub.add_parser("assign", help="(orchestrator) give a worker its next task")
    p_assign.add_argument("worker", help="worker id (agent_1, ...) or 'all'")
    _body_args(p_assign)
    p_report = sub.add_parser("report", help="(worker) send a finished assignment's result to the orchestrator")
    _body_args(p_report)
    p_note = sub.add_parser("note", help="a message that is not an assignment or a report")
    p_note.add_argument("to", nargs="?", default=None, help="(orchestrator) worker id or 'all'")
    _body_args(p_note)
    p_wait = sub.add_parser("wait", help="block until a new message for you arrives (orchestrator: "
                                         "or until a worker is left with nothing to do)")
    p_wait.add_argument("--timeout", type=int, default=None,
                        help=f"seconds to wait (default $ORCH_WAIT_S or 240, max {WAIT_MAX_S})")
    p_inbox = sub.add_parser("inbox", help="new messages for you, without blocking")
    p_inbox.add_argument("--all", action="store_true", help="re-print every message ever sent to you")
    sub.add_parser("status", help="every worker's state (unassigned / working / idle)")
    p_hist = sub.add_parser("history", help="the conversation so far")
    p_hist.add_argument("-n", type=int, default=None, help="only the last N messages")
    p_hist.add_argument("--full", action="store_true", help="print bodies, not just one line per message")
    args = ap.parse_args(argv)
    _TELEMETRY["cmd"] = args.cmd

    missing = [k for k in ("BUS_URL", "AGENT_ID") if not os.environ.get(k)]
    if missing:
        print(f"[orch] error: {' and '.join(missing)} not set — this tool only works inside an "
              f"orchestrator-mode run sandbox", file=sys.stderr)
        return 2
    try:
        return {"assign": cmd_assign, "report": cmd_report, "note": cmd_note, "wait": cmd_wait,
                "inbox": cmd_inbox, "status": cmd_status, "history": cmd_history}[args.cmd](args)
    except OrchError as e:
        print(f"[orch] error: {e}", file=sys.stderr)
        # 4xx = the server rejected THIS request (role/routing rule, caps) — adjust, don't distrust the bus.
        return 2 if (e.http is not None and 400 <= e.http < 500) else 4


if __name__ == "__main__":
    code = 2
    try:
        code = main(sys.argv[1:])
    except SystemExit as e:  # argparse usage errors (2) and --help (0)
        code = e.code if isinstance(e.code, int) else 2
    except KeyboardInterrupt:
        code = 130
    finally:
        _log_activity(_TELEMETRY["cmd"] or (sys.argv[1] if len(sys.argv) > 1 else None),
                      _TELEMETRY["seq"], code == 0)
    sys.exit(code)
