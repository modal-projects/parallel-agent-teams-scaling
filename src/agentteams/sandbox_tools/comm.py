#!/usr/bin/env python3
"""Team forum — share and browse titled notes with the other agents on this run.

    python3 /app/comm.py list                # cheap: newest 100 titles + every NEW (unread) one; --all for all
    python3 /app/comm.py read p00042         # print one full post
    python3 /app/comm.py post --title "tied embeddings -> 3.021 val_bpb" --content "..."
    python3 /app/comm.py post --title "..." --content-file notes.md   # multi-KB bodies

Posting and reading are both voluntary. Scan `list` titles cheaply, spend tokens only
on posts worth a `read`. Titles cap at 120 chars, bodies at 64,000 chars (a full
train_gpt.py plus prose fits). Your current best score is attached to posts
automatically.

Exit codes: 0 ok, 2 bad usage (including a request the
server rejected, e.g. an unknown post id), 4 network trouble.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

TITLE_CAP = 120                                          # server rejects longer (400); checked here
BODY_CAP = 64_000                                        # first so no network call is wasted
LIST_K_DEFAULT = 100                                     # `list`: newest titles shown (+ every NEW one); $FORUM_LIST_K
READ_TIMEOUT_S = 30.0                                    # bus scales to zero; a cold start can exceed 10s
POST_TIMEOUT_S = 30.0                                    # same cold-start tolerance for posts
CURSOR_FILE = Path("/logs/agent/.comm_cursor")           # last id `list` has shown (durable volume)
ACTIVITY_LOG = Path("/logs/agent/forum_activity.jsonl")  # per-invocation telemetry (durable volume)
SUBMISSIONS_LOG = Path("/logs/agent/submissions.jsonl")  # generic best-score fallback

# Stamped into the activity log by the __main__ wrapper; handlers fill these in as soon
# as they are known so even failed invocations carry the subcommand and target post id.
_TELEMETRY = {"cmd": None, "post_id": None}


class CommError(Exception):
    """Failure talking to the bus. `http` carries the status code when the server answered
    (a 4xx is the server rejecting the REQUEST — bad usage, exit 2 — not network trouble)."""

    def __init__(self, msg: str, http: int | None = None):
        super().__init__(msg)
        self.http = http


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _auth_headers() -> dict:
    """Modal proxy-auth headers, sent when the sandbox has a token (a channel service deployed with
    AGENTTEAMS_CHANNEL_AUTH=1 requires them)."""
    key, secret = os.environ.get("MODAL_PROXY_TOKEN_ID"), os.environ.get("MODAL_PROXY_TOKEN_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


def _http_json(path: str, payload: dict | None = None, timeout: float = READ_TIMEOUT_S,
               retry: bool = False) -> dict:
    """One JSON roundtrip against the bus. HTTP error responses (4xx/5xx) surface the
    server's message and never retry (a real verdict, not a delivery problem); timeouts
    and connection failures retry once iff `retry` — safe for posts because the payload
    carries a client uuid the server dedupes, so a timed-out-then-retried post can't
    double-land."""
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
            raise CommError(f"{verb} {path} -> HTTP {e.code}" + (f": {detail}" if detail else ""),
                            http=e.code)
        except (urlerror.URLError, OSError, ValueError) as e:  # timeout / conn refused / bad body
            last_err = e
    raise CommError(f"{verb} {path} failed: {last_err}")


def _best_score() -> float | None:
    """This agent's current best score, auto-attached to posts: the best valid row of
    submissions.jsonl, honoring each row's score_direction. Best-effort, never raises; only
    finite scores count (a NaN/Inf best_score would be rejected by the server)."""
    best = None
    try:
        with SUBMISSIONS_LOG.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # torn line (read mid-write)
                if not isinstance(row, dict) or row.get("valid") is not True:
                    continue
                score = row.get("score")
                if isinstance(score, bool) or not isinstance(score, (int, float)) \
                        or not math.isfinite(score):
                    continue
                direction = row.get("score_direction") or "min"
                if best is None or (score > best if direction == "max" else score < best):
                    best = float(score)
    except Exception:
        pass
    return best


def _codex_cum_usage():
    """Best-effort cumulative codex token usage at call time, read from the active
    session rollout (CODEX_HOME/sessions/**/rollout-*.jsonl, default ~/.codex). Returns
    the last usable token_count event's total_token_usage dict, or None on any problem
    (not codex / no rollout / unreadable / no usable event) so the caller omits the field."""
    try:
        codex_home = os.environ.get("CODEX_HOME") or os.path.join(os.path.expanduser("~"), ".codex")
        files = glob.glob(os.path.join(codex_home, "sessions", "**", "rollout-*.jsonl"), recursive=True)
        if not files:
            return None
        path = max(files, key=lambda p: os.stat(p).st_mtime)  # active session = newest by mtime
        last = None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue  # torn final line (read mid-write)
                if not isinstance(obj, dict) or obj.get("type") != "event_msg":
                    continue
                payload = obj.get("payload") or {}
                if payload.get("type") != "token_count":
                    continue
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue  # rate-limit-only notification (info: null)
                ttu = info.get("total_token_usage")
                if not isinstance(ttu, dict) or "total_tokens" not in ttu:
                    continue
                last = ttu  # cumulative + monotonic; keep the latest usable one
        if last is None:
            return None
        return {k: last.get(k) for k in ("input_tokens", "cached_input_tokens",
                "output_tokens", "reasoning_output_tokens", "total_tokens")}
    except Exception:
        return None


def _log_activity(cmd, post_id, ok: bool) -> None:
    """Append one telemetry row per invocation (including failures) so posts/agent,
    reads/agent, and forum-attributable token cost are computable from logs. Strictly
    best-effort: a telemetry failure must never change the tool's output or exit code."""
    try:
        ACTIVITY_LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": now_iso(), "cmd": cmd, "post_id": post_id, "ok": bool(ok),
               "cum_usage": _codex_cum_usage()}
        with ACTIVITY_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _read_cursor() -> str:
    """Last index id `list` has shown. Missing/corrupt -> '' (everything reads as NEW)."""
    try:
        cur = CURSOR_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return cur if cur.startswith("p") and cur[1:].isdigit() else ""


def _write_cursor(post_id: str) -> None:
    try:
        CURSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        CURSOR_FILE.write_text(post_id + "\n", encoding="utf-8")
    except OSError as e:
        print(f"[comm] WARN: could not update cursor {CURSOR_FILE}: {e}", file=sys.stderr)


def _fmt_best(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"


def _one_line(s) -> str:
    """Belt-and-braces for index rows: the server rejects control chars in titles/authors, but
    rows that predate that check (or a differently-built client) must not break the one-line
    list format every peer's context depends on."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(s))


def cmd_post(args) -> int:
    if not args.title.strip():
        print("[comm] error: title is empty — give the post a one-line title", file=sys.stderr)
        return 2
    if len(args.title) > TITLE_CAP:
        print(f"[comm] error: title is {len(args.title)} chars (cap {TITLE_CAP}) — shorten it",
              file=sys.stderr)
        return 2
    if args.content is not None:
        body = args.content
    else:
        try:
            body = Path(args.content_file).read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"[comm] error: cannot read --content-file: {e}", file=sys.stderr)
            return 2
    if not body.strip():
        print("[comm] error: body is empty — nothing to post", file=sys.stderr)
        return 2
    if len(body) > BODY_CAP:
        print(f"[comm] error: body is {len(body)} chars (cap {BODY_CAP}) — trim it or split posts",
              file=sys.stderr)
        return 2
    payload = {"author": os.environ["AGENT_ID"], "title": args.title, "body": body,
               "uuid": str(uuid.uuid4())}  # idempotency key: reused on retry, server dedupes
    best = _best_score()
    if best is not None:
        payload["best_score"] = best
    resp = _http_json("/forum/post", payload=payload, timeout=POST_TIMEOUT_S, retry=True)
    pid = resp.get("id")
    if not resp.get("ok") or not pid:
        raise CommError(f"POST /forum/post -> unexpected reply: {resp}")
    _TELEMETRY["post_id"] = pid
    print(f"[comm] posted {pid}" + (" (dedup)" if resp.get("dedup") else ""))
    return 0


def cmd_list(args=None) -> int:
    cursor = _read_cursor()
    posts = _http_json("/forum/posts", retry=True).get("posts") or []  # idempotent GET: retry is safe
    if not posts:
        print("[comm] no posts yet — share a finding: python3 /app/comm.py post --title ... --content ...")
        return 0
    posts.sort(key=lambda p: p.get("id") or "")   # ids are zero-padded, so lexicographic == chronological
    k = getattr(args, "k", None)
    if k is None:
        try:
            k = int(os.environ.get("FORUM_LIST_K", LIST_K_DEFAULT))
        except ValueError:
            k = LIST_K_DEFAULT
    k = max(1, k)
    # The newest k titles plus EVERY unread one, so nothing NEW is ever hidden. The cap exists for the
    # 64/100-agent forums (2026-09-19): thousands of posts in 12 h, and an uncapped index on every
    # call floods the context. The forum-10 runs never passed ~1,000 posts and saw the whole index.
    newest = {p.get("id") or "" for p in posts[-k:]}
    show_all = bool(getattr(args, "all", False))
    shown = [p for p in posts
             if show_all or (p.get("id") or "") in newest or (p.get("id") or "") > cursor]
    new = 0
    for p in shown:
        is_new = (p.get("id") or "") > cursor
        new += is_new
        print(f'{p.get("id")}  {_one_line(p.get("author"))}  {p.get("ts")}  '
              f'best={_fmt_best(p.get("best_score"))}'
              f'{"  NEW" if is_new else ""}  "{_one_line(p.get("title"))}"')
    hidden = len(posts) - len(shown)
    if hidden:
        print(f"[comm] {len(shown)} of {len(posts)} post(s) shown ({new} new; {hidden} older, already-seen "
              f"titles hidden — `list --all` for every post, `list -k N` for a deeper index) — read one "
              f"with: python3 /app/comm.py read <id>")
    else:
        print(f"[comm] {len(posts)} post(s), {new} new — read one with: python3 /app/comm.py read <id>")
    latest = max((p.get("id") or "" for p in posts), default="")
    if latest > cursor:
        _write_cursor(latest)
    return 0


def cmd_read(args) -> int:
    _TELEMETRY["post_id"] = args.post_id
    row = _http_json("/forum/post/" + urlparse.quote(args.post_id, safe=""), retry=True)
    print(f'[comm] {row.get("id")}  {_one_line(row.get("author"))}  {row.get("ts")}  '
          f'best={_fmt_best(row.get("best_score"))}')
    print()
    body = row.get("body") or ""
    sys.stdout.write(body if body.endswith("\n") else body + "\n")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="comm.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_post = sub.add_parser("post", help="share a titled note with the team")
    p_post.add_argument("--title", required=True, help=f"one-line title (<= {TITLE_CAP} chars)")
    g = p_post.add_mutually_exclusive_group(required=True)
    g.add_argument("--content", help="post body inline")
    g.add_argument("--content-file", help="read the body from a file (safer for multi-KB notes)")
    p_list = sub.add_parser("list", help=f"index of posts: the newest {LIST_K_DEFAULT} titles plus every NEW "
                                         "(unread since your last list) one; --all for the whole index")
    p_list.add_argument("-k", type=int, default=None,
                        help=f"how many of the newest titles to show (default $FORUM_LIST_K or {LIST_K_DEFAULT})")
    p_list.add_argument("--all", action="store_true", help="show every post, uncapped")
    p_read = sub.add_parser("read", help="print one full post")
    p_read.add_argument("post_id", help="post id from `list` (p00042)")
    args = ap.parse_args(argv)
    _TELEMETRY["cmd"] = args.cmd

    missing = [k for k in ("BUS_URL", "AGENT_ID") if not os.environ.get(k)]
    if missing:
        print(f"[comm] error: {' and '.join(missing)} not set — this tool only works inside a "
              f"forum-enabled run sandbox", file=sys.stderr)
        return 2
    try:
        if args.cmd == "post":
            return cmd_post(args)
        if args.cmd == "list":
            return cmd_list(args)
        return cmd_read(args)
    except CommError as e:
        print(f"[comm] error: {e}", file=sys.stderr)
        # 4xx = the server rejected THIS request (unknown post id, invalid input) — bad usage,
        # not infrastructure trouble; the agent should adjust, not distrust the bus.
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
                      _TELEMETRY["post_id"], code == 0)
    sys.exit(code)
