#!/usr/bin/env python3
"""Iterative submission helper for EdgeBench tasks (SForge's `sforge-submit` port).

The agent runs this to have its deliverable evaluated by the hidden judge. Each call:

1. Writes a `started` record to /logs/agent/submissions.jsonl.
2. Tars the submit paths (with the task's official excludes) and POSTs the
   archive to the judge sidecar.
3. Polls until the judge returns done/error (evals can take a long time — the
   evaluator imports and runs your solution on a hidden split).
4. Writes a `done`/`error` record with the same submission_uuid, then prints
   the structured feedback (score, summary, per-check results) to stdout.

For graph_node_classification the submit path is a SINGLE FILE (solution/solution.py),
not a directory — build_archive / build_source_bundle handle both.

Exit code semantics:
- 0: judge returned a result (score may be low — that's still success).
- 1: submission rejected by cooldown (wait and retry).
- 2: nothing to submit (submit paths missing/empty).
- 3: judge submit request failed.
- 4: judge polling timed out (the eval still finishes server-side and counts).
- 5: unexpected runtime error.
"""
from __future__ import annotations

import fnmatch
import glob
import io
import json
import os
import shutil
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

JUDGE_URL = os.environ.get("JUDGE_URL", "http://judge:8085")
WORKSPACE = Path(os.environ.get("EDGEBENCH_WORKSPACE", "/home/workspace/045_graph_node_classification"))
SUBMIT_PATHS = [p for p in os.environ.get("EDGEBENCH_SUBMIT_PATHS", "solution/solution.py").split(",") if p]
SUBMIT_EXCLUDE = [
    e.strip().rstrip("/")
    for e in os.environ.get("EDGEBENCH_SUBMIT_EXCLUDE", "").split(",")
    if e.strip()
]
SUBMISSIONS_LOG = Path("/logs/agent/submissions.jsonl")
SNAPSHOT_DIR = Path("/logs/agent/runs")     # durable per-submission archive snapshots (peer-channel harvest key)
ARTIFACT = Path("/app/last_submission.tar.gz")  # the crossing artifact (final-grade fallback)
PEER_BOARD = Path("/app/peers/scoreboard.md")
FORUM_DIGEST = Path("/app/peers/forum_digest.md")
POLL_INTERVAL = 10.0
MAX_POLL_TIME = float(os.environ.get("SUBMIT_MAX_POLL_TIME", "7200"))


def now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def log_record(record: dict) -> None:
    SUBMISSIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUBMISSIONS_LOG.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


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
        path = max(files, key=lambda p: os.stat(p).st_mtime)
        last = None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict) or obj.get("type") != "event_msg":
                    continue
                payload = obj.get("payload") or {}
                if payload.get("type") != "token_count":
                    continue
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                ttu = info.get("total_token_usage")
                if not isinstance(ttu, dict) or "total_tokens" not in ttu:
                    continue
                last = ttu
        if last is None:
            return None
        return {k: last.get(k) for k in ("input_tokens", "cached_input_tokens",
                "output_tokens", "reasoning_output_tokens", "total_tokens")}
    except Exception:
        return None


def _print_peer_board() -> None:
    """Echo the team scoreboard / forum digest when the harness has dropped them
    under /app/peers — a no-op (and silent) for solo runs."""
    for peer_file in (PEER_BOARD, FORUM_DIGEST):
        try:
            text = peer_file.read_text(encoding="utf-8")
        except OSError:
            continue
        if text.strip():
            print("\n" + text.rstrip())


def _excluded(rel: str) -> bool:
    base = os.path.basename(rel)
    for pat in SUBMIT_EXCLUDE:
        if rel.startswith(pat + "/") or f"/{pat}/" in rel:
            return True
        if fnmatch.fnmatch(base, pat) or fnmatch.fnmatch(rel, pat):
            return True
    return False


def _iter_submit_files():
    """Yield every file under each submit path, handling BOTH a directory path
    (rglob) and a single-file path (solution/solution.py) — the latter's rglob
    would yield nothing, so we add the file directly."""
    for sub in SUBMIT_PATHS:
        root = WORKSPACE / sub.rstrip("/")
        if not root.exists():
            continue
        if root.is_file():
            yield root
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                yield p


def build_archive() -> tuple[bytes, int]:
    """Tar the submit paths (relative to the workspace) with the official excludes.
    The judge re-filters server-side either way — this just keeps uploads small."""
    buf = io.BytesIO()
    n_files = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in _iter_submit_files():
            rel = str(p.relative_to(WORKSPACE))
            if ".git/" in rel or _excluded(rel):
                continue
            tar.add(str(p), arcname=rel)
            n_files += 1
    return buf.getvalue(), n_files


# Priority order for the peer source bundle: solution.py is the graded deliverable, so it
# goes first. The peer-channel harvest reads this bundle as text and caps it at ~60 KB, so
# front-loading the solution means truncation only ever drops trailing helpers.
_BUNDLE_PRIORITY = ["solution.py"]


def _bundle_sort_key(rel: str) -> tuple[int, str]:
    base = os.path.basename(rel)
    if base in _BUNDLE_PRIORITY:
        return (_BUNDLE_PRIORITY.index(base), rel)
    # unlisted files: python before json before everything else, alphabetical within
    ext_rank = {".py": 100, ".json": 101, ".md": 102}.get(Path(rel).suffix, 200)
    return (ext_rank, rel)


def build_source_bundle() -> str:
    """A single readable text bundle of the submitted source, for a team's peer channel.
    Teammates read this (not the binary tarball) to see each other's actual code — so it is
    the durable per-submission `snapshot`. Concatenates the submitted text files with clear
    per-file headers, code first (see _BUNDLE_PRIORITY)."""
    files: list[str] = []
    for p in _iter_submit_files():
        rel = str(p.relative_to(WORKSPACE))
        if ".git/" in rel or _excluded(rel):
            continue
        if Path(rel).suffix.lower() not in (".py", ".json", ".md", ".txt", ".cfg", ".yaml", ".yml"):
            continue  # skip binaries (plots, .npy) — unreadable as text anyway
        files.append(rel)
    files.sort(key=_bundle_sort_key)
    parts: list[str] = []
    for rel in files:
        try:
            text = (WORKSPACE / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parts.append(f"===== FILE: {rel} ({len(text)} chars) =====\n{text.rstrip()}\n")
    return "\n".join(parts)


def print_report(report: dict) -> None:
    """Render the judge's structured report the way sforge-submit does — the raw
    evaluator output stays hidden; only the structured fields reach the agent."""
    print(f"[submit] round={report.get('round')} status={report.get('status')}")
    if report.get("valid") is False:
        print("[submit] Valid: no — this round does NOT count for selection")
    score = report.get("score")
    if score is not None:
        print(f"[submit] Score: {score} (0-100; best valid score across all submissions is final)")
    if report.get("summary"):
        print(f"[submit] Summary: {report['summary']}")
    metrics = report.get("metrics") or {}
    if metrics:
        print("[submit] Metrics:")
        for k, v in metrics.items():
            print(f"  - {k}: {v}")
    details = report.get("details") or []
    failed = [d for d in details if isinstance(d, dict) and d.get("status") != "PASSED"]
    if failed:
        print(f"[submit] Failed checks ({len(failed)}/{len(details)}):")
        for d in failed[:20]:
            print(f"  - {d.get('name')}: {d.get('status')} {d.get('message', '')}")
    if report.get("timed_out"):
        print("[submit] NOTE: evaluation hit its time limit; partial output was graded")
    if report.get("error"):
        print(f"[submit] error: {report['error']}")


def main() -> int:
    sub_uuid = str(uuid.uuid4())
    log_record({
        "submission_uuid": sub_uuid, "ts": now_iso(), "status": "started",
        "workspace": str(WORKSPACE), "submit_paths": SUBMIT_PATHS,
    })

    archive, n_files = build_archive()
    if n_files == 0:
        msg = f"nothing to submit: {[str(WORKSPACE / p) for p in SUBMIT_PATHS]} missing or empty"
        print(f"[submit] ERROR: {msg}", file=sys.stderr)
        log_record({"submission_uuid": sub_uuid, "ts": now_iso(), "status": "error", "error": msg})
        _print_peer_board()
        return 2

    try:
        r = requests.post(
            f"{JUDGE_URL}/submit", data=archive,
            headers={"Content-Type": "application/gzip"}, timeout=120,
        )
        if r.status_code == 429:
            info = r.json()
            print(f"[submit] COOLDOWN: {info.get('message', 'wait before resubmitting')}")
            log_record({"submission_uuid": sub_uuid, "ts": now_iso(), "status": "cooldown",
                        "wait_s": info.get("wait_s")})
            _print_peer_board()
            return 1
        r.raise_for_status()
        sid = r.json()["sid"]
        round_id = r.json().get("round", "")
    except Exception as exc:
        msg = f"Submit request failed: {exc}"
        print(f"[submit] ERROR: {msg}", file=sys.stderr)
        log_record({"submission_uuid": sub_uuid, "ts": now_iso(), "status": "error",
                    "error": msg, "cum_usage": _codex_cum_usage()})
        _print_peer_board()
        return 3

    # Keep the crossing artifact + durable snapshots in sync with what was submitted.
    # - ARTIFACT (tarball): the crossing artifact the final grade re-evaluates.
    # - runs/<uuid>.tar.gz: durable byte-exact archive (provenance / post-hoc recovery).
    # - runs/<uuid>.md (the `snapshot` field): a readable source bundle — this is what the
    #   a team's peer channel harvests and shows teammates, so it must be text, not a tarball.
    try:
        ARTIFACT.write_bytes(archive)
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        (SNAPSHOT_DIR / f"{sub_uuid}.tar.gz").write_bytes(archive)
        (SNAPSHOT_DIR / f"{sub_uuid}.md").write_text(build_source_bundle(), encoding="utf-8")
        snapshot = f"runs/{sub_uuid}.md"
    except OSError as exc:
        print(f"[submit] WARN: could not snapshot archive: {exc}", file=sys.stderr)
        snapshot = ""

    print(f"[submit] uuid={sub_uuid} sid={sid} round={round_id} files={n_files} evaluating "
          f"(this can take a while — the judge imports your solution and evaluates on a hidden split)...")

    start = time.time()
    result: dict | None = None
    while time.time() - start < MAX_POLL_TIME:
        try:
            r = requests.get(f"{JUDGE_URL}/result/{sid}", timeout=30)
            if r.status_code == 200:
                data = r.json()
                if data.get("status") in ("done", "error"):
                    result = data
                    break
        except Exception:
            pass
        time.sleep(POLL_INTERVAL)

    if result is None:
        msg = (f"Polling timed out after {MAX_POLL_TIME:.0f}s — the evaluation continues "
               f"server-side and its score will still count toward your final result.")
        print(f"[submit] WARNING: {msg}")
        log_record({"submission_uuid": sub_uuid, "ts": now_iso(), "status": "poll_timeout",
                    "sid": sid, "snapshot": snapshot, "cum_usage": _codex_cum_usage()})
        return 4

    score_raw = result.get("score")
    try:
        score = None if score_raw is None else float(score_raw)
    except (TypeError, ValueError):
        score = None
    valid = result.get("status") == "done" and result.get("valid", True) and score is not None
    log_record({
        "submission_uuid": sub_uuid,
        "ts": now_iso(),
        "status": "done" if result.get("status") == "done" else "error",
        "sid": sid,
        "round": result.get("round"),
        # `score` = the task's real metric (EdgeBench points, 0-100) — the SAME scale the
        # final grade writes to the trial row, so the dashboard trajectory and its final
        # point share one axis (0-1 here made the curve look flat).
        "score": score,
        "score_raw": score_raw,
        "score_name": "edgebench_points",
        "score_direction": "max",
        "valid": bool(valid),
        "snapshot": snapshot,
        "summary": result.get("summary", ""),
        "timed_out": result.get("timed_out", False),
        "runtime_s": result.get("runtime_s"),
        "cum_usage": _codex_cum_usage(),
    })
    print_report(result)
    _print_peer_board()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f"[submit] FATAL: {exc!r}", file=sys.stderr)
        sys.exit(5)
