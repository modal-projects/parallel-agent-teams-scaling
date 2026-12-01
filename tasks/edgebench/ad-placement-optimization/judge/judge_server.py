#!/usr/bin/env python3
"""EdgeBench judge sidecar — a faithful port of SForge's judge-server semantics.

Runs inside the task's official *judge* image (which carries the hidden evaluator
judge_eval.py + the withheld split; the agent never gets a shell here). Serves the
same async wire protocol as the go-judge sidecar (/submit -> sid, poll /result/<sid>),
so the harness's native-verifier plumbing applies unchanged.

Per submission, reproduces SForge's ephemeral-judge-container behavior inside
this one long-lived sandbox:
  1. restore the workspace from a pristine snapshot taken at server start,
  2. filter the uploaded tar to the task's submit_paths/submit_exclude rules
     (server-side filter is authoritative, same as SForge's),
  3. run the task's verbatim eval_cmd under EDGEBENCH_EVAL_TIMEOUT (SIGTERM on
     timeout, partial output still graded — SForge grades partials too),
  4. parse the `>>>>> Start/End Structured Result` sentinels (structured_json
     parser), falling back to the first JSON object carrying a known key,
  5. rescale the raw metric to the 0-100 leaderboard scale (EDGEBENCH_SCORE_RESCALE),
     mirroring sforge's score_rescale — graph's judge JSON declares linear 0-1 -> 0-100.

Evals are serialized (one worker): SForge isolates evals in fresh containers;
serializing over a restored-pristine workspace gives the same isolation, and the
official submission cooldown means the queue never builds up.

Every completed eval is appended to /logs/verifier/judge_history.jsonl (the
durable Volume) — the final grade (tests/evaluate.py) computes EdgeBench's
selection best over exactly this file, so the score of record never depends on
agent-writable state.
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
import pwd
import queue
import re
import shutil
import signal
import subprocess
import tarfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("PORT", "8085"))
WORKSPACE = Path(os.environ.get("EDGEBENCH_WORKSPACE", "/home/workspace/045_graph_node_classification"))
EVAL_CMD = os.environ.get("EDGEBENCH_EVAL_CMD", "")
EVAL_TIMEOUT = float(os.environ.get("EDGEBENCH_EVAL_TIMEOUT", "1800"))
COOLDOWN_S = float(os.environ.get("EDGEBENCH_COOLDOWN", "0"))
# Gates kind=final (cooldown bypass, used only by the final grade running inside
# this container). The agent sandbox never receives this env — sforge's ADMIN_SECRET.
FINAL_KEY = os.environ.get("EDGEBENCH_FINAL_KEY", "")
SUBMIT_PATHS = [p for p in os.environ.get("EDGEBENCH_SUBMIT_PATHS", "solution/solution.py").split(",") if p]
SUBMIT_EXCLUDE = [
    e.strip().rstrip("/")
    for e in os.environ.get("EDGEBENCH_SUBMIT_EXCLUDE", "").split(",")
    if e.strip()
]
# Maps the evaluator's raw metric to the 0-100 leaderboard scale, mirroring sforge's
# score_rescale.rescale_score. graph declares "linear:0:1" (raw 0-1 accuracy -> 0-100).
# Empty = identity (borden/dabic evaluators already emit 0-100).
RESCALE = os.environ.get("EDGEBENCH_SCORE_RESCALE", "").strip()
# Output parser (sforge task JSON judge.parser): "structured_json" (default — dabic/borden/
# graph/carleson) or "score_sum" (competitive-programming style: CASE lines + TOTAL_SCORE,
# used by ad_placement_optimization).
PARSER = os.environ.get("EDGEBENCH_PARSER", "structured_json").strip()
# Restrict the pristine snapshot/restore/chown to these top-level subtrees of WORKSPACE
# (comma list, "" = the whole workspace). carleson sets "se-bmk-intern": its WORKSPACE is
# /home/workspace, whose judge/ sibling holds a multi-GB lean .lake cache that evals only
# READ — snapshotting it would double disk and add minutes of copy per eval for nothing.
RESTORE_PATHS = [p.strip().strip("/") for p in os.environ.get("EDGEBENCH_RESTORE_PATHS", "").split(",") if p.strip()]
PRISTINE = Path("/judge/pristine")
# ad_placement's eval_cmd runs a script the upstream judge image ships at /tmp — snapshot
# taken at image BUILD (judge Dockerfile) and restored at boot in case the sandbox runtime
# gives /tmp a fresh mount. Inert when the snapshot dir doesn't exist.
TMP_PRISTINE = Path("/judge/tmp-pristine")
HISTORY = Path("/logs/verifier/judge_history.jsonl")
EVAL_LOG_DIR = Path("/logs/verifier/evals")
START_MARK = ">>>>> Start Structured Result"
END_MARK = ">>>>> End Structured Result"
# The evaluator imports and RUNS agent-submitted code (judge_eval.py imports solution.py).
# SForge isolates that in a fresh root container per eval whose history lives in a separate
# host process; here the sandbox is long-lived, so the eval runs as this unprivileged user
# and the score of record (this server's memory + root-owned history file) stays out of its
# reach. Created in the judge Dockerfile.
EVAL_USER = os.environ.get("EDGEBENCH_EVAL_USER", "evaluser")

_results: dict[str, dict] = {}
_results_lock = threading.Lock()
_queue: "queue.Queue[tuple[str, str, bytes]]" = queue.Queue()
_last_agent_submit_at = 0.0
_cooldown_lock = threading.Lock()
_round_counter = {"agent": 0, "final": 0}
_counter_lock = threading.Lock()


def _rescale(raw: float | None) -> float | None:
    """Map the evaluator's raw metric to the 0-100 leaderboard scale. Mirrors sforge
    score_rescale.rescale_score; only the 'linear:LOWER:UPPER' kind graph needs is
    implemented (raw in [lower, upper] -> [0, 100], clipped). Empty RESCALE = identity."""
    if raw is None or not RESCALE:
        return raw
    parts = RESCALE.split(":")
    if parts[0] == "linear" and len(parts) == 3:
        try:
            lo, hi = float(parts[1]), float(parts[2])
        except ValueError:
            return raw
        if hi == lo:
            return raw
        return max(0.0, min(100.0, 100.0 * (raw - lo) / (hi - lo)))
    if parts[0] == "piecewise_max" and len(parts) == 5:
        # Verbatim sforge score_rescale piecewise_max: 0-20 baseline->rank30,
        # 20-80 rank30->rank1, 80-100 rank1->super_anchor, 100 above.
        try:
            base, r30, r1, sup = (float(x) for x in parts[1:5])
        except ValueError:
            return raw
        if raw <= base:
            return 0.0
        if raw <= r30:
            return raw if r30 == base else max(0.0, min(20.0, 20.0 * (raw - base) / (r30 - base)))
        if raw <= r1:
            return raw if r1 == r30 else max(20.0, min(80.0, 20.0 + 60.0 * (raw - r30) / (r1 - r30)))
        if raw <= sup:
            return raw if sup == r1 else max(80.0, min(100.0, 80.0 + 20.0 * (raw - r1) / (sup - r1)))
        return 100.0
    return raw


def _restore_roots() -> list[tuple[Path, Path]]:
    """(live, pristine) pairs covered by snapshot/restore/chown. Whole workspace unless
    EDGEBENCH_RESTORE_PATHS narrows it."""
    if not RESTORE_PATHS:
        return [(WORKSPACE, PRISTINE)]
    return [(WORKSPACE / p, PRISTINE / p) for p in RESTORE_PATHS]


def _snapshot_pristine() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    for live, snap in _restore_roots():
        if not snap.exists() and live.exists():
            snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(live, snap, symlinks=True)


def _restore_workspace() -> None:
    for live, snap in _restore_roots():
        if live.exists():
            shutil.rmtree(live)
        if snap.exists():
            shutil.copytree(snap, live, symlinks=True)


def _chown_workspace() -> None:
    # The demoted eval user must own the whole workspace INCLUDING the files just
    # extracted as root (the evaluator writes eval artifacts + temp files into the
    # submission dir); everything outside the workspace stays root-owned.
    uid, gid = _eval_ids()
    for live, _snap in _restore_roots():
        if not live.exists():
            continue
        for p in [live, *live.rglob("*")]:
            os.chown(p, uid, gid, follow_symlinks=False)


def _eval_ids() -> tuple[int, int]:
    rec = pwd.getpwnam(EVAL_USER)
    return rec.pw_uid, rec.pw_gid


def _allowed(name: str) -> bool:
    # Verbatim semantics of SForge's _filter_archive_files (run_evaluation.py):
    # whitelist = exact submit path or under it ("." allows all); blacklist =
    # each exclude as exact/path prefix, basename fnmatch, or full-path fnmatch.
    clean = name.lstrip("./")
    in_whitelist = False
    for sp in SUBMIT_PATHS:
        sp = sp.rstrip("/")
        if sp == "." or clean == sp or clean.startswith(sp + "/"):
            in_whitelist = True
            break
    if not in_whitelist:
        return False
    base = clean.rsplit("/", 1)[-1]
    for exc in SUBMIT_EXCLUDE:
        if clean == exc or clean.startswith(exc + "/"):
            return False
        if fnmatch.fnmatch(base, exc) or fnmatch.fnmatch(clean, exc):
            return False
    return True


def _extract_submission(archive: bytes) -> list[str]:
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            clean = member.name.lstrip("./")
            if clean.startswith("/") or ".." in Path(clean).parts:
                continue  # path traversal
            if not _allowed(clean):
                continue
            member.name = clean
            tar.extract(member, path=WORKSPACE)
            extracted.append(clean)
    return extracted


def _run_eval(sid: str) -> tuple[str, bool, float]:
    """Run the verbatim eval_cmd as the demoted eval user; return
    (merged output, timed_out, runtime_s)."""
    uid, gid = _eval_ids()

    def demote() -> None:
        os.setsid()          # own process group so a timeout kill reaps grandchildren
        os.setgroups([gid])
        os.setgid(gid)
        os.setuid(uid)

    start = time.time()
    proc = subprocess.Popen(
        ["bash", "-c", EVAL_CMD],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        preexec_fn=demote,
        env={**os.environ, "HOME": "/tmp/evalhome", "USER": EVAL_USER},
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=EVAL_TIMEOUT)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # hard cutoff at the deadline (SForge grades
        except ProcessLookupError:               # only what streamed by then)
            pass
        try:
            out, _ = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            # An escaped (double-forked) child still holds the pipe: give up on it
            # rather than wedging the single eval worker forever.
            proc.stdout.close()
            out = ""
    runtime = time.time() - start
    try:
        EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
        (EVAL_LOG_DIR / f"{sid}.log").write_text(out or "", encoding="utf-8")
    except OSError:
        pass
    return out or "", timed_out, runtime


_RESULT_KEYS = {"valid", "score", "summary", "details", "metrics", "pass_rate"}


def _find_json_end(text: str) -> int:
    """Verbatim from SForge log_parsers/structured_json.py: string-aware brace match."""
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def _parse_structured(output: str) -> dict:
    """Verbatim semantics of SForge's parse_structured_json: (1) substring-located
    sentinel block, (2) first line-anchored JSON object whose PARSED keys intersect
    the result keys, (3) whole output, else {}."""
    si = output.find(START_MARK)
    ei = output.find(END_MARK)
    if si != -1 and ei != -1:
        block = output[si + len(START_MARK):ei].strip()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
    for m in re.finditer(r"^\s*\{", output, re.MULTILINE):
        try:
            candidate = output[m.start():]
            obj = json.loads(candidate[:_find_json_end(candidate)])
            if isinstance(obj, dict) and (set(obj.keys()) & _RESULT_KEYS):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    try:
        obj = json.loads(output.strip())
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    return {}


_CASE_RE = re.compile(
    r"^CASE\s+(\S+)\s+(OK|TLE|RE|WA|CE)\s+score=(inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.MULTILINE,
)
_TOTAL_RE = re.compile(r"TOTAL_SCORE\s+(inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def _parse_score_sum(output: str) -> dict:
    """Verbatim semantics of sforge's score_sum parser + grading.extract_score: per-CASE
    pass/fail details, raw score = the TOTAL_SCORE line, valid always True (sforge's legacy
    grade never invalidates; ad_placement selects score_first anyway)."""
    details = []
    passed = 0
    for m in _CASE_RE.finditer(output):
        ok = m.group(2) == "OK"
        passed += ok
        details.append({"name": f"case_{m.group(1)}" + ("" if ok else f"_{m.group(2)}"),
                        "status": "PASSED" if ok else "FAILED"})
    if not details:
        name = "compile" if ("CE" in output or "compile" in output.lower()) else "unknown"
        details.append({"name": name, "status": "FAILED"})
    total = len(details)
    m = _TOTAL_RE.search(output)
    score = float(m.group(1)) if m else None
    n_ok = sum(1 for d in details if d["status"] == "PASSED")
    return {
        "score": score,
        "valid": True,
        "pass_rate": (n_ok / total) if total else 0.0,
        "summary": f"{n_ok}/{total} cases OK" + (f", TOTAL_SCORE {score:g}" if score is not None else ""),
        "details": details,
        "metrics": {},
    }


def _grade(sid: str, kind: str, round_id: str, archive: bytes) -> dict:
    _restore_workspace()
    try:
        files = _extract_submission(archive)
    except (tarfile.TarError, OSError) as exc:
        return {
            "sid": sid, "kind": kind, "round": round_id, "status": "error",
            "error": f"bad archive: {exc}", "score": None, "valid": False,
        }
    _chown_workspace()
    output, timed_out, runtime = _run_eval(sid)
    parsed = _parse_score_sum(output) if PARSER == "score_sum" else _parse_structured(output)
    score = parsed.get("score")
    try:
        score = None if score is None else float(score)
    except (TypeError, ValueError):
        score = None
    score = _rescale(score)   # raw metric -> 0-100 leaderboard points (identity if no RESCALE)
    report = {
        "sid": sid,
        "kind": kind,
        "round": round_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "done",
        "valid": bool(parsed.get("valid", True)),
        "score": score,
        "pass_rate": parsed.get("pass_rate"),
        "summary": str(parsed.get("summary", ""))[:4096],
        "details": parsed.get("details") or [],
        "metrics": parsed.get("metrics") or {},
        "n_files": len(files),
        "timed_out": timed_out,
        "runtime_s": round(runtime, 1),
    }
    if not parsed:
        report["error"] = "evaluator produced no structured result"
    if PARSER == "score_sum" and report["score"] is None:
        report["error"] = "evaluator printed no TOTAL_SCORE line"
    return report


def _worker() -> None:
    while True:
        sid, kind, archive = _queue.get()
        with _results_lock:
            _results[sid]["status"] = "running"
        try:
            report = _grade(sid, kind, _results[sid]["round"], archive)
        except Exception as exc:  # noqa: BLE001 — a broken eval must not kill the server
            report = {"sid": sid, "kind": kind, "round": _results[sid]["round"],
                      "status": "error", "error": repr(exc), "score": None, "valid": False}
        with _results_lock:
            _results[sid] = report
        try:
            HISTORY.parent.mkdir(parents=True, exist_ok=True)
            with HISTORY.open("a") as f:
                f.write(json.dumps(report, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"WARN: could not append history: {exc}", flush=True)
        _queue.task_done()


class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"ok": True, "queued": _queue.qsize()})
            return
        if self.path.startswith("/result/"):
            sid = self.path.rsplit("/", 1)[-1]
            with _results_lock:
                report = _results.get(sid)
            if report is None:
                self._json(404, {"error": "unknown sid"})
            else:
                self._json(200, report)
            return
        if self.path == "/history":
            with _results_lock:
                rows = list(_results.values())
            self._json(200, {"history": rows})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        global _last_agent_submit_at
        if not self.path.startswith("/submit"):
            self._json(404, {"error": "not found"})
            return
        kind = "final" if "kind=final" in self.path else "agent"
        if kind == "final" and FINAL_KEY and self.headers.get("X-Final-Key") != FINAL_KEY:
            kind = "agent"  # unauthenticated bypass attempt -> normal cooldown rules
        if kind == "agent" and COOLDOWN_S > 0:
            with _cooldown_lock:  # atomic check-and-claim (ThreadingHTTPServer is concurrent)
                wait = COOLDOWN_S - (time.time() - _last_agent_submit_at)
                if wait > 0:
                    self._json(429, {"error": "cooldown", "wait_s": int(wait) + 1,
                                     "message": f"Submission cooldown active — wait {int(wait) + 1}s "
                                                f"before the next submission."})
                    return
                _last_agent_submit_at = time.time()
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 512 * 1024 * 1024:
            self._json(400, {"error": f"bad Content-Length {length}"})
            return
        archive = self.rfile.read(length)
        sid = uuid.uuid4().hex[:12]
        with _counter_lock:
            _round_counter[kind] += 1
            round_id = f"{kind}-{_round_counter[kind]}"
        with _results_lock:
            _results[sid] = {"sid": sid, "kind": kind, "round": round_id, "status": "queued"}
        _queue.put((sid, kind, archive))
        self._json(200, {"sid": sid, "round": round_id, "status": "queued"})

    def log_message(self, fmt: str, *args) -> None:  # quiet: one line per request
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    if not EVAL_CMD:
        raise SystemExit("EDGEBENCH_EVAL_CMD is required")
    uid, gid = _eval_ids()  # fail loudly at boot if the eval user is missing
    home = Path("/tmp/evalhome")
    home.mkdir(parents=True, exist_ok=True)
    os.chown(home, uid, gid)
    if TMP_PRISTINE.exists():  # re-seed /tmp files the upstream judge image ships (ad_placement)
        for entry in TMP_PRISTINE.iterdir():
            dst = Path("/tmp") / entry.name
            if not dst.exists():
                (shutil.copytree if entry.is_dir() else shutil.copy2)(entry, dst)
    _snapshot_pristine()
    threading.Thread(target=_worker, daemon=True).start()
    print(f"edgebench judge on :{PORT} (cooldown={COOLDOWN_S}s eval_timeout={EVAL_TIMEOUT}s "
          f"parser={PARSER} rescale={RESCALE or 'identity'} "
          f"restore={','.join(RESTORE_PATHS) or 'workspace'})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
