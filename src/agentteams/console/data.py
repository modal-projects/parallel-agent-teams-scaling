"""Read runs for the console (`agentteams console`). Nothing here writes.

A run is a directory in a run store (stores/layout.py):

  <run>/config.json, heartbeat.json, results.jsonl, STOP
  <run>/bus/<team>/launch.json                the team's channel URL, written before any agent starts
  <run>/bus/<team>/forum/posts.jsonl          a copy of the team's forum (every 30 minutes, and once at the end)
  <run>/<team>__agent_<i>/agent_logs/agent/   a team member: submissions.jsonl, forum_activity.jsonl, agent_output.log
  <run>/<task>__<agent>[__rep<k>]/...         an independent agent: the same files, no forum

Runs live in two places: a results directory on this machine (LocalFiles) and the Modal results Volume
(VolumeFiles). Both answer the same four calls (runs, read, tail, dirs), so a view is the same for both.

The page draws a run as units. A unit is one team, or the independent agents of one task.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..stores import layout

LIST_TTL_S = 10                 # a listing of the runs is reused this long
LIVE_TTL_S = 4                  # a running run's detail is reused this long (several panes poll it)
RECHECK_S = 120                 # a Volume directory that is not a run yet is looked at again after this long
DEAD_S = 3600                   # a run with no heartbeat for this long is listed as it was left, and not read again
LIVE_HEARTBEAT_S = 180          # the runner beats every 30 s; older than this means it is gone
RECENT_S = 150                  # forum activity this recent counts as what the agent is doing now
TAIL_BYTES = 1_500_000          # of agent_output.log: about 20 tool calls
NOW_BYTES = 65_536              # enough to tell what the agent is doing this moment
MAX_VOLUME_LOG = 32_000_000     # a Volume file is read whole; a larger log is not shown in the page
STEPS = 30
LIVE = ("starting", "live", "stopping")
DONE = ("finished", "error")
GRADED = ("success", "timeout")  # results.jsonl statuses whose score counts; anything else is a failed agent

_MEMBER = re.compile(r"^(.+)__(agent_\d+)$")
_POST = re.compile(r"^p\d{5,}$")   # the ids the channel service gives posts


# ---------------------------------------------------------------------------- small readers
def _json(text: str | None) -> dict | None:
    try:
        d = json.loads(text) if text else None
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def _jsonl(text: str | None) -> list[dict]:
    rows = []
    for line in (text or "").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue  # a torn last line while the file is being written
        if isinstance(r, dict):
            rows.append(r)
    return rows


def _epoch(ts) -> float | None:
    if not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


def _number(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def parallel(fn, items: list) -> list:
    """[fn(x) for x in items], in parallel: on the Volume each call is a network round trip."""
    if len(items) <= 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(min(32, len(items))) as ex:
        return list(ex.map(fn, items))


def best_of(scores, lower: bool) -> float | None:
    scores = [s for s in scores if s is not None]
    return (min if lower else max)(scores) if scores else None


def best_curve(points: list[tuple[float, float]], lower: bool = False) -> list[list[float]]:
    """(t, score) points -> the steps where the best-so-far improves: [[t, best], ...]."""
    out: list[list[float]] = []
    for t, s in sorted(points):
        better = not out or (s < out[-1][1] if lower else s > out[-1][1])
        if better and out and round(t) == out[-1][0]:
            out[-1][1] = s                      # two agents scored in the same second
        elif better:
            out.append([round(t), s])
    return out


# Text from agent logs and posts passes through this first: anything shaped like a credential (a bearer
# token, an sk- key, a Modal wk-/ws- proxy token, KEY=value for a secret-like name) is blanked. The page is
# local, but a screenshot of it is not.
_SECRET = re.compile(r"(?i)(bearer\s+)[a-z0-9._~+/=-]{16,}|\bsk-[a-z0-9_-]{16,}|\bw[ks]-[a-z0-9]{16,}"
                     r"|((?:api[_-]?key|token|secret|password|passwd|auth)[a-z0-9_]*[\"']?\s*[=:]\s*[\"']?)[^\s\"']{8,}")


def redact(text):
    if not isinstance(text, str):
        return text
    return _SECRET.sub(lambda m: (m.group(1) or m.group(2) or "") + "[redacted]", text)


def tool_summary(inp) -> str:
    if not isinstance(inp, dict):
        return ""
    for k in ("command", "file_path", "path", "pattern", "url", "description", "prompt"):
        v = inp.get(k)
        if isinstance(v, str) and v.strip():
            return redact(v.strip().splitlines()[0][:200])
    return ""


def tail_steps(text: str | None, limit: int = STEPS) -> tuple[list[dict], str | None]:
    """The agent's latest steps from the end of its CLI log (Claude Code's stream-json, or codex --json),
    newest first, and what it is doing right now: "thinking", "tool" (a call with no result yet), "text"
    or None."""
    steps: list[dict] = []
    state = None
    answered: set[str] = set()
    for line in reversed((text or "").splitlines()):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e.get("type")
        if kind in ("item.completed", "item.started"):            # codex
            item = e.get("item") or {}
            if item.get("type") == "command_execution":
                running = kind == "item.started" and item.get("id") not in answered
                answered.add(item.get("id"))
                if kind == "item.completed" or running:
                    steps.append({"k": "tool", "name": "shell", "text": tool_summary(item),
                                  "running": running and not state})
                    state = state or ("tool" if running else "thinking")
            elif item.get("type") == "agent_message" and str(item.get("text") or "").strip():
                steps.append({"k": "text", "text": redact(item["text"].strip()[:600])})
                state = state or "text"
            elif item.get("type") == "reasoning":
                state = state or "thinking"
        elif kind == "system" and e.get("subtype") == "thinking_tokens":
            state = state or "thinking"
        else:                                                     # Claude Code
            content = (e.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            if kind == "user":
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        answered.add(b.get("tool_use_id"))
                        state = state or "thinking"
            elif kind == "assistant":
                for b in reversed(content):
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        running = b.get("id") not in answered
                        steps.append({"k": "tool", "name": b.get("name") or "tool",
                                      "text": tool_summary(b.get("input")), "running": running and not state})
                        state = state or ("tool" if running else "thinking")
                    elif b.get("type") == "text" and (b.get("text") or "").strip():
                        steps.append({"k": "text", "text": redact(b["text"].strip()[:600])})
                        state = state or "text"
                    elif b.get("type") == "thinking":
                        state = state or "thinking"
        if len(steps) >= limit:
            break
    return steps[:limit], state


# ---------------------------------------------------------------------------- where runs live
def _is_run(names) -> bool:
    return layout.CONFIG_FILE in names or layout.RESULTS_FILE in names


class LocalFiles:
    """A results directory on this machine (./results, where the docker backend writes)."""

    name = "local"
    cheap_tail = True

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def where(self) -> str:
        return str(self.root)

    def runs(self) -> list[str]:
        """Run directories, as paths under the root: `<run>` or `<group>/<run>`."""
        out: list[str] = []
        for p in self._subdirs(self.root):
            if _is_run({x.name for x in p.iterdir()}):
                out.append(p.name)
            else:
                out += [f"{p.name}/{q.name}" for q in self._subdirs(p) if _is_run({x.name for x in q.iterdir()})]
        return out

    @staticmethod
    def _subdirs(p: Path) -> list[Path]:
        try:
            return sorted(x for x in p.iterdir() if x.is_dir())
        except OSError:
            return []

    def read(self, rel: str) -> str | None:
        try:
            return (self.root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def tail(self, rel: str, nbytes: int) -> str | None:
        """The end of a file, from the start of a line."""
        try:
            with (self.root / rel).open("rb") as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - nbytes))
                data = f.read()
        except OSError:
            return None
        text = data.decode("utf-8", errors="replace")
        return text.split("\n", 1)[-1] if size > nbytes else text

    def dirs(self, rel: str) -> list[str]:
        return [p.name for p in self._subdirs(self.root / rel)]


class VolumeFiles:
    """The Modal results Volume, read through the Modal SDK with your Modal login."""

    name = "modal"
    cheap_tail = False   # the SDK reads a file whole, so the page does not tail logs just to say "thinking"

    def __init__(self, volume=None):
        if volume is None:
            import modal

            from ..stores.modal_volume import RESULTS_VOLUME, modal_environment_name

            self._label = RESULTS_VOLUME
            volume = modal.Volume.from_name(RESULTS_VOLUME, environment_name=modal_environment_name())
        self.volume = volume
        self._known: set[str] = set()            # directories known to be runs: a run stays a run
        self._not_runs: dict[str, float] = {}    # directories that were not runs, and when that was checked

    def where(self) -> str:
        return f"Modal Volume {getattr(self, '_label', '')}".strip()

    def _ls(self, rel: str) -> list:
        """[(name, is_dir, size)] of a directory; empty when it is missing."""
        try:
            entries = self.volume.listdir("/" + rel.strip("/"))
        except Exception:  # noqa: BLE001 — a missing directory is just empty
            return []
        return sorted((Path(e.path).name, getattr(e.type, "name", "") == "DIRECTORY", e.size) for e in entries)

    def runs(self) -> list[str]:
        """Run directories: `<run>` or `<group>/<run>`. Every listing is a network call, so a directory
        that was a run is not listed again; a later call lists the top level and each group, and looks only
        at the directories that are new."""
        def is_run(d: str) -> bool:
            if d in self._known:
                return True
            if time.monotonic() - self._not_runs.get(d, -1e9) < RECHECK_S:
                return False
            found = _is_run({n for n, _, _ in self._ls(d)})
            if found:
                self._known.add(d)
                self._not_runs.pop(d, None)
            else:
                self._not_runs[d] = time.monotonic()
            return found

        def under(d: str) -> list[str]:
            if d in self._known:
                return [d]
            ls = self._ls(d)
            if _is_run({n for n, _, _ in ls}):
                self._known.add(d)
                return [d]
            subs = [f"{d}/{n}" for n, is_dir, _ in ls if is_dir]
            return [g for g, ok in zip(subs, parallel(is_run, subs)) if ok]
        tops = [n for n, is_dir, _ in self._ls("") if is_dir]
        return [r for rs in parallel(under, tops) for r in rs]

    def read(self, rel: str) -> str | None:
        try:
            return b"".join(self.volume.read_file("/" + rel)).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — a missing file
            return None

    def tail(self, rel: str, nbytes: int) -> str | None:
        parent, _, name = rel.rpartition("/")
        size = next((s for n, _, s in self._ls(parent) if n == name), None)
        if size is None or size > MAX_VOLUME_LOG:
            return None
        text = self.read(rel)
        if text is None or len(text) <= nbytes:
            return text
        return text[-nbytes:].split("\n", 1)[-1]

    def dirs(self, rel: str) -> list[str]:
        return [n for n, is_dir, _ in self._ls(rel) if is_dir]


# ---------------------------------------------------------------------------- one run
class Run:
    """One run directory: its files and its config.json (which never changes)."""

    def __init__(self, files, rel: str, conf: dict):
        self.files, self.rel, self.conf = files, rel, conf
        self.id = f"{files.name}:{rel}"
        self.start = _epoch(conf.get("created_at")) or 0.0
        self.budget = float(conf.get("agent_timeout_s") or 0) or 3600.0
        self.team = conf.get("team") if isinstance(conf.get("team"), dict) else None

    def read(self, rel: str) -> str | None:
        return self.files.read(f"{self.rel}/{rel}")

    def trials(self) -> list[str]:
        return [d for d in self.files.dirs(self.rel) if d != layout.BUS_DIR]

    def task_of(self, trial: str) -> str:
        """The task of a trial directory: trial ids start with the task id, `/` written as `__`."""
        tasks = sorted((str(t) for t in self.conf.get("tasks") or []), key=len, reverse=True)
        return next((t for t in tasks if trial.startswith(layout.sanitize_component(t.replace("/", "__")))), "")


def _short(trial: str) -> str:
    """agent_3 for a team member, rep7 for an independent agent; a run's only agent has no suffix."""
    tail = trial.rsplit("__", 1)[-1]
    return tail if re.fullmatch(r"agent_\d+|rep\d+", tail) else "agent"


def _subs(run: Run, trial: str) -> tuple[list[dict], list[float], str | None]:
    """Finished submissions [{t0, t, score, valid, note}], the start times of the ones still at the judge,
    and the score direction the rows name. A task's own submit tool writes a `started` row, then a `done`
    row; the generic tool writes one row per graded submission."""
    started: dict[str, float] = {}
    out, direction = [], None
    for r in _jsonl(run.read(f"{trial}/{layout.SUBMISSIONS_REL}")):
        t = _epoch(r.get("ts"))
        st = r.get("status", "done")
        if t is None or st == "cooldown":
            continue  # a cooldown is a refused submit, not a submission
        t -= run.start
        uid = r.get("submission_uuid") or r.get("uuid")
        if st == "started":
            started[uid] = t
            continue
        direction = direction or r.get("score_direction")
        score = _number(r.get("score"))
        valid = st == "done" and r.get("valid") is not False and score is not None
        note = "; ".join(str(r.get("summary") or "").split("; ")[:3]) if st == "done" else str(r.get("error") or st)
        out.append({"t0": round(started.pop(uid, t)), "t": round(t), "score": score if valid else None,
                    "valid": valid, "note": redact(note[:160])})
    return out, sorted(started.values()), direction


def _activity(run: Run, trial: str) -> list[dict]:
    out = []
    for r in _jsonl(run.read(f"{trial}/{layout.AGENT_LOGS_DIR}/agent/forum_activity.jsonl")):
        t = _epoch(r.get("ts"))
        if t is not None and r.get("ok") and r.get("cmd") in ("list", "read", "post"):
            out.append({"t": round(t - run.start), "cmd": r["cmd"], "post": r.get("post_id")})
    return out


class Library:
    """Runs, their units, members and forum posts, read on demand. A finished run never changes, so what
    was computed for it is kept for as long as the console runs; a running one is read again."""

    def __init__(self, sources: list, *, now=time.time, fetch=None, group: str | None = None):
        self.sources, self.now, self.group = list(sources), now, group
        self.fetch = fetch or _channel_get
        self._runs: dict[str, Run] = {}
        self._listed: tuple[float, list[str]] | None = None
        self._listing = threading.Lock()
        self._kept: dict[str, dict] = {}                 # details of finished runs
        self._heads: dict[str, dict] = {}                # cards of finished runs that nobody opened yet
        self._recent: dict[str, tuple[float, dict]] = {}  # details of running runs, for LIVE_TTL_S
        self.problems: dict[str, str] = {}               # source name -> why it could not be listed

    # ------------------------------------------------------------------ discovery
    def _list(self) -> list[str]:
        ids = []
        self.problems = {}
        for files in self.sources:
            try:
                rels = files.runs()
            except Exception as exc:  # noqa: BLE001 — a missing Volume or login must not hide the other source
                self.problems[files.name] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            if self.group:
                rels = [rel for rel in rels if rel.rpartition("/")[0] == self.group]
            new = [rel for rel in rels if f"{files.name}:{rel}" not in self._runs]
            for rel, text in zip(new, parallel(lambda rel: files.read(f"{rel}/{layout.CONFIG_FILE}"), new)):
                self._runs[f"{files.name}:{rel}"] = Run(files, rel, _json(text) or {})
            ids += [f"{files.name}:{rel}" for rel in rels]
        return ids

    def _ids(self, fresh: bool = False) -> list[str]:
        def expired() -> bool:
            return self._listed is None or time.monotonic() - self._listed[0] > LIST_TTL_S
        if fresh or expired():
            with self._listing:
                if fresh or expired():
                    self._listed = (time.monotonic(), self._list())
        return self._listed[1]

    def _run(self, run_id: str) -> Run | None:
        """A run the listing found. An id is never turned into a path unless the listing produced it."""
        if run_id not in self._ids() and run_id not in self._ids(fresh=True):
            return None
        return self._runs.get(run_id)

    def runs(self) -> list[dict]:
        """One card per run, running ones first, then newest first."""
        cards = parallel(self._card, [self._runs[i] for i in self._ids()])
        cards.sort(key=lambda c: c["created_at"] or "", reverse=True)
        cards.sort(key=lambda c: c["status"] not in LIVE)
        return cards

    # ------------------------------------------------------------------ run level
    def _status(self, run: Run, results: str | None) -> tuple[str, dict]:
        hb = _json(run.read(layout.HEARTBEAT_FILE)) or {}
        if hb:
            st = str(hb.get("status") or "")
            if st != "running":
                return (st if st in DONE else st or "error"), hb
            if self.now() - (_epoch(hb.get("ts")) or 0) > LIVE_HEARTBEAT_S:
                return "stalled", hb
            return ("stopping" if run.read(layout.STOP_FILE) is not None else "live"), hb
        if results is not None:
            return "finished", hb
        return ("starting" if self.now() - run.start < 1800 else "stalled"), hb

    def _card(self, run: Run) -> dict:
        kept = self._kept.get(run.id)
        if kept:
            return {k: v for k, v in kept.items() if k != "units"}
        if run.id in self._heads:
            return self._heads[run.id]
        results = run.read(layout.RESULTS_FILE)
        status, hb = self._status(run, results)
        dead = status == "stalled" and self.now() - (_epoch(hb.get("ts")) or run.start) > DEAD_S
        if (status in LIVE or status == "stalled") and not dead:   # its best so far is in its agents' submissions
            return {k: v for k, v in self.detail(run).items() if k != "units"}
        head = self._head(run, status, hb, results)
        self._heads[run.id] = head
        return head

    def _head(self, run: Run, status: str, hb: dict, results: str | None) -> dict:
        rows = list(layout.result_rows(results).values())
        lower = any(str(r.get("score_direction") or "").lower() == "min" for r in rows)
        agent, team = run.conf.get("agent") or {}, run.team or {}
        group, _, name = run.rel.rpartition("/")
        tasks = [str(t) for t in run.conf.get("tasks") or []]
        return {
            "id": run.id, "source": run.files.name, "name": name, "group": group or None,
            "tasks": tasks, "task": tasks[0] if tasks else "",
            "model": str(agent.get("model") or ""), "cli": str(agent.get("cli") or ""),
            "kind": "team" if team else "agents", "channel": team.get("channel"), "team_size": team.get("size"),
            "agents": hb.get("trials_total") or len(rows) or None,
            "status": status, "error": redact(hb.get("error")) if status == "error" else None,
            "created_at": datetime.fromtimestamp(run.start, timezone.utc).isoformat() if run.start else None,
            "budget_s": run.budget,
            "elapsed_s": round(max(0.0, self.now() - run.start)) if status in LIVE else None,
            "best": best_of((_number(layout.final_score(r)) for r in rows if r.get("status") in GRADED), lower),
            "graded": len(rows), "lower": lower,
        }

    def detail(self, run: Run) -> dict:
        """The run's card plus its units, each with its members."""
        if run.id in self._kept:
            return self._kept[run.id]
        recent = self._recent.get(run.id)
        if recent and time.monotonic() - recent[0] < LIVE_TTL_S:
            return recent[1]
        results = run.read(layout.RESULTS_FILE)
        status, hb = self._status(run, results)
        d = self._head(run, status, hb, results)
        live = status in LIVE or status == "stalled"
        rows = layout.result_rows(results)
        now_t = self.now() - run.start
        trials = run.trials()

        def read(trial: str):
            subs, pending, direction = _subs(run, trial)
            return subs, pending, direction, _activity(run, trial)

        members: dict[str, dict] = {}
        directions = [str(r.get("score_direction") or "") for r in rows.values()]
        for trial, (subs, pending, direction, act) in zip(trials, parallel(read, trials)):
            directions.append(str(direction or ""))
            row = rows.get(trial)
            valid = [x for x in subs if x["valid"]]
            members[trial] = {
                "id": trial, "name": _short(trial), "status": (row or {}).get("status") or ("running" if live else "none"),
                "final": _number(layout.final_score(row)) if (row or {}).get("status") in GRADED else None,
                "submissions": len(subs), "valid": len(valid),
                "posts": sum(a["cmd"] == "post" for a in act), "reads": sum(a["cmd"] == "read" for a in act),
                "read_ids": sorted({a["post"] for a in act if a["cmd"] == "read" and a["post"]}),
                "cost": _number(((row or {}).get("usage") or {}).get("cost_usd")),
                "_points": [(x["t"], x["score"]) for x in valid], "_subs": subs, "_pending": pending, "_act": act,
            }
        lower = d["lower"] = any(x.lower() == "min" for x in directions)
        for trial, m in members.items():
            m["best"] = best_of((s for _, s in m["_points"]), lower)
            m["curve"] = best_curve(m["_points"], lower)
            m["now"] = (self._now(run, trial, m, now_t) if live and trial not in rows
                        else {"state": "done", "label": "Finished"})

        units = [self._unit(run, uid, kind, task, [members[t] for t in ts], lower)
                 for uid, kind, task, ts in _group(run, trials)]
        for m in members.values():
            for k in ("_points", "_subs", "_pending", "_act"):
                m.pop(k)
        last = max([p[0] for u in units for p in u["curve"]] + [0])
        d.update({
            "units": units, "now_s": round(now_t) if live else None,
            "agents": d["agents"] or len(trials) or None,
            # how far the charts' time axis runs: agents that waited for a free worker end after the budget
            "span_s": max(run.budget, last, now_t if live else 0),
            "where": run.files.where(),
        })
        if not rows or live:   # the best so far, from what the agents submitted
            d["best"] = best_of((u["best"] for u in units), lower)
        if status in DONE:
            self._kept[run.id] = d
        else:
            self._recent[run.id] = (time.monotonic(), d)
        return d

    def _unit(self, run: Run, uid: str, kind: str, task: str, members: list[dict], lower: bool) -> dict:
        finals = [m["final"] for m in members if m["final"] is not None]
        own = [m["best"] for m in members if m["best"] is not None]
        scored = [(m["final"] if m["final"] is not None else m["best"], m) for m in members]
        scored = [(v, m) for v, m in scored if v is not None]
        leader = (min if lower else max)(scored, key=lambda x: x[0])[1]["id"] if scored else None
        posts = len(_jsonl(run.read(f"{layout.BUS_DIR}/{uid}/forum/posts.jsonl"))) if kind == "team" else None
        return {"id": uid, "kind": kind, "task": task, "agents": len(members),
                "channel": (run.team or {}).get("channel") if kind == "team" else None,
                "best": best_of(finals or own, lower), "graded": bool(finals), "leader": leader,
                "curve": best_curve([p for m in members for p in m["_points"]], lower),
                "posts": posts, "members": members}

    def _now(self, run: Run, trial: str, m: dict, now_t: float) -> dict:
        if m["_pending"]:
            return {"state": "eval", "label": "Waiting for the judge", "since": round(m["_pending"][-1])}
        recent = [a for a in m["_act"] if now_t - a["t"] <= RECENT_S]
        if recent and recent[-1]["cmd"] == "post":
            return {"state": "post", "label": "Posted to the forum", "post": recent[-1]["post"]}
        if recent:
            return {"state": "read", "label": "Reading the forum", "post": recent[-1]["post"]}
        if not run.files.cheap_tail:
            return {"state": "work", "label": "Working"}
        steps, state = tail_steps(run.files.tail(f"{run.rel}/{trial}/{layout.AGENT_OUTPUT_LOG_REL}", NOW_BYTES), limit=1)
        if state == "tool" and steps:
            return {"state": "tool", "label": f"Running {steps[0]['name']}", "detail": steps[0]["text"]}
        if state == "text":
            return {"state": "text", "label": "Writing", "detail": steps[0]["text"][:200] if steps else ""}
        return {"state": "think", "label": "Thinking"}

    # ------------------------------------------------------------------ what the API serves
    def run(self, run_id: str) -> dict | None:
        run = self._run(run_id)
        return self.detail(run) if run else None

    def agent(self, run_id: str, trial: str) -> dict | None:
        """One agent: every submission, its forum activity and its latest steps."""
        run = self._run(run_id)
        if run is None or trial not in run.trials():
            return None
        subs, pending, _ = _subs(run, trial)
        text = run.files.tail(f"{run.rel}/{trial}/{layout.AGENT_OUTPUT_LOG_REL}", TAIL_BYTES)
        steps, _ = tail_steps(text)
        return {"id": trial, "name": _short(trial), "submissions": subs, "pending": pending,
                "activity": _activity(run, trial), "steps": steps, "log": text is not None}

    def _team(self, run_id: str, team: str) -> Run | None:
        run = self._run(run_id)
        return run if run and team in run.files.dirs(f"{run.rel}/{layout.BUS_DIR}") else None

    def _mirror(self, run: Run, team: str) -> list[dict]:
        return _jsonl(run.read(f"{layout.BUS_DIR}/{team}/forum/posts.jsonl"))

    def _live_url(self, run: Run, team: str) -> str | None:
        """The team's channel, while the run is going: the copy in the run store is up to 30 minutes old."""
        results = run.read(layout.RESULTS_FILE)
        if run.id in self._kept or self._status(run, results)[0] in DONE:
            return None
        url = (_json(run.read(f"{layout.BUS_DIR}/{team}/{layout.TEAM_LAUNCH_FILE}")) or {}).get("bus_url")
        return url.rstrip("/") if isinstance(url, str) and url.startswith(("https://", "http://")) else None

    def forum(self, run_id: str, team: str, since: str = "") -> list[dict] | None:
        """Post index rows (no bodies) after `since`, oldest first."""
        run = self._team(run_id, team)
        if run is None:
            return None
        rows = None
        url = self._live_url(run, team)
        if url:
            try:
                rows = self.fetch(f"{url}/forum/posts?since={since if _POST.match(since) else ''}").get("posts")
            except Exception:  # noqa: BLE001 — fall back to the copy in the run store
                rows = None
        if rows is None:
            rows = [r for r in self._mirror(run, team) if isinstance(r.get("id"), str) and r["id"] > since]
        return [{"id": r["id"], "t": round((_epoch(r.get("ts")) or run.start) - run.start),
                 "author": r.get("author"), "title": redact(r.get("title")), "best_score": _number(r.get("best_score"))}
                for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str) and _POST.match(r["id"])]

    def post(self, run_id: str, team: str, pid: str) -> dict | None:
        run = self._team(run_id, team)
        if run is None or not _POST.match(pid):
            return None
        r = None
        url = self._live_url(run, team)
        if url:
            try:
                r = self.fetch(f"{url}/forum/post/{pid}")
            except Exception:  # noqa: BLE001
                r = None
        if not isinstance(r, dict) or r.get("id") != pid:
            r = next((x for x in self._mirror(run, team) if x.get("id") == pid), None)
        return {"id": pid, "author": r.get("author"), "title": redact(r.get("title")),
                "body": redact(r.get("body"))} if r else None


def _group(run: Run, trials: list[str]) -> list[tuple[str, str, str, list[str]]]:
    """[(unit id, kind, task, trial dirs)]: one unit per team, and one per task for independent agents."""
    def order(t: str):
        num = re.search(r"(\d+)$", t)
        return (int(num.group(1)) if num else -1, t)
    teams: dict[str, list[str]] = {}
    solo: dict[str, list[str]] = {}
    for t in trials:
        m = _MEMBER.match(t)
        if m:
            teams.setdefault(m.group(1), []).append(t)
        else:
            solo.setdefault(run.task_of(t), []).append(t)
    return ([(base, "team", run.task_of(base), sorted(ts, key=order)) for base, ts in sorted(teams.items())]
            + [(f"agents:{task}", "agents", task, sorted(ts, key=order)) for task, ts in sorted(solo.items())])


def _channel_get(url: str) -> dict:
    """GET on the channel service, with the same auth headers the runner uses."""
    import urllib.request

    from ..channels import _auth_headers

    req = urllib.request.Request(url, headers=_auth_headers())
    with urllib.request.urlopen(req, timeout=8) as r:  # noqa: S310 — a URL the runner wrote into the run store
        return json.loads(r.read().decode("utf-8"))
