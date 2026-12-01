"""Follow and control runs: `status`, `logs`, `stop`, `results`.

One run's commands read the Modal results Volume directly (never a local staging copy), so they show
what the runner on Modal has written, from any machine. A run is named as `agentteams launch` printed
it, or `<group>/<run>` for a run in a group. The run listing (`status` with no run) also reads ./results,
where the docker backend writes.
"""

from __future__ import annotations

import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .stores import layout

STALE_AFTER_S = 180     # a `running` heartbeat older than this means the runner is likely dead


class RunOnVolume:
    """One run directory on the results Volume."""

    def __init__(self, run: str, volume_name: str | None = None):
        import modal

        from .stores.modal_volume import RESULTS_VOLUME, modal_environment_name

        self.run = run.strip("/")
        self.volume = modal.Volume.from_name(volume_name or RESULTS_VOLUME, environment_name=modal_environment_name())

    def read(self, rel: str) -> str | None:
        try:
            return b"".join(self.volume.read_file(f"/{self.run}/{rel}")).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — missing file
            return None

    def rows(self, rel: str) -> list[dict]:
        out = []
        for line in (self.read(rel) or "").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def listdir(self, rel: str = "", *, dirs_only: bool = False) -> list[str]:
        import modal

        try:
            entries = self.volume.listdir(f"/{self.run}/{rel}".rstrip("/"))
        except Exception:  # noqa: BLE001
            return []
        if dirs_only:
            entries = [e for e in entries if e.type == modal.volume.FileEntryType.DIRECTORY]
        return sorted(Path(e.path).name for e in entries)

    def exists(self) -> bool:
        return self.read(layout.CONFIG_FILE) is not None or self.read(layout.HEARTBEAT_FILE) is not None

    def write(self, rel: str, text: str) -> None:
        with self.volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(text.encode("utf-8")), f"/{self.run}/{rel}")

    def trials(self) -> list[str]:
        """The run's agent directories (each holds agent_logs/), in a stable order."""
        trials = [n for n in self.listdir(dirs_only=True) if n != layout.BUS_DIR]

        def key(n: str):
            tail = n.rsplit("__", 1)[-1]
            num = "".join(c for c in tail if c.isdigit())
            return (n.rsplit("__", 1)[0], int(num) if num else -1, n)
        return sorted(trials, key=key)


def _open(run: str) -> RunOnVolume:
    r = RunOnVolume(run)
    if not r.exists():
        raise SystemExit(f"no run {run!r} on the results Volume (list runs with `agentteams status`; "
                         "a `local:` run's files are under ./results)")
    return r


def _best(rows: list[dict]) -> float | None:
    best = None
    for row in rows:
        try:
            s = float(row.get("score"))
        except (TypeError, ValueError):
            continue
        if not row.get("valid", True) or not math.isfinite(s):
            continue
        lower = str(row.get("score_direction") or "max").lower() == "min"
        if best is None or (s < best if lower else s > best):
            best = s
    return best


def _fmt(x, digits: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def _short(trial: str) -> str:
    """agent_3 for a team member, rep7 for a parallel agent, else the whole id."""
    tail = trial.rsplit("__", 1)[-1]
    return tail if (tail.startswith("agent_") or tail.startswith("rep")) else trial


def _loadjson(text: str | None) -> dict | None:
    try:
        return json.loads(text) if text else None
    except (json.JSONDecodeError, TypeError):
        return None


def _age_seconds(iso_ts: str | None) -> float | None:
    if not iso_ts:
        return None
    try:
        t = datetime.fromisoformat(iso_ts)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - t).total_seconds()
    except (ValueError, TypeError):
        return None


def _fmt_age(sec: float | None) -> str:
    if sec is None:
        return "—"
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86400:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    return f"{sec // 86400}d{(sec % 86400) // 3600:02d}h"


def _run_state(hb: dict | None, stale_after: int) -> tuple[str, float | None]:
    """'live' = a fresh 'running' beat; 'stale' = a 'running' beat older than stale_after (the
    runner is likely dead); else the terminal status it stamped; 'no-hb' = no heartbeat."""
    if not hb:
        return "no-hb", None
    age = _age_seconds(hb.get("ts"))
    status = (hb.get("status") or "").lower()
    if status == "running":
        if age is None:
            return "running?", None
        return ("live" if age <= stale_after else "stale"), age
    return (status or "?"), age


def _modal_runs_reader():
    """(read_text, run_rels) over the Modal results Volume. A run dir is the parent of a config.json /
    results.jsonl at depth 1 (run) or 2 (group/run)."""
    import modal

    from .stores.modal_volume import RESULTS_VOLUME, modal_environment_name

    vol = modal.Volume.from_name(RESULTS_VOLUME, environment_name=modal_environment_name(),
                                 create_if_missing=False, version=2)
    markers = (layout.CONFIG_FILE, layout.RESULTS_FILE)
    run_rels: set[str] = set()
    for e in vol.iterdir("/", recursive=True):
        p = str(getattr(e, "path", "")).strip("/")
        if not any(p == m or p.endswith("/" + m) for m in markers):
            continue
        parent = p.rsplit("/", 1)[0] if "/" in p else ""
        if parent and parent.count("/") <= 1:
            run_rels.add(parent)

    def read_text(rel: str) -> str | None:
        try:
            return b"".join(vol.read_file("/" + rel)).decode("utf-8")
        except Exception:  # noqa: BLE001 — missing file is just "not present"
            return None

    return read_text, sorted(r for r in run_rels if r)


def _local_runs_reader(results_dir: Path):
    def is_run(p: Path) -> bool:
        return (p / layout.CONFIG_FILE).exists() or (p / layout.RESULTS_FILE).exists()

    run_rels: list[str] = []
    if results_dir.exists():
        for p in sorted(x for x in results_dir.iterdir() if x.is_dir()):
            if is_run(p):
                run_rels.append(p.name)
            else:
                run_rels += [f"{p.name}/{q.name}" for q in sorted(x for x in p.iterdir() if x.is_dir()) if is_run(q)]

    def read_text(rel: str) -> str | None:
        try:
            return (results_dir / rel).read_text(encoding="utf-8")
        except OSError:
            return None

    return read_text, run_rels


def _collect_runs(read_text, run_rels, *, source: str, stale_after: int) -> list[dict]:
    def one(rel: str) -> dict:
        cfg = _loadjson(read_text(f"{rel}/{layout.CONFIG_FILE}")) or {}
        hb = _loadjson(read_text(f"{rel}/{layout.HEARTBEAT_FILE}"))
        results = [r for r in (_loadjson(ln) for ln in
                               (read_text(f"{rel}/{layout.RESULTS_FILE}") or "").splitlines() if ln.strip()) if r]
        state, age = _run_state(hb, stale_after)
        runner = layout.runner_of(hb) or layout.runner_of(cfg)
        return {"source": source, "rel": rel, "state": state, "hb_age": age,
                "call_id": runner.get("modal_call_id"), "host": runner.get("host"), "pid": runner.get("pid"),
                "done": (hb or {}).get("trials_done"), "total": (hb or {}).get("trials_total"),
                "graded": len(results)}

    if not run_rels:
        return []
    with ThreadPoolExecutor(max_workers=min(16, len(run_rels))) as ex:
        return list(ex.map(one, run_rels))


def _print_runs_table(rows: list[dict]) -> None:
    if not rows:
        print("no runs found")
        return
    rank = {"live": 0, "running?": 1, "stale": 2, "needs_recovery": 3}
    rows.sort(key=lambda r: (rank.get(r["state"], 5), r["rel"]))

    def runner(r: dict) -> str:
        return r["call_id"] or (f'{r["host"]}:{r["pid"]}' if r.get("host") else "—")

    def trials(r: dict) -> str:
        d, t = r["done"], r["total"]
        if d is None and t is None:
            return "—"
        return f'{d if d is not None else "?"}/{t if t is not None else "?"}'

    hdr = f'{"STATE":<8} {"HB":>6} {"AGENTS":>7} {"GRADED":>6}  {"RUNNER":<36} RUN'
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f'{r["state"]:<8} {_fmt_age(r["hb_age"]):>6} {trials(r):>7} {r["graded"]:>6}  '
              f'{runner(r):<36} {r["source"]}:{r["rel"]}')
    print(f'\n{len(rows)} run(s). live = heartbeat within the stale window; stale/no-hb = likely dead; '
          f'needs_recovery = a restarted team that refused to re-run (see its NEEDS_RECOVERY.json).')


def list_runs(store: str = "both", group: str | None = None) -> int:
    """`agentteams status` with no run: every run on the Modal results Volume and/or under ./results."""
    collected: list[dict] = []
    if store in ("local", "both"):
        rt, rels = _local_runs_reader(Path(os.environ.get("RESULTS_DIR", "./results")))
        collected += _collect_runs(rt, rels, source="local", stale_after=STALE_AFTER_S)
    if store in ("modal", "both"):
        try:
            rt, rels = _modal_runs_reader()
            collected += _collect_runs(rt, rels, source="modal", stale_after=STALE_AFTER_S)
        except Exception as exc:  # noqa: BLE001 — a missing/unauthed Volume shouldn't blank `both`
            if store == "modal":
                raise
            print(f"  skipping the Modal results Volume ({exc})")
    if group:
        collected = [r for r in collected if (r["rel"].split("/", 1)[0] if "/" in r["rel"] else "") == group]
    _print_runs_table(collected)
    return 0


def status(run: str) -> int:
    r = _open(run)
    hb = json.loads(r.read(layout.HEARTBEAT_FILE) or "null")
    state, age = _run_state(hb, STALE_AFTER_S)
    config = json.loads(r.read(layout.CONFIG_FILE) or "{}")
    agent = config.get("agent") or {}
    team = config.get("team") or {}
    budget = config.get("agent_timeout_s")
    print(f"{run}: {state}" + (f" (heartbeat {age:.0f} s ago)" if age is not None else ""))
    print(f"  {agent.get('cli', '?')} with {agent.get('model') or 'default model'}"
          + (f", teams of {team.get('size')} on a {team.get('channel')}" if team else ", independent agents")
          + (f", {budget / 3600:g} h each" if budget else ""))
    if hb and hb.get("error"):
        print(f"  error: {hb['error']}")
    if r.read(layout.STOP_FILE) is not None:
        print("  stopped early with `agentteams stop` (stopped agents show as timeout and are graded as usual)")

    graded = {row.get("id"): row for row in r.rows(layout.RESULTS_FILE)}
    trials = r.trials()
    if not trials:
        print("  no agent has started yet (images may still be building)")
        return 0
    print(f"\n  {'agent':<12} {'state':<10} {'final':>10} {'best so far':>12} {'submits':>8} {'cost $':>8}")
    for t in trials:
        subs = r.rows(f"{t}/{layout.SUBMISSIONS_REL}")
        row = graded.get(t)
        cost = ((row or {}).get("usage") or {}).get("cost_usd")
        print(f"  {_short(t):<12} {(row or {}).get('status', 'running'):<10} {_fmt(layout.final_score(row)):>10}"
              f" {_fmt(_best(subs)):>12} {len(subs):>8} {_fmt(cost, 3):>8}")
    summaries = json.loads(r.read("bus/summary.json") or "[]")
    for s in summaries:
        best = s.get("best_reward") if s.get("best_score") is None else s.get("best_score")
        print(f"\n  team {s.get('team')}: best {_fmt(best)} by {_short(s.get('best_member') or '?')}")
    return 0


def _pretty(line: str) -> str | None:
    """One line of Claude Code's stream-json (or any text), as something a person can read."""
    try:
        ev = json.loads(line)
    except ValueError:
        if line.startswith("[claude-code:unrecognized_model]"):   # every open-weight run logs it; harmless
            return None
        return line.rstrip() or None
    if not isinstance(ev, dict):
        return None
    kind = ev.get("type")
    if kind == "assistant":
        parts = []
        for block in (ev.get("message") or {}).get("content") or []:
            if block.get("type") == "text" and block.get("text", "").strip():
                parts.append(block["text"].strip())
            elif block.get("type") == "tool_use":
                inp = block.get("input") or {}
                arg = inp.get("command") or inp.get("file_path") or inp.get("pattern") or inp.get("description") or ""
                parts.append(f"  [{block.get('name')}] {str(arg).splitlines()[0][:160] if arg else ''}")
        return "\n".join(parts) or None
    if kind == "result":
        return f"--- turn ended: {ev.get('subtype', '')} ({ev.get('num_turns', '?')} steps)"
    if kind == "item.completed":   # codex --json
        item = ev.get("item") or {}
        text = item.get("text") or item.get("command") or ""
        return f"[{item.get('type', '')}] {str(text)[:300]}" if text else None
    return None


def logs(run: str, agent: str | None, lines: int, raw: bool) -> int:
    r = _open(run)
    trials = r.trials()
    if not trials:
        raise SystemExit("no agent has started yet")
    if agent is None:
        pick = trials[0]
    else:
        matches = [t for t in trials if _short(t) == agent or _short(t) == f"agent_{agent}"
                   or _short(t) == f"rep{agent}" or t == agent]
        if not matches:
            raise SystemExit(f"no agent {agent!r} in {run}; agents: {', '.join(_short(t) for t in trials)}")
        pick = matches[0]
    text = r.read(f"{pick}/{layout.AGENT_OUTPUT_LOG_REL}") or ""
    out = text.splitlines() if raw else [p for p in (_pretty(x) for x in text.splitlines()) if p]
    print(f"== {_short(pick)} ({pick}), last {min(lines, len(out))} of {len(out)} entries ==")
    for line in out[-lines:]:
        print(line)
    return 0


def stop(run: str) -> int:
    r = _open(run)
    r.write(layout.STOP_FILE, "stop requested with `agentteams stop`\n")
    print(f"STOP written to {run}. Running agents end within about a minute, then each is graded on its "
          "best submission.")
    return 0


def results(run: str, out_dir: str | None) -> int:
    r = _open(run)
    dest = Path(out_dir or Path("results") / run)
    dest.mkdir(parents=True, exist_ok=True)
    files = [layout.CONFIG_FILE, layout.RESULTS_FILE, layout.HEARTBEAT_FILE, "bus/summary.json"]
    teams = r.listdir(layout.BUS_DIR, dirs_only=True)
    channel_files = {team: [f"{layout.BUS_DIR}/{team}/{rel}" for rel in ("forum/posts.jsonl", "orch/messages.jsonl")]
                     for team in teams}
    for rels in channel_files.values():
        files.extend(rels)
    saved = 0
    for rel in files:
        text = r.read(rel)
        if text is None:
            continue
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        saved += 1
    rows = r.rows(layout.RESULTS_FILE)
    print(f"saved {saved} file(s) to {dest}")
    for team, rels in channel_files.items():
        found = [dest / rel for rel in rels if (dest / rel).is_file()]
        n = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in found)
        print(f"  team {team}: " + (f"{n} channel message(s) saved" if found else "nothing was posted"))
    if not rows:
        print("no agent is graded yet")
        return 0
    print(f"\n  {'agent':<12} {'status':<9} {'score':>10} {'reward':>8} {'hours':>6} {'cost $':>8}")
    for row in sorted(rows, key=lambda x: x.get("id", "")):
        cost = (row.get("usage") or {}).get("cost_usd")
        print(f"  {_short(row.get('id', '?')):<12} {row.get('status', '?'):<9} {_fmt(layout.final_score(row)):>10}"
              f" {_fmt(row.get('reward'), 3):>8} {(row.get('duration_s') or 0) / 3600:>6.2f} {_fmt(cost, 3):>8}")
    best = _best([{**x, "score": layout.final_score(x), "valid": x.get("status") in ("success", "timeout")}
                  for x in rows])
    print(f"\n  best score: {_fmt(best)}   (agents' full logs stay on the Volume: `agentteams logs {run}`)")
    return 0
