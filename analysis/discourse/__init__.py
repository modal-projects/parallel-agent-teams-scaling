"""Forum-discourse analysis (Section 5 and Appendix "Agent Communication Analysis").

Two inputs:
* data/discourse.json: frozen aggregates of the per-post analysis (tags, stance, register by 3-hour window, protocol
  markers by window). They were computed by the authors' pipeline over the forum posts (title + body) of every graded
  Qwen3.8-27B forum run except the Browser Exploit task, and the DeepSeek V4.1 Flash forum-10 runs. That pipeline
  is not part of this package yet; see README.
* data/leader_run.json: post times and the judge log of the Borden forum-5 run of the emergent-leader case study,
  rebuilt from the public dataset by data/from_hf.py.

Definitions behind the aggregates:
* tag: a word of three or more capital letters (e.g. WIN, FAIL), counted once per post.
* stopword share: function words / alphabetic words; numeric share: numeric words / all words; characters per token
  use the o200k_base tokenizer for every model; tags per 1,000 tokens.
* register by window: each agent's posts in a 3-hour window are pooled, then averaged over agents (forum-10 runs);
  the dashed baseline is the mean over solo agents of the same statistics on their own transcript prose.
* protocol markers: reservation (CLAIM ... FIRE), banking a teammate's solution, thanks, ACK/NAK; share of a run's posts
  carrying the marker, averaged over runs.
* stance: agreement / rejection directed at a named peer or a cited post, self-correction, a question to the team.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = [("qwen", "Qwen3.8-27B"), ("dsv41", "DeepSeek V4.1 Flash")]
WINDOWS = ["0-3h", "3-6h", "6-9h", "9-12h"]
WINDOW_LABELS = ["0–3", "3–6", "6–9", "9–12"]


def aggregates() -> dict:
    return json.loads((DATA / "discourse.json").read_text())


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def leader_run() -> tuple[dict[str, float], list[tuple[float, float, str]]]:
    """(post id -> hour of posting, team-best curve [(hour, best score, agent)]) for the case-study run.
    A judge result counts at the time its submission started; the curve steps up whenever a member beats the team best."""
    run = json.loads((DATA / "leader_run.json").read_text())
    t0 = _ts(run["created_at"])
    hour = lambda s: (_ts(s) - t0) / 3600
    posts = {p["id"]: hour(p["ts"]) for p in run["posts"]}
    started, results = {}, []
    for e in run["judge"]:
        if e["status"] == "started":
            started[(e["agent_id"], e["submission_uuid"])] = e["ts"]
        elif isinstance(e["score"], (int, float)):
            results.append((hour(started.get((e["agent_id"], e["submission_uuid"]), e["ts"])), e["score"], e["agent_id"]))
    curve, best = [], 0.0
    for h, s, a in sorted(results):
        if s > best + 1e-9:
            best = s
            curve.append((h, s, a))
    return posts, curve
