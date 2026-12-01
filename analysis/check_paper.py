"""Compare the rebuilt numbers (out/numbers.json) with the numbers the paper prints -> out/verification.md.

    python -m analysis.check_paper                         # after analysis.figures.numbers
    python -m analysis.check_paper --report-data FILE      # also compare every pool with an exported copy of the
                                                           # authors' scaling-report data (not public)

A paper value "matches" when the rebuilt value, rounded to the paper's printed precision, gives the same text.
Every mismatch carries a cause code; the codes are defined in CAUSES and repeated at the top of the output.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from .style import OUT, TASK_META

CAUSES = {
    "X": "Browser Exploit is excluded here, so counts are out of 11 tasks, averages run over 11 tasks and its cells "
         "are gone.",
    "S": "Solo pools grew after the paper's data snapshot: a top-up added 1-4 agents to most 12-hour Qwen3.8-27B solo "
         "pools. Best-of-10 and best-of-50 move by about 0.1.",
    "M": "MoE Load Balance: 82 solo agents that an early 60-turn cap had stopped were re-run with the full budget "
         "after the paper's tables were made.",
    "R": "Rounding in the paper: the value was copied from a number already rounded to 2 decimals (MoE Load Balance "
         "and Active Learning cells; 84.5497 -> 84.55 -> 84.6) or truncated (Kimi-Linear Decode 1.336 -> 1.33).",
    "N": "The paper's normal-model table used an earlier per-agent export: it scored agents that died of "
         "infrastructure failures as 0 and predates the MoE re-run. The rebuild uses the same solo pools as every "
         "other figure.",
    "D": "The paper's longer-sessions cohort had 101 Graph agents: it kept 3 agents that died of infrastructure "
         "failures (scored 0) and left out 2 top-up agents. The rebuild uses the 100 agents of the main Graph pool.",
    "F": "Figure 4: the paper plots a single run at 100 members (rep 1) and the KDA agent point before the v2.1 "
         "regrade. The rebuild plots the mean of all graded runs at each size; the paper's appendix text quotes "
         "that mean (27.5 on Dabic).",
    "C": "Carleson Formalization: the cost text priced the solo agents of the first (online) Carleson pool, about $29 "
         "each. The paper's scores, and this rebuild, use the offline re-run pool, whose agents cost about $51 each.",
    "T": "No script for this number survives. The same rule on the paper's own cost snapshot gives 1.03-2.30 "
         "(Active Learning 2.30).",
}

# Table 4 (tab:k10) as printed, Browser Exploit row removed: best-of-10, one team, best-of-50, 5 teams, best-of-100, 10 teams
PAPER_K10 = {
    "dabic": "21.0 22.3 28.7 30.5 33.1 34.6", "borden": "79.9 76.5 87.9 98.2 89.3 109.0",
    "graph": "69.1 79.0 76.8 90.0 81.5 95.1", "adplace": "74.5 74.3 76.6 76.7 77.3 77.8",
    "carleson": "12.2 23.2 17.7 45.8 19.0 54.8", "moe": "0.720 0.643 0.750 0.797 0.750 0.820",
    "actlearn": "0.520 0.530 0.540 0.548 0.560 0.550", "kda": "11.21 13.12 11.77 15.25 11.83 16.54",
    "mega": "1.77 1.33 2.12 2.04 2.36 2.16", "swinmlp": "5.65 6.74 6.20 8.08 6.29 8.33",
    "topopt": "11.06 11.60 11.44 11.69 11.50 11.70",
}
K10_COLS = ["bo10", "one", "bo50", "t5", "bo100", "t10"]
K10_CAUSE = {"dabic": "S", "borden": "S", "graph": "S", "adplace": "S", "topopt": "S", "moe": "M R",
             "actlearn": "R", "mega": "R"}

# Table 2 (tab:normal-gain) as printed, Browser Exploit row removed:
# agent mu, sigma, W; team mu, sigma, W; predicted %, measured %
PAPER_NORMAL = {
    "dabic": "9.5 8.6 0.79 22.3 5.4 0.73 -1.4 +4.6", "borden": "49.1 18.9 0.96 76.5 19.5 0.93 +10.5 +22.1",
    "graph": "52.1 11.8 0.89 79.0 8.5 0.96 +12.7 +17.0", "adplace": "62.0 17.9 0.66 74.3 1.8 0.99 -28.0 +0.7",
    "carleson": "3.5 4.5 0.78 23.2 15.7 0.93 +222.7 +187.7",
    "moe": "0.566 0.146 0.80 0.643 0.222 0.59 +5.7 +9.2", "actlearn": "0.451 0.083 0.70 0.530 0.015 0.87 -15.9 -1.6",
    "kda": "7.27 3.27 0.93 13.12 1.61 0.96 +0.8 +39.8", "mega": "0.724 0.712 0.83 1.334 0.646 0.92 -7.2 -7.9",
    "swinmlp": "3.58 1.50 0.97 6.74 1.02 0.96 +13.2 +32.5", "topopt": "7.81 2.58 0.91 11.60 0.12 0.77 -17.5 +1.7",
}
NORMAL_COLS = ["solo_mean", "solo_std", "solo_w", "team_mean", "team_std", "team_w", "pred_gain", "meas_gain"]

# Table 3 (tab:an): exact a_N
PAPER_AN = {2: "0.564", 10: "1.539", 20: "1.867", 100: "2.508", 200: "2.746"}


def claims(N):
    """(where, claim, paper text, rebuilt value(s), cause codes if they differ)."""
    pair = lambda a, b: f"{a} of {b}"
    k = lambda key: N[key]
    return [
        # Abstract, Section 3
        ("Abstract, Sec. 3", "10 teams of ten beat best-of-100 agents on", "10 of 12",
         pair(k("wins.10teams_vs_bo100"), k("n_tasks")), "X"),
        ("Sec. 3", "tasks where agents beat teams at 100", "mega, actlearn",
         ", ".join(sorted(k("losers.10teams_vs_bo100"), reverse=True)), ""),
        ("Sec. 3", "5 teams beat best-of-50 agents on", "11 of 12", pair(k("wins.5teams_vs_bo50"), k("n_tasks")), "X"),
        ("Sec. 3", "Carleson best-of-100 agents", "19.0", k("k10.carleson.bo100"), ""),
        ("Sec. 3", "Carleson best of 10 teams", "54.8", k("k10.carleson.t10"), ""),
        ("Sec. 3", "mean team advantage at 10 agents (%)", "10", k("gains.mean_team_advantage_pct_at_10"), ""),
        ("Sec. 3", "mean team advantage at 100 agents (%)", "27", k("gains.mean_team_advantage_pct_at_100"), "X"),
        ("Sec. 3.2", "share of the 100-agent gain reached at 20 agents (%)", "60-94",
         (k("saturation.bo20_share_min"), k("saturation.bo20_share_max")), ""),
        ("Sec. 3.2, 4", "per extra agent, 10 to 20 agents, teams (%)", "1.27", k("gains.per_agent_pct_10_to_20.teams"), "X"),
        ("Sec. 3.2, 4", "per extra agent, 10 to 20 agents, agents (%)", "0.64", k("gains.per_agent_pct_10_to_20.agents"), "X S"),
        ("Abstract, Fig. 1", "teams of ten beat one team of 100 on (of 4)", "4", k("one_big_team.teams_win"), ""),
        ("Sec. 3.1", "one team's score drops from 64 to 100 agents on (of 4)", "4", k("one_big_team.drops_64_to_100"), ""),
        ("Sec. 3.1", "one team of 100 scores below best-of-100 agents on (of 4)", "2", k("one_big_team.below_bo100"), ""),
        ("Sec. 3.1", "gain of teams of ten over one team of 100, range (%)", "8-30",
         (k("one_big_team.gain_of_teams_min_pct"), k("one_big_team.gain_of_teams_max_pct")), ""),
        ("Sec. 3.3", "8 Carleson teams for the price of 5 GPT-5.6-sol agents", "52.0",
         k("cost.carleson.best_of_those_teams_5x"), ""),
        ("Sec. 3.3", "5 GPT-5.6-sol agents on Carleson", "47.9", k("cost.carleson.gpt_best_of_5"), ""),
        ("Sec. 3.3", "Carleson teams of ten affordable at 5 GPT agents", "8", k("cost.carleson.teams_of_ten_at_5x_gpt"), ""),
        ("Sec. 3.3, App. cost", "Qwen beats 5 GPT agents at equal price (GPU basis), of 8", "4",
         k("cost.gpu.qwen_wins_at_5x"), ""),
        # Section 4
        ("Sec. 4", "Graph team-of-ten mean", "79.0", k("normal.graph.team_mean"), ""),
        ("Sec. 4", "Graph agent mean", "52.1", k("normal.graph.solo_mean"), "N"),
        ("Sec. 4", "Graph agent sigma", "11.8", k("normal.graph.solo_std"), "N"),
        ("Sec. 4", "Graph team mean above agent mean (sigma)", "2.3",
         (k("normal.graph.team_mean") - k("normal.graph.solo_mean")) / k("normal.graph.solo_std"), "N"),
        ("Sec. 4", "Graph required mean gain at B=100 (sigma)", "1.4", k("normal.graph.required_gain_sigma_at_100"), "N"),
        ("Sec. 4, App.", "team mean above agent mean, range (sigma)", "0.5-4.4",
         (k("normal.dmu_sigma_min"), k("normal.dmu_sigma_max")), "N"),
        ("Sec. 4, App.", "model predicts the sign of the gain on", "9 of 12",
         pair(k("normal.sign_agree"), k("n_tasks")), "X N"),
        ("App. normal", "fit predicts best-of-100 above the best agent on", "9 of 12",
         pair(k("normal.pred_above_best_agent"), k("n_tasks")), "X N"),
        ("Sec. 4, App.", "Ad Placement agent W", "0.66", k("normal.adplace.solo_w"), "N"),
        ("App. normal", "Active Learning agent W", "0.70", k("normal.actlearn.solo_w"), ""),
        ("App. normal", "KDA agent W", "0.93", k("normal.kda.solo_w"), "N"),
        ("App. normal", "KDA measured team gain (%)", "40", k("normal.kda.meas_gain"), ""),
        ("Sec. 4", "model ratio of marginal returns, sqrt(ln 20 / ln 2)", "2.1", math.sqrt(math.log(20) / math.log(2)), ""),
        # Section 5: longer sessions
        ("Sec. 5, App. duration", "Graph agent mean at 6 h", "52.0", k("duration.agent_6h_mean"), "D"),
        ("Sec. 5, App. duration", "Graph agent mean at 12 h", "52.7", k("duration.agent_12h_mean"), "D"),
        ("Sec. 5", "mean rise needed to pay for double cost", "3.4", k("duration.required_gain_for_double_cost"), "D"),
        ("Sec. 5", "team of two (6 h each) minus a 6-hour agent", "5.4", k("duration.team2_minus_agent6h"), "D"),
        ("App. duration", "team of two, 6 h each, mean", "57.4", k("duration.team2_6h_mean"), ""),
        ("App. duration", "better of two 6-hour agents", "57.6", k("duration.better_of_two_6h_agents"), "D"),
        ("App. duration", "teams lead from (agent-hours)", "60", k("duration.teams_lead_from_agent_hours"), ""),
        ("App. duration", "at 120 agent-hours, teams of two", "75.5", k("duration.at_120.team2"), ""),
        ("App. duration", "at 120 agent-hours, 6-hour agents", "71.4", k("duration.at_120.agent_6h"), ""),
        ("App. duration", "lead at 120 agent-hours", "4.1", k("duration.at_120.team2") - k("duration.at_120.agent_6h"), ""),
        ("App. duration", "fitted spread, teams of two", "8.1", k("duration.sd.team2"), ""),
        ("App. duration", "fitted spread, 6-hour agents", "10.5", k("duration.sd.agent_6h"), "D"),
        ("App. duration", "fitted best at 120, teams of two", "69.8", k("duration.fit_at_120.team2"), ""),
        ("App. duration", "fitted best at 120, 6-hour agents", "71.6", k("duration.fit_at_120.agent_6h"), "D"),
        # Section 6 and appendices
        ("Sec. 6", "Graph one team of ten (mean)", "79.0", k("inside.graph.one_team_mean"), ""),
        ("Sec. 6", "Graph best of ten agents", "69.1", k("inside.graph.bo10"), "S"),
        ("Sec. 6, App. best-of-k", "one team of ten beats best-of-10 on", "8 of 12",
         pair(k("wins.one_team_vs_bo10"), k("n_tasks")), "X"),
        ("App. best-of-k", "tasks where one team loses at k=10", "borden, adplace, moe, mega",
         ", ".join(k("losers.one_team_vs_bo10")), ""),
        ("App. best-of-k", "team beats best-of-k individuals, k = 2..9 cells", "48 of 65",
         pair(k("bestofk.wins"), k("bestofk.cells")), "X"),
        ("App. best-of-k", "KDA team-of-ten mean", "13.1", k("bestofk.kda.team10_mean"), ""),
        ("App. best-of-k", "KDA best of 100 agents", "11.8", k("bestofk.kda.bo100"), ""),
        ("App. best-of-k", "KDA teams of ten above that, of 10", "8", k("bestofk.kda.teams_above_bo100"), ""),
        ("App. best-of-k", "Carleson best of five teams", "45.8", k("bestofk.carleson.t5"), ""),
        ("App. team size", "KDA 20 teams of five (k=5 point of Fig. 4)", "13.9", k("sweep.kda.k5"), ""),
        ("App. team size", "KDA 2 teams of 50", "14.5", k("sweep.kda.k50"), ""),
        ("App. team size", "Graph 20 teams of five", "77.6", k("sweep.graph.k5"), ""),
        ("App. team size", "Graph 2 teams of 50", "100.0", k("sweep.graph.k50"), ""),
        ("App. team size", "Dabic one team of 100", "27.5", k("sweep.dabic.k100"), ""),
        ("Fig. 4 (plot only)", "Dabic k=100 point", "33.9", k("sweep.dabic.k100"), "F"),
        ("Fig. 4 (plot only)", "Graph k=100 point", "94.5", k("sweep.graph.k100"), "F"),
        ("Fig. 4 (plot only)", "KDA k=100 point", "13.9", k("sweep.kda.k100"), "F"),
        ("Fig. 4 (plot only)", "KDA agents (k=1) point", "12.0", k("sweep.kda.k1"), "F"),
        ("Sec. 6", "Borden best of ten orchestrated teams", "68.4", k("orch.borden.best_of_10"), ""),
        ("Sec. 6", "Borden flat team mean", "76.5", k("orch.borden.flat_mean"), ""),
        ("Sec. 6", "orchestrated below flat teams and agents at every budget (tasks of 3)", "3",
         sum(k(f"orch.{t}.below_flat_and_agents_everywhere") for t in ("borden", "graph", "kda")), ""),
        # Appendix: DeepSeek
        ("App. DeepSeek", "teams ahead at every budget", "borden, kda, swinmlp",
         ", ".join(t for t in ("borden", "graph", "carleson", "moe", "kda", "swinmlp")
                   if k(f"deepseek.{t}.teams_ahead_everywhere")), ""),
        ("App. DeepSeek", "SwinMLP teams' lead at 10 agents (%)", "11", k("deepseek.swinmlp.gap_pct_at_10"), ""),
        ("App. DeepSeek", "SwinMLP teams' lead at 100 agents (%)", "2", k("deepseek.swinmlp.gap_pct_at_largest_budget"), ""),
        ("App. DeepSeek", "Carleson: agents ahead at every budget, by at most (points)", "1",
         k("deepseek.carleson.max_abs_diff") if k("deepseek.carleson.agents_ahead_everywhere") else "no", ""),
        ("App. DeepSeek", "best KDA team", "31.8", k("deepseek.kda.max_team"), ""),
        # Appendix: cost
        ("App. cost", "Dabic, 4 teams of ten at 5 GPT agents' price", "29.0", k("cost.dabic.best_of_those_teams_5x"), ""),
        ("App. cost", "Dabic, 5 GPT-5.6-sol agents", "19.7", k("cost.dabic.gpt_best_of_5"), ""),
        ("App. cost", "Graph, one GPT-5.6-sol agent", "83.0", k("cost.graph.gpt_best_of_1"), ""),
        ("App. cost", "Graph, 3 teams of ten at 5 GPT agents' price", "86.9", k("cost.graph.best_of_those_teams_5x"), ""),
        ("App. cost", "Graph, 5 GPT-5.6-sol agents", "84.6", k("cost.graph.gpt_best_of_5"), "R"),
        ("App. cost", "MoE, 5 GPT agents vs best Qwen at that price", "0.78 vs 0.77",
         (k("cost.gpu.moe.x5")[2], k("cost.gpu.moe.x5")[0]), ""),
        ("App. cost", "KDA, best GPT-5.6-sol run", "20.2", k("cost.kda.gpt_max"), ""),
        ("App. cost", "Qwen wins at 1x / 5x GPT price, GPU basis (of 8)", "4 / 4",
         f"{k('cost.gpu.qwen_wins_at_1x')} / {k('cost.gpu.qwen_wins_at_5x')}", ""),
        ("App. cost", "Qwen wins at 1x / 5x GPT price, token basis (of 8)", "6 / 6",
         f"{k('cost.tokens.qwen_wins_at_1x')} / {k('cost.tokens.qwen_wins_at_5x')}", ""),
        ("App. cost", "Qwen token-basis USD per agent-run, range", "4-29",
         (k("cost.qwen_tokens_mean_usd_per_agent_min"), k("cost.qwen_tokens_mean_usd_per_agent_max")), "C"),
        ("App. cost", "team member's token USD over an agent's, range", "1.0-2.2",
         (k("cost.member_usd_over_agent_min"), k("cost.member_usd_over_agent_max")), "T"),
        ("App. cost", "GPU USD per Qwen agent-run (kernel tasks: 10 agents per engine)", "18.16",
         k("cost.team_of_ten_gpu_usd") / 10, ""),
        # Appendix: emergent leader
        ("App. leader", "team-best curve starts at", "7.0", k("leader.start"), ""),
        ("App. leader", "final score", "73.05", k("leader.end"), ""),
        ("App. leader", "coordination hours (first, last post)", "1.6-6.7", tuple(k("leader.coordination_hours")), ""),
    ]


def _decimals(text: str) -> int:
    m = re.search(r"\.(\d+)", text)
    return len(m.group(1)) if m else 0


def _render(paper: str, value) -> str:
    """The rebuilt value printed like the paper value."""
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        sep = " vs " if " vs " in paper else "-"
        parts = paper.split(sep) if sep in paper else [paper, paper]
        return sep.join(_render(p, v) for p, v in zip(parts, value))
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        d = _decimals(paper)
        s = f"{value:.{d}f}"
        return ("+" + s) if paper.startswith("+") and value >= 0 else s
    return str(value)


def _row(where, claim, paper, value, cause):
    got = _render(paper, value)
    ok = got.replace("+", "") == paper.replace("+", "")
    return where, claim, paper, got, "match" if ok else (cause or "UNEXPLAINED")


def table_rows(N):
    out = []
    for t, cells in PAPER_K10.items():
        for col, p in zip(K10_COLS, cells.split()):
            out.append(_row("Table 4", f"{TASK_META[t][1]} {col}", p, N[f"k10.{t}.{col}"], K10_CAUSE.get(t, "")))
    for t, cells in PAPER_NORMAL.items():
        for col, p in zip(NORMAL_COLS, cells.split()):
            out.append(_row("Table 2", f"{TASK_META[t][1]} {col}", p, N[f"normal.{t}.{col}"], "N"))
    for n, p in PAPER_AN.items():
        out.append(_row("Table 3", f"a_{n}", p, N["normal.a_N"][str(n)], ""))
    return out


def compare_report(path: str) -> list[str]:
    """Pool-by-pool comparison with the authors' report export: solo best-of-N at N = 1, 10, 50 and the pool's end,
    and the run list behind every team size. Lists only the differences beyond the export's 2-decimal rounding."""
    from .bestofn import expected_best
    from .data import DEEPSEEK, GPT, QWEN, pool
    d = json.loads(Path(path).read_text())
    lines, same, diff = [], 0, 0
    blocks = [("DATA_QWEN", QWEN), ("DATA_DSV41", DEEPSEEK), ("DATA_CODEX56", GPT)]
    for key, model in blocks:
        for task, blk in d.get(key, {}).items():
            if task not in TASK_META or "scaling" not in blk:
                continue
            sc = blk["scaling"]
            if model == GPT:      # the GPT-5.6-sol block keeps its runs under "solo"
                sc = {"solo": sc["solo"], "forum": []}
            solo = {p["N"]: p["v"] for p in sc["solo"]}
            mine = pool(task, model=model)
            for n in sorted({1, 10, 50, max(solo)} & set(solo)):
                ours = expected_best(mine, n) if n <= len(mine) else max(mine)
                if abs(ours - solo[n]) > 0.006 + 1e-9 * abs(solo[n]):
                    diff += 1
                    lines.append(f"| {model} | {task} | agents, best of {n} | {solo[n]} | {ours:.3f} | {len(mine)} agents |")
                else:
                    same += 1
            for f in sc.get("forum", []):
                theirs, ours = sorted(f["runs"]), sorted(round(v, 2) for v in pool(task, "forum", f["N"], model=model))
                if len(theirs) == len(ours) and all(abs(a - b) <= 0.011 for a, b in zip(theirs, ours)):
                    same += 1
                else:
                    diff += 1
                    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
                    lines.append(f"| {model} | {task} | teams of {f['N']} | {len(theirs)} runs, mean {m(theirs):.3f} "
                                 f"| {len(ours)} runs, mean {m(ours):.3f} | |")
    for task, blk in d.get("DATA_ORCH", {}).items():
        if task in TASK_META and "orch10" in blk:
            theirs, ours = sorted(blk["orch10"]["runs"]), sorted(round(v, 2) for v in pool(task, "orch", 10))
            if len(theirs) == len(ours) and all(abs(a - b) <= 0.011 for a, b in zip(theirs, ours)):
                same += 1
            else:
                diff += 1
                lines.append(f"| {QWEN} | {task} | orchestrated teams of 10 | {len(theirs)} runs | {len(ours)} runs | |")
    head = [f"{same} pool statistics agree with the export (to its 2 decimals); {diff} differ.", "",
            "| model | task | item | export | rebuilt | note |", "|---|---|---|---|---|---|"]
    return head + lines


def main(argv):
    N = json.loads((OUT / "numbers.json").read_text())
    rows = [_row(*c) for c in claims(N)] + table_rows(N)
    n_match = sum(r[4] == "match" for r in rows)
    out = ["# Rebuilt numbers vs the paper", "",
           f"{len(rows)} printed values checked: {n_match} match, {len(rows) - n_match} differ. "
           "A value matches when the rebuilt number, rounded to the printed precision, gives the same text.", "",
           "Cause codes:", ""]
    out += [f"* **{c}**: {t}" for c, t in CAUSES.items()]
    out += ["", "| where | claim | paper | rebuilt | match or cause |", "|---|---|---|---|---|"]
    out += [f"| {w} | {c} | {p} | {g} | {m} |" for w, c, p, g, m in rows]
    if "--report-data" in argv:
        out += ["", "## Pools vs the report export", ""] + compare_report(argv[argv.index("--report-data") + 1])
    (OUT / "verification.md").write_text("\n".join(out) + "\n")
    bad = [r for r in rows if r[4] == "UNEXPLAINED"]
    print(f"{n_match} of {len(rows)} match; {len(rows) - n_match - len(bad)} differ with a known cause; "
          f"{len(bad)} unexplained -> {OUT / 'verification.md'}")
    for r in bad:
        print("  UNEXPLAINED:", r)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
