"""Every number the paper's text cites, recomputed from the public data -> out/numbers.json (+ a readable printout).
analysis/check_paper.py compares them with the values printed in the paper."""
import json

from ..bestofn import expected_best, gain_at_largest_common_budget, near, teams_curve
from ..cost import best_within, gpu_usd_per_agent, mean, token_usd
from ..data import DEEPSEEK, GPT, QWEN, pool, select, tasks, team_sizes
from ..discourse import leader_run
from ..normal_model import a, fit, required_mean_gain
from ..style import OUT, TASKS
from . import fig_gains, tab_k10, tab_normal_gain
from .fig_intro_scaling import gains as intro_gains
from .fig_intro_scaling import one_team_curve
from .fig_team_size_sweep import points as sweep_points
from .fig_team_vs_bestofk import swept

N = {}


def put(key, value):
    N[key] = value
    return value


def main():
    put("n_tasks", len(TASKS))

    # Section 3: teams vs agents, saturation, gains
    for r in tab_k10.rows():
        for col in ("bo10", "one", "bo50", "t5", "bo100", "t10"):
            put(f"k10.{r['task']}.{col}", r[col])
    rows = tab_k10.rows()
    put("wins.one_team_vs_bo10", sum(r["one"] > r["bo10"] for r in rows))
    put("wins.5teams_vs_bo50", sum(r["t5"] > r["bo50"] for r in rows))
    put("wins.10teams_vs_bo100", sum(r["t10"] > r["bo100"] for r in rows))
    put("losers.10teams_vs_bo100", [r["task"] for r in rows if r["t10"] <= r["bo100"]])
    put("losers.one_team_vs_bo10", [r["task"] for r in rows if r["one"] <= r["bo10"]])
    shares20, shares50 = {}, {}
    for t in TASKS:
        s = pool(t)
        b1, (_, bmax) = expected_best(s, 1), near(s, 100)
        shares20[t] = 100 * (expected_best(s, 20) - b1) / (bmax - b1)
        shares50[t] = 100 * (expected_best(s, 50) - b1) / (bmax - b1)
    put("saturation.bo20_share_min", min(shares20.values())); put("saturation.bo20_share_max", max(shares20.values()))
    put("saturation.bo50_share_min", min(shares50.values())); put("saturation.bo50_share_max", max(shares50.values()))
    norm, adv, marg = fig_gains.averages(fig_gains.table())
    put("gains.mean_team_advantage_pct_at_10", adv[10]); put("gains.mean_team_advantage_pct_at_100", adv[100])
    put("gains.normalized_ratio_pct_at_100", 100 * (norm[100][1] / norm[100][0] - 1))
    put("gains.per_agent_pct_10_to_20.agents", marg[20][0]); put("gains.per_agent_pct_10_to_20.teams", marg[20][1])

    # one big team (Figure 1b, Section 3.1) and the 100-agent sweep (Figure 4)
    g1 = {t: intro_gains(t) for t in ("dabic", "borden", "graph", "kda")}
    put("one_big_team.gain_of_teams_min_pct", min(g["one big team"][3] for g in g1.values()))
    put("one_big_team.gain_of_teams_max_pct", max(g["one big team"][3] for g in g1.values()))
    put("one_big_team.teams_win", sum(g["one big team"][3] > 0 for g in g1.values()))
    put("one_big_team.drops_64_to_100", sum(dict(one_team_curve(t))[100] < dict(one_team_curve(t))[64] for t in g1))
    put("one_big_team.below_bo100", sum(dict(one_team_curve(t))[100] < near(pool(t), 100)[1] for t in g1))
    for t in ("dabic", "borden", "graph", "kda"):
        pts = dict(sweep_points(t))
        for k, v in pts.items():
            put(f"sweep.{t}.k{k}", v)
        put(f"sweep.{t}.best_k", max(pts, key=pts.get))

    # Section 3.4 / Appendix: equal dollars
    gpt_tasks = [t for t in TASKS if len(pool(t, model=GPT)) >= 5]
    put("cost.tasks_with_5_gpt_runs", len(gpt_tasks))
    for basis in ("gpu", "tokens"):
        w1 = w5 = 0
        for t in gpt_tasks:
            g = pool(t, model=GPT)
            unit = mean(token_usd(s, GPT) for s in select(t, model=GPT))
            put(f"cost.gpt_usd_per_agent.{t}", unit)
            opts = qwen_options(t, basis)
            q1, q5 = best_within(unit, opts), best_within(5 * unit, opts)
            c1, c5 = expected_best(g, 1), expected_best(g, 5)
            put(f"cost.{basis}.{t}.x1", [round(q1[0], 4), q1[1], round(c1, 4)])
            put(f"cost.{basis}.{t}.x5", [round(q5[0], 4), q5[1], round(c5, 4)])
            w1 += q1[0] >= c1; w5 += q5[0] >= c5
        put(f"cost.{basis}.qwen_wins_at_1x", w1); put(f"cost.{basis}.qwen_wins_at_5x", w5)
    for t, m in (("carleson", 5), ("dabic", 5), ("graph", 5), ("graph", 1)):
        unit = N[f"cost.gpt_usd_per_agent.{t}"]
        k = int(m * unit // (10 * gpu_usd_per_agent(t)))
        put(f"cost.{t}.teams_of_ten_at_{m}x_gpt", k)
        put(f"cost.{t}.best_of_those_teams_{m}x", expected_best(pool(t, "forum", 10), k) if k else None)
        put(f"cost.{t}.gpt_best_of_{m}", expected_best(pool(t, model=GPT), m))
    put("cost.kda.gpt_max", max(pool("kda", model=GPT)))
    put("cost.team_of_ten_gpu_usd", 10 * gpu_usd_per_agent("dabic"))
    # token-basis USD per Qwen agent-run, and per team member over an agent, on the 10 tasks with a GPT-5.6-sol run
    base = [t for t in TASKS if pool(t, model=GPT)]
    tok = {t: mean(token_usd(s, QWEN) for s in select(t) if token_usd(s, QWEN) > 0) for t in base}
    put("cost.qwen_tokens_mean_usd_per_agent", tok)
    put("cost.qwen_tokens_mean_usd_per_agent_min", min(tok.values())); put("cost.qwen_tokens_mean_usd_per_agent_max", max(tok.values()))
    ratios = {t: mean(token_usd(s, QWEN) for s in select(t, "forum", 10) if token_usd(s, QWEN) > 0) / 10 / tok[t] for t in base}
    put("cost.member_usd_over_agent", ratios)
    put("cost.member_usd_over_agent_min", min(ratios.values())); put("cost.member_usd_over_agent_max", max(ratios.values()))

    # Section 4: the statistical model
    ng = tab_normal_gain.rows()
    for r in ng:
        for col in ("solo_mean", "solo_std", "solo_w", "team_mean", "team_std", "team_w", "pred_gain", "meas_gain", "dmu_sigma"):
            put(f"normal.{r['task']}.{col}", r[col])
    put("normal.dmu_sigma_min", min(r["dmu_sigma"] for r in ng)); put("normal.dmu_sigma_max", max(r["dmu_sigma"] for r in ng))
    put("normal.sign_agree", sum((r["pred_gain"] > 0) == (r["meas_gain"] > 0) for r in ng))
    put("normal.pred_above_best_agent", sum(r["pred_over_max"] for r in ng))
    gr = next(r for r in ng if r["task"] == "graph")
    put("normal.graph.required_gain_sigma_at_100",
        (gr["solo_std"] * a(100) - gr["team_std"] * a(10)) / gr["solo_std"])
    for b in (20, 50, 100, 200, 1000):
        put(f"normal.required_gain_cost10.B{b}", required_mean_gain(b, 10))
    put("normal.a_N", {n: a(n) for n in (2, 10, 20, 100, 200)})

    # Section 5: longer sessions (Graph, checkpoints)
    s6, s12 = pool("graph", measure="checkpoint", hours=6), pool("graph", measure="checkpoint", hours=12)
    t2 = pool("graph", "forum", 2, measure="checkpoint", hours=6)
    (m6, sd6), (m12, _), (mt, sdt) = fit(s6), fit(s12), fit(t2)
    put("duration.n_agents", len(s6)); put("duration.n_teams", len(t2))
    put("duration.agent_6h_mean", m6); put("duration.agent_12h_mean", m12); put("duration.team2_6h_mean", mt)
    put("duration.team2_minus_agent6h", mt - m6)
    put("duration.required_gain_for_double_cost", sd6 * (a(20) - a(10)))
    put("duration.better_of_two_6h_agents", expected_best(s6, 2))
    put("duration.at_120.team2", expected_best(t2, 10)); put("duration.at_120.agent_6h", expected_best(s6, 20))
    put("duration.at_120.agent_12h", expected_best(s12, 10))
    put("duration.sd.team2", sdt); put("duration.sd.agent_6h", sd6)
    put("duration.fit_at_120.team2", mt + sdt * a(10)); put("duration.fit_at_120.agent_6h", m6 + sd6 * a(20))
    lead = [h for h in range(12, 121, 12) if expected_best(t2, h // 12) > expected_best(s6, h // 6)]
    put("duration.teams_lead_from_agent_hours", min(h for h in lead if all(x in lead for x in range(h, 121, 12))) if lead else None)
    put("duration.12h_beat_6h_at_any_budget", any(expected_best(s12, h // 12) > expected_best(s6, h // 6) for h in range(12, 121, 12)))

    # Section 6 and appendices: inside a team, orchestrator, best-of-k, DeepSeek
    put("inside.graph.one_team_mean", mean(pool("graph", "forum", 10))); put("inside.graph.bo10", expected_best(pool("graph"), 10))
    for t in ("borden", "graph", "kda"):
        o, f, s = pool(t, "orch", 10), pool(t, "forum", 10), pool(t)
        oc, fc = teams_curve(o, 10), dict(teams_curve(f, 10))
        put(f"orch.{t}.best_of_10", expected_best(o, len(o))); put(f"orch.{t}.flat_mean", mean(f))
        put(f"orch.{t}.below_flat_and_agents_everywhere",
            all(v < fc.get(n, float("inf")) and v < expected_best(s, n) for n, v in oc))
    wins = cells = 0
    for t in TASKS:                       # every task-and-size cell with k = 2..9 (the swept tasks plus KDA's teams of 5)
        for k in [k for k in team_sizes(t) if 2 <= k <= 9]:
            r = pool(t, "forum", k)
            cells += 1; wins += mean(r) > expected_best(pool(t), k)
    put("bestofk.tasks", swept()); put("bestofk.wins", wins); put("bestofk.cells", cells)
    kda10 = pool("kda", "forum", 10); bo = near(pool("kda"), 100)[1]
    put("bestofk.kda.team10_mean", mean(kda10)); put("bestofk.kda.bo100", bo)
    put("bestofk.kda.teams_above_bo100", sum(v > bo for v in kda10)); put("bestofk.kda.n_teams", len(kda10))
    put("bestofk.carleson.t5", expected_best(pool("carleson", "forum", 10), 5))
    for t in tasks(DEEPSEEK):
        s, f = pool(t, model=DEEPSEEK), pool(t, "forum", 10, model=DEEPSEEK)
        gaps = {m * 10: 100 * (expected_best(f, m) - near(s, 10 * m)[1]) / near(s, 10 * m)[1] for m in range(1, len(f) + 1)}
        put(f"deepseek.{t}.gap_pct_at_10", gaps[10])
        put(f"deepseek.{t}.gap_pct_at_largest_budget", gain_at_largest_common_budget(s, f, 10)[3])   # as in the figure
        put(f"deepseek.{t}.teams_ahead_everywhere", all(v > 0 for v in gaps.values()))
        put(f"deepseek.{t}.agents_ahead_everywhere", all(v < 0 for v in gaps.values()))
        put(f"deepseek.{t}.max_abs_diff", max(abs(expected_best(f, m) - near(s, 10 * m)[1]) for m in range(1, len(f) + 1)))
    put("deepseek.kda.max_team", max(pool("kda", "forum", 10, model=DEEPSEEK)))

    # Appendix: the emergent-leader run
    posts, cv = leader_run()
    best_at = lambda h: max([v for x, v, _ in cv if x <= h] or [0])
    put("leader.start", cv[0][1]); put("leader.at_takeover", best_at(posts["p00022"]))
    put("leader.at_last_post", best_at(posts["p00280"])); put("leader.end", cv[-1][1])
    put("leader.coordination_hours", [posts["p00022"], posts["p00280"]])

    OUT.mkdir(parents=True, exist_ok=True)
    clean = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in N.items()}
    (OUT / "numbers.json").write_text(json.dumps(clean, indent=1) + "\n")
    for k, v in clean.items():
        print(f"{k:55s} {v}")


def qwen_options(task, basis):
    """Ways to spend on Qwen3.8-27B: agents, or teams of any size with >= 2 runs; USD per sample on this basis."""
    if basis == "gpu":
        unit = gpu_usd_per_agent(task)
        opts = {"agents": (pool(task), unit)}
        for k in team_sizes(task):
            opts[f"teams of {k}"] = (pool(task, "forum", k), k * unit)
        return opts
    paid = [token_usd(s, QWEN) for s in select(task) if token_usd(s, QWEN) > 0]
    opts = {"agents": (pool(task), mean(paid))}
    for k in team_sizes(task):
        rows = [s for s in select(task, "forum", k)]
        usd = [token_usd(s, QWEN) for s in rows if token_usd(s, QWEN) > 0]
        if usd:
            opts[f"teams of {k}"] = ([s.score for s in rows], mean(usd))
    return opts


if __name__ == "__main__":
    main()
