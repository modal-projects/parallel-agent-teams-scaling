"""Table "normal gain" (tab:normal-gain): the statistical model on every task, Qwen3.8-27B.
Normal fit (mean, population standard deviation) and Shapiro-Wilk W of one agent and of one team of ten. At a budget
of 100 agents the model predicts mu + sigma*a_100 for agents and mu + sigma*a_10 for ten teams; "measured" is the
exact expected best of 100 agents (whole pool if smaller) and of 10 teams. Italic = predicted gain of the wrong sign."""
from ..bestofn import expected_best
from ..data import pool
from ..normal_model import fit, predict, shapiro_w
from ..style import NAME, TASKS, fmt, save_table

X = 100


def rows():
    out = []
    for t in TASKS:
        s, m = pool(t), pool(t, "forum", 10)
        ms, ss = fit(s)
        mt, st = fit(m)
        ps, pt = predict(ms, ss, X), predict(mt, st, X, 10)
        es, et = expected_best(s, min(X, len(s))), expected_best(m, min(X // 10, len(m)))
        out.append(dict(task=t, n_solo=len(s), solo_mean=ms, solo_std=ss, solo_w=shapiro_w(s), n_team=len(m),
                        team_mean=mt, team_std=st, team_w=shapiro_w(m), dmu_sigma=(mt - ms) / ss,
                        pred_solo=ps, pred_team=pt, pred_gain=100 * (pt - ps) / abs(ps),
                        meas_solo=es, meas_team=et, meas_gain=100 * (et - es) / abs(es), pred_over_max=ps > max(s)))
    return out


def main():
    rs = rows()
    lines = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"& \multicolumn{3}{c}{One agent} & \multicolumn{3}{c}{One team of ten} & \multicolumn{2}{c}{Gain at %d agents} \\" % X,
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9}",
             r"Task & $\mu$ & $\sigma$ & $W$ & $\mu$ & $\sigma$ & $W$ & predicted & measured \\", r"\midrule"]
    for r in rs:
        sc = max(r["solo_mean"] + r["solo_std"], r["team_mean"])
        pg, mg = f"{r['pred_gain']:+.1f}\\%", f"{r['meas_gain']:+.1f}\\%"
        if (r["pred_gain"] > 0) != (r["meas_gain"] > 0):
            pg = r"\textit{" + pg + "}"
        lines.append(f"{NAME[r['task']]} & {fmt(r['solo_mean'], sc)} & {fmt(r['solo_std'], sc)} & {r['solo_w']:.2f} & "
                     f"{fmt(r['team_mean'], sc)} & {fmt(r['team_std'], sc)} & {r['team_w']:.2f} & {pg} & {mg} \\\\")
        print(f"{r['task']:9s} W agent {r['solo_w']:.2f} team {r['team_w']:.2f}  dmu/sigma {r['dmu_sigma']:5.2f}  "
              f"pred {r['pred_gain']:+7.1f}%  meas {r['meas_gain']:+7.1f}%  prediction above the best agent: {r['pred_over_max']}")
    sign = sum((r["pred_gain"] > 0) == (r["meas_gain"] > 0) for r in rs)
    print(f"predicted and measured gain agree in sign on {sign} of {len(rs)} tasks")
    save_table("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", "tab_normal_gain")


if __name__ == "__main__":
    main()
