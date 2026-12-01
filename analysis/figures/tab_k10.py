"""Table "k10" (tab:k10): one team of ten vs the expected best of ten agents, and five / ten teams of ten vs the
expected best of 50 / 100 agents, every task. A solo pool with fewer than 100 runs uses its whole pool."""
from ..bestofn import expected_best, near
from ..data import pool
from ..style import NAME, TASKS, fmt, save_table


def rows():
    out = []
    for task in TASKS:
        solo, teams = pool(task), pool(task, "forum", 10)
        bo10, one = expected_best(solo, 10), sum(teams) / len(teams)
        bo50, t5 = expected_best(solo, 50), expected_best(teams, 5)
        n100, bo100 = near(solo, 100)
        m10 = min(10, len(teams))
        t10 = expected_best(teams, m10)
        out.append(dict(task=task, bo10=bo10, one=one, bo50=bo50, t5=t5, bo100=bo100, t10=t10, n100=n100, m10=m10,
                        n_teams=len(teams), n_solo=len(solo)))
    return out


def main():
    lines, wins = [], {10: 0, 50: 0, 100: 0}
    for r in rows():
        sc = max(r["bo50"], r["t5"], r["t10"], r["bo100"])
        b = lambda a, c: (r"\textbf{%s}" % fmt(a, sc)) if a > c else fmt(a, sc)
        lines.append(f"{NAME[r['task']]} & {b(r['bo10'], r['one'])} & {b(r['one'], r['bo10'])} & {b(r['bo50'], r['t5'])} & "
                     f"{b(r['t5'], r['bo50'])} & {b(r['bo100'], r['t10'])} & {b(r['t10'], r['bo100'])} \\\\")
        for N, s, t in ((10, r["bo10"], r["one"]), (50, r["bo50"], r["t5"]), (100, r["bo100"], r["t10"])):
            wins[N] += t > s
        print(f"{r['task']:9s} solo {r['n_solo']:3d} teams {r['n_teams']:2d} | one team {r['one']:8.3f} vs bo10 {r['bo10']:8.3f} "
              f"| 5 teams {r['t5']:8.3f} vs bo50 {r['bo50']:8.3f} | {r['m10']} teams {r['t10']:8.3f} vs bo{r['n100']} {r['bo100']:8.3f}")
    print("teams win:", {N: f"{w} of {len(TASKS)}" for N, w in wins.items()})
    save_table("\n".join([
        r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"& \multicolumn{2}{c}{10 agents} & \multicolumn{2}{c}{50 agents} & \multicolumn{2}{c}{100 agents} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"Task & best-of-10 & one team & best-of-50 & 5 teams & best-of-100 & 10 teams \\",
        r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n", "tab_k10")


if __name__ == "__main__":
    main()
