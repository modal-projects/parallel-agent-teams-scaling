"""Figure 3 (fig:gains): averaged over tasks, Qwen3.8-27B parallel agents vs parallel teams of ten.
(a) Expected best score at budget B, divided by that task's expected best of ten agents, then averaged over tasks.
(b) Score improvement per added agent: 100 * (E(B) - E(B-10)) / (10 * E(B-10)) per task and method, averaged.
Budgets are 10..100 in steps of 10, every task at every point."""
from statistics import mean

from ..bestofn import expected_best
from ..data import pool
from ..style import C_SOLO, C_TEAM, TASKS, save, scaled, setup

BUDGETS = list(range(10, 101, 10))


def table():
    """{task: {B: (agents, teams)}} for B in BUDGETS."""
    out = {}
    for task in TASKS:
        solo, teams = pool(task), pool(task, "forum", 10)
        assert len(solo) >= BUDGETS[-1] and 10 * len(teams) >= BUDGETS[-1], task
        out[task] = {b: (expected_best(solo, b), expected_best(teams, b // 10)) for b in BUDGETS}
    return out


def averages(tab):
    norm = {b: (mean(tab[t][b][0] / tab[t][10][0] for t in tab), mean(tab[t][b][1] / tab[t][10][0] for t in tab))
            for b in BUDGETS}
    adv = {b: mean(100 * (tab[t][b][1] - tab[t][b][0]) / tab[t][b][0] for t in tab) for b in BUDGETS}
    marg = {b: (mean(100 * (tab[t][b][0] - tab[t][a][0]) / (10 * tab[t][a][0]) for t in tab),
                mean(100 * (tab[t][b][1] - tab[t][a][1]) / (10 * tab[t][a][1]) for t in tab))
            for a, b in zip(BUDGETS, BUDGETS[1:])}
    return norm, adv, marg


def main():
    tab = table()
    norm, adv, marg = averages(tab)
    for b in BUDGETS:
        m = marg.get(b, (float("nan"),) * 2)
        print(f"B={b:3d}  normalized agents {norm[b][0]:.3f} teams {norm[b][1]:.3f}  mean team advantage {adv[b]:+5.1f}%  "
              f"per-agent gain agents {m[0]:.2f}% teams {m[1]:.2f}%")
    plt = setup()
    fs = scaled(plt, 0.764)
    H = 2.12
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, H))
    fig.subplots_adjust(left=.103, right=.985, bottom=.76 / H, top=1 - .11 / H, wspace=.32)
    a.plot(BUDGETS, [norm[x][0] for x in BUDGETS], color=C_SOLO, lw=1.7, label="Parallel agents")
    a.plot(BUDGETS, [norm[x][1] for x in BUDGETS], color=C_TEAM, lw=1.7, marker="o", ms=3, label="Parallel teams")
    a.set(xlim=(10, 100), xticks=BUDGETS, ylabel="Normalized expected\nbest score")
    a.set_ylim(0.9, None)
    xs = BUDGETS[1:]
    b.plot(xs, [marg[x][0] for x in xs], color=C_SOLO, lw=1.7)
    b.plot(xs, [marg[x][1] for x in xs], color=C_TEAM, lw=1.7, marker="o", ms=3)
    b.set(xlim=(20, 100), ylim=(0, None), xticks=xs, ylabel="Score improvement\nper added agent (%)")
    for ax in (a, b):
        ax.set_xlabel("Total agents")
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    fig.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .31 / H), ncol=2, frameon=False,
               fontsize=fs["legend"], handlelength=1.8, columnspacing=1.2)
    fig.text(0.289, .12 / H, "(a) Average normalized score", ha="center", va="center", fontsize=fs["title"])
    fig.text(0.779, .12 / H, "(b) Average improvement per added agent", ha="center", va="center", fontsize=fs["title"])
    save(fig, "fig_gains")


if __name__ == "__main__":
    main()
