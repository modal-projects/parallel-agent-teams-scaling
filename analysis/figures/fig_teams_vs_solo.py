"""Figure 2 (fig:teams): expected best of N independent agents vs of N/10 teams of ten, every task, Qwen3.8-27B.
The bracket gives the teams' gain at the largest budget both curves reach (<= 100 agents)."""
from ..bestofn import curve, gain_at_largest_common_budget, teams_curve
from ..data import pool
from ..style import C_SOLO, C_TEAM, TASKS, TEXTWIDTH_IN, gap_bracket, pct_label, save, setup, task_title

NMAX = 100


def draw(ax, plt, task, solo, teams, k=10, xticks=(1, 25, 50, 75, 100), two_line=False, ms=2.6, zero_label=False):
    sc = [p for p in curve(solo) if p[0] <= NMAX]
    tc = [p for p in teams_curve(teams, k) if p[0] <= NMAX]
    ax.plot(*zip(*sc), color=C_SOLO, lw=1.5, label="Parallel agents", zorder=3)
    ax.plot(*zip(*tc), color=C_TEAM, lw=1.5, marker="o", ms=ms, label="Parallel teams", zorder=4)
    ax.set_xlim(0, NMAX + 1); ax.set_xticks(list(xticks))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
    if two_line:
        task_title(ax, task, two_line=True)
    else:
        task_title(ax, task, sub_gap=5.0, title_gap=3.5)
    n, v_solo, v_team, pct = gain_at_largest_common_budget(solo, teams, k, NMAX)
    gap_bracket(ax, NMAX + 5, v_solo, v_team, pct_label(pct) if zero_label else f"{pct:+.0f}%")
    return n, v_solo, v_team, pct


def main():
    plt = setup()
    fig, axes = plt.subplots(4, 3, figsize=(TEXTWIDTH_IN, 0.78 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.065, right=0.925, top=0.93, bottom=0.125, wspace=0.46, hspace=1.0)
    for ax, task in zip(axes.flat, TASKS):
        n, s, t, pct = draw(ax, plt, task, pool(task), pool(task, "forum", 10))
        print(f"{task:9s} at {n:3d} agents: agents {s:8.3f}  teams {t:8.3f}  {pct:+6.1f}%")
    for ax in axes.flat[len(TASKS):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Total agents", labelpad=1.5)
    axes[-2, -1].set_xlabel("Total agents", labelpad=1.5)   # the last row has an empty slot
    for ax in axes[:, 0]:
        ax.set_ylabel("Score", labelpad=2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handlelength=2.0, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_teams_vs_solo")


if __name__ == "__main__":
    main()
