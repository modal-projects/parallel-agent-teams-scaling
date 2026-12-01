"""Figure 1b (fig:headline, panel b): three ways to spend a budget of B agents on four tasks, Qwen3.8-27B.
Parallel agents (expected best of B agents), one big team of B agents (mean over the graded runs of that size; B=1 is
one agent) and parallel teams of ten (expected best of B/10 teams). Two brackets at the right give the gain of
parallel teams over each baseline at the largest budget both reach (<= 100).
Panel (a) of the paper figure is a drawing of the three layouts and has no data; it is not rebuilt here."""
from ..bestofn import curve, interpolate, teams_curve
from ..data import pool, team_sizes
from ..style import C_ONE, C_SOLO, C_TEAM, FIG_PT, TEXTWIDTH_IN, save, setup, task_title

TASKS4 = ["dabic", "borden", "graph", "kda"]
XMAX = 100


def one_team_curve(task):
    """[(k, mean score of one team of k)] with k=1 the mean agent."""
    solo = pool(task)
    out = [(1, sum(solo) / len(solo))]
    for k in team_sizes(task):
        if k <= XMAX:
            r = pool(task, "forum", k)
            out.append((k, sum(r) / len(r)))
    return out


def curves(task):
    solo = [p for p in curve(pool(task)) if p[0] <= XMAX]
    teams = [p for p in teams_curve(pool(task, "forum", 10), 10) if p[0] <= XMAX]
    return solo, one_team_curve(task), teams


def gains(task):
    solo, one, teams = curves(task)
    out = {}
    for name, base in (("agents", solo), ("one big team", one)):
        n, v = base[-1]
        t = interpolate(teams, n)
        out[name] = (n, v, t, 100 * (t - v) / abs(v))
    return out


def main():
    plt = setup()
    fig, axes = plt.subplots(2, 2, figsize=(0.75 * TEXTWIDTH_IN, 0.62 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.11, right=0.8, top=0.86, bottom=0.17, wspace=0.85, hspace=0.95)
    for ax, task in zip(axes.flat, TASKS4):
        solo, one, teams = curves(task)
        ax.plot(*zip(*solo), color=C_SOLO, lw=1.6, zorder=3, label="Parallel agents")
        ax.plot(*zip(*one), color=C_ONE, lw=1.2, marker="o", ms=2.2, zorder=3, label="One big team")
        ax.plot(*zip(*teams), color=C_TEAM, lw=1.6, marker="o", ms=2.6, zorder=4, label="Parallel teams")
        ax.set_xlim(0, XMAX + 1); ax.set_xticks([1, 25, 50, 75, 100])
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
        task_title(ax, task, two_line=True)
        lo, hi = ax.get_ylim()
        for j, (name, color) in enumerate((("agents", C_SOLO), ("one big team", C_ONE))):
            n, v, t, pct = gains(task)[name]
            x = XMAX + 6 + 36 * j
            ax.plot([x, x], [v, t], color=color, lw=0.7, clip_on=False)
            for y in (v, t):
                ax.plot([x - 3, x], [y, y], color=color, lw=0.7, clip_on=False)
            ax.text(x + 2, (v + t) / 2, f"{pct:+.0f}%", color=color, fontsize=FIG_PT["annot"], va="center",
                    ha="left", clip_on=False)
            print(f"{task:7s} teams vs {name:12s} at {n:3d}: {t:7.2f} vs {v:7.2f}  {pct:+5.1f}%")
    for ax in axes[-1]:
        ax.set_xlabel("Total agents")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=1.8, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_intro_scaling")


if __name__ == "__main__":
    main()
