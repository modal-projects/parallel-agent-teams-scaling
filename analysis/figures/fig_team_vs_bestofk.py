"""Appendix figure (fig:bestofk): one team of k (mean over team runs, min-max band) against the expected best of k
independent agents, k <= 10, on every task with a full k = 2..10 sweep, Qwen3.8-27B."""
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..bestofn import expected_best
from ..data import pool, team_sizes
from ..style import C_SOLO, C_TEAM, TASKS, TEXTWIDTH_IN, save, setup, task_title


def swept():
    return [t for t in TASKS if set(range(2, 11)) <= set(team_sizes(t))]


def main():
    plt = setup()
    names = swept()
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH_IN, 0.56 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.17, wspace=0.38, hspace=0.95)
    wins = cells = 0
    for ax, task in zip(axes.flat, names):
        solo = pool(task)
        ks = list(range(1, 11))
        ax.plot(ks, [expected_best(solo, k) for k in ks], color=C_SOLO, lw=1.5)
        xs, mu, lo, hi = [], [], [], []
        for k in [k for k in team_sizes(task) if k <= 10]:
            r = pool(task, "forum", k)
            xs.append(k); mu.append(sum(r) / len(r)); lo.append(min(r)); hi.append(max(r))
            if k < 10:
                cells += 1; wins += mu[-1] > expected_best(solo, k)
        ax.fill_between(xs, lo, hi, color=C_TEAM, alpha=0.15, linewidth=0)
        ax.plot(xs, mu, color=C_TEAM, lw=1.5, marker="o", ms=2.6)
        ax.set_xticks([1, 2, 4, 6, 8, 10]); ax.set_xlim(0.5, 10.5)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
        task_title(ax, task, two_line=True)
    print(f"tasks with a k=2..10 sweep: {names}")
    print(f"mean team of k beats the expected best of k agents in {wins} of {cells} task-and-size cells (k = 2..9)")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in list(axes[-1][:len(names) - 4]) + list(axes[0][len(names) - 4:]):
        ax.set_xlabel("Agents $k$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    handles = [Line2D([], [], color=C_SOLO, label="Parallel agents, best of $k$"),
               Line2D([], [], color=C_TEAM, marker="o", label="One team of $k$, mean"),
               Patch(color=C_TEAM, alpha=0.15, label="One team of $k$, min to max")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, columnspacing=2.0, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_team_vs_bestofk")


if __name__ == "__main__":
    main()
