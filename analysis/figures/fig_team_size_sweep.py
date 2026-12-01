"""Figure 4 (fig:sweep): 100 agents spent as 100/k teams of size k, k in {1, 5, 10, 50, 100}, Qwen3.8-27B.
k=1 is parallel agents (best of the solo pool, or of all of it if it holds fewer than 100 runs); k=5, 10, 50 are the
expected best of 20, 10 and 2 teams; k=100 is one team, so its point is the mean of the graded 100-agent runs."""
from ..bestofn import at_budget, near
from ..data import pool
from ..style import C_ONE, C_SOLO, C_TEAM, FIG_PT, TEXTWIDTH_IN, save, setup, task_title

TASKS4 = ["dabic", "borden", "graph", "kda"]
N = 100


def points(task):
    pts = [(1, near(pool(task), N)[1])]
    for k in (5, 10, 50):
        v = at_budget(pool(task, "forum", k), N, k)
        if v is not None:
            pts.append((k, v))
    one = pool(task, "forum", N)
    if one:
        pts.append((N, sum(one) / len(one)))
    return pts


def main():
    plt = setup()
    H = 1.635
    fig, axes = plt.subplots(1, len(TASKS4), figsize=(TEXTWIDTH_IN, H))
    fig.subplots_adjust(left=0.1, right=0.965, top=1 - 0.50 / H, bottom=0.335 / H, wspace=0.42)
    for ax, task in zip(axes, TASKS4):
        pts = points(task)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C_TEAM, lw=1.5, zorder=2)
        for k, v in pts:
            ax.plot(k, v, marker="o", ms=3.6, color={1: C_SOLO, N: C_ONE}.get(k, C_TEAM), ls="none", zorder=3)
        print(task, " ".join(f"k={k}:{v:.2f}" for k, v in pts))
        ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 50, 100])
        ax.set_xticklabels([f"{k}\n{N // k}" for k in (1, 5, 10, 50, 100)], linespacing=1.3); ax.minorticks_off()
        ax.set_xlim(0.7, 140); ax.margins(y=0.08); ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
        task_title(ax, task, two_line=True)
    axes[0].set_ylabel("Expected best score")
    fig.canvas.draw()
    lab = axes[0].get_xticklabels()[0].get_window_extent()
    inv = fig.transFigure.inverted()
    (_, y0), (_, y1) = inv.transform((0, lab.y0)), inv.transform((0, lab.y1))
    x_left = inv.transform((lab.x0, 0))[0] - 0.012
    for frac, text in ((0.75, "Team size"), (0.25, "# Teams")):
        fig.text(x_left, y0 + frac * (y1 - y0), text, ha="right", va="center", fontsize=FIG_PT["tick"])
    save(fig, "fig_team_size_sweep")


if __name__ == "__main__":
    main()
