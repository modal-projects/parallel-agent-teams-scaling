"""Appendix figure (fig:deepseek): Figure 2 repeated with DeepSeek V4.1 Flash on every task it ran (Browser Exploit
excluded): parallel agents vs parallel teams of ten, bracket = the teams' gain at the largest budget both reach."""
from ..data import DEEPSEEK, pool, tasks
from ..style import TEXTWIDTH_IN, save, setup
from .fig_teams_vs_solo import draw


def panels(names, plt, axes):
    for ax, task in zip(axes, names):
        n, s, t, pct = draw(ax, plt, task, pool(task, model=DEEPSEEK), pool(task, "forum", 10, model=DEEPSEEK),
                            xticks=(1, 50, 100), two_line=True, ms=2.4, zero_label=True)
        print(f"{task:9s} at {n:3d} agents: agents {s:8.3f}  teams {t:8.3f}  {pct:+6.1f}%")


def main():
    plt = setup()
    names = tasks(DEEPSEEK)
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH_IN, 0.5 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.06, right=0.945, top=0.86, bottom=0.17, wspace=0.55, hspace=1.1)
    panels(names, plt, axes.flat)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in list(axes[-1][:len(names) - 4]) + list(axes[0][len(names) - 4:]):
        ax.set_xlabel("Total agents", labelpad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score", labelpad=2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handlelength=2.0, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_deepseek")


if __name__ == "__main__":
    main()
