"""Appendix figure (fig:cost-all): fig_equal_dollar on the other six tasks with at least five GPT-5.6-sol runs."""
from ..style import TEXTWIDTH_IN, save, setup
from .fig_equal_dollar import draw_panel

TASKS6 = ["borden", "graph", "adplace", "moe", "actlearn", "kda"]


def main():
    plt = setup()
    fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH_IN, 0.62 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.16, wspace=0.3, hspace=0.72)
    for ax, task in zip(axes.flat, TASKS6):
        draw_panel(ax, plt, task)
    for ax in axes[:, 0]:
        ax.set_ylabel("Expected best score")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=2.0, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_equal_dollar_all")


if __name__ == "__main__":
    main()
