"""Figure 9 (fig:deepseek-row): fig_deepseek on Borden Source Inversion, Graph Node Classification and KDA Chunk
Forward in one row. (The paper's row adds the Browser Exploit task, which the public analysis leaves out.)"""
from ..style import TEXTWIDTH_IN, save, setup
from .fig_deepseek import panels

TASKS3 = ["borden", "graph", "kda"]


def main():
    plt = setup()
    fig, axes = plt.subplots(1, 3, figsize=(0.78 * TEXTWIDTH_IN, 0.34 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.1, right=0.93, top=0.75, bottom=0.31, wspace=0.62)
    panels(TASKS3, plt, axes)
    for ax in axes:
        ax.set_xlabel("Total agents")
    axes[0].set_ylabel("Score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handlelength=2.0, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_deepseek_row")


if __name__ == "__main__":
    main()
