"""Figure 5 (fig:cost): expected best score against total spend on Dabic Gravity Inversion and Carleson Formalization.
Qwen3.8-27B parallel agents and parallel teams of ten priced by GPU share ($18.16 per agent-run, $21.79 on the kernel
tasks); GPT-5.6-sol parallel agents priced by their recorded tokens at list prices with the cache-write fee (the mean
over its runs on that task). The dotted line marks the price of one GPT-5.6-sol agent.
draw_panel() is shared with fig_equal_dollar_all (Appendix: the other six tasks with at least five GPT-5.6-sol runs)."""
from matplotlib.ticker import FuncFormatter

from ..cost import gpu_usd_per_agent, mean, spend_curve, token_usd
from ..data import GPT, QWEN, pool, select
from ..style import C_GPT, C_SOLO, C_TEAM, FIG_PT, TEXTWIDTH_IN, save, setup, task_title

LABELS = ("Qwen3.8-27B parallel agents", "Qwen3.8-27B parallel teams", "GPT-5.6-sol parallel agents")


def gpt_usd_per_agent(task):
    return mean(token_usd(s, GPT) for s in select(task, model=GPT))


def curves(task):
    gpu = gpu_usd_per_agent(task)
    gpt_unit = gpt_usd_per_agent(task)
    return (spend_curve(pool(task, model=QWEN), gpu), spend_curve(pool(task, "forum", 10), 10 * gpu),
            spend_curve(pool(task, model=GPT), gpt_unit), gpt_unit)


def draw_panel(ax, plt, task):
    q, t, g, unit = curves(task)
    ax.plot(*zip(*q), color=C_SOLO, lw=1.5, label=LABELS[0], zorder=3)
    ax.plot(*zip(*t), color=C_TEAM, lw=1.5, marker="o", ms=2.8, label=LABELS[1], zorder=4)
    ax.plot(*zip(*g), color=C_GPT, lw=1.5, marker="s", ms=2.8, label=LABELS[2], zorder=4)
    ax.axvline(unit, color="black", lw=0.6, ls=":", zorder=1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
    ax.set_xlim(0, max(q[-1][0], t[-1][0], g[-1][0]) * 1.03)
    ax.annotate("One GPT-5.6-sol\nagent", (unit, ax.get_ylim()[0]), textcoords="offset points", xytext=(3, 3),
                fontsize=FIG_PT["annot"], ha="left", va="bottom")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_xlabel("Total spend (USD)")
    task_title(ax, task)


def main():
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 0.345 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.82, bottom=0.32, wspace=0.22)
    for ax, task in zip(axes, ["dabic", "carleson"]):
        draw_panel(ax, plt, task)
    axes[0].set_ylabel("Expected best score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=2.0, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_equal_dollar")


if __name__ == "__main__":
    main()
