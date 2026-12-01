"""Figure 10 (fig:orch): parallel agents, parallel flat teams of ten and parallel orchestrated teams of ten (one agent
assigns the work, nine work), Qwen3.8-27B. The bracket gives the orchestrated teams' difference from flat teams at the
largest budget both reach. Dabic Gravity Inversion is left out (its evaluator often crashed in orchestrated runs), as
in the paper; the paper's fourth panel is the Browser Exploit task, which the public analysis leaves out."""
from matplotlib.lines import Line2D

from ..bestofn import curve, teams_curve
from ..data import pool
from ..style import C_ORCH, C_SOLO, C_TEAM, TEXTWIDTH_IN, gap_bracket, pct_label, save, setup, task_title

TASKS3 = ["borden", "graph", "kda"]
K, NMAX = 10, 100


def main():
    plt = setup()
    fig, axes = plt.subplots(1, len(TASKS3), figsize=(0.78 * TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN))
    fig.subplots_adjust(left=0.1, right=0.93, top=0.76, bottom=0.3, wspace=0.62)
    for ax, task in zip(axes, TASKS3):
        sc = [p for p in curve(pool(task)) if p[0] <= NMAX]
        tc = [p for p in teams_curve(pool(task, "forum", K), K) if p[0] <= NMAX]
        oc = [p for p in teams_curve(pool(task, "orch", K), K) if p[0] <= NMAX]
        ax.plot(*zip(*sc), color=C_SOLO, lw=1.5, zorder=3)
        ax.plot(*zip(*tc), color=C_TEAM, lw=1.5, marker="o", ms=2.4, zorder=4)
        ax.plot(*zip(*oc), color=C_ORCH, lw=1.5, marker="s", ms=2.2, zorder=4)
        ax.set_xlim(0, NMAX + 1); ax.set_xticks([1, 50, 100])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
        task_title(ax, task, two_line=True)
        ax.set_xlabel("Total agents")
        n = min(tc[-1][0], oc[-1][0]); v_flat, v_orch = dict(tc)[n], dict(oc)[n]
        pct = 100 * (v_orch - v_flat) / abs(v_flat)
        gap_bracket(ax, NMAX + 6, v_orch, v_flat, pct_label(pct), min_frac=0.0)
        so = dict(sc)
        flat_runs = pool(task, "forum", K)
        print(f"{task:7s} orchestrated: one team {oc[0][1]:6.2f}, best of {len(oc)} {oc[-1][1]:6.2f} | flat: one team "
              f"{tc[0][1]:6.2f} (mean of {len(flat_runs)}), best of {len(tc)} {tc[-1][1]:6.2f} | at {n}: {pct:+.1f}% | "
              f"below agents everywhere {all(v < so[x] for x, v in oc if x in so)}, "
              f"below flat everywhere {all(v < dict(tc)[x] for x, v in oc if x in dict(tc))}")
    axes[0].set_ylabel("Score")
    handles = [Line2D([], [], color=C_SOLO, lw=1.5, label="Parallel agents"),
               Line2D([], [], color=C_TEAM, lw=1.5, marker="o", ms=2.6, label="Parallel flat teams"),
               Line2D([], [], color=C_ORCH, lw=1.5, marker="s", ms=2.4, label="Parallel orchestrated teams")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handlelength=2.0, columnspacing=1.5,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_orchestrator")


if __name__ == "__main__":
    main()
