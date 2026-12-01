"""Figure 7 (fig:normal-fit): the statistical model on Graph Node Classification, Qwen3.8-27B.
Left: score distribution of one agent and of one team of ten with their normal fits. Right: predicted
(mu + sigma*a_N, solid) and measured (exact expected best, dotted) best score against the budget in agents.
The paper figure also shows the Browser Exploit task; the public version shows Graph Node Classification only."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..bestofn import expected_best
from ..data import pool
from ..normal_model import fit, predict
from ..style import C_SOLO, C_TEAM, save, scaled, setup

TASK = "graph"


def main():
    plt = setup()
    fs = scaled(plt, 0.744)
    solo, teams = np.asarray(pool(TASK)), np.asarray(pool(TASK, "forum", 10))
    B = min(100, 10 * len(teams))     # the budget of the table's "gain at 100 agents"
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.75, 3.1))
    fig.subplots_adjust(left=.14, right=.97, top=.80, bottom=.36, wspace=.45)
    low = min(min(v.min(), v.mean() - 3.5 * v.std()) for v in (solo, teams))
    high = max(max(v.max(), v.mean() + 3.5 * v.std()) for v in (solo, teams))
    xx = np.linspace(low, high, 800)
    for values, k, color, nbins in ((solo, 1, C_SOLO, 37), (teams, 10, C_TEAM, 13)):
        mu, sd = fit(values)
        left.hist(values, bins=np.linspace(values.min(), values.max(), nbins), density=True, color=color, alpha=.26,
                  edgecolor="white", linewidth=.35)
        left.plot(xx, np.exp(-.5 * ((xx - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=color, lw=1.5)
        budgets = list(range(k, B + 1))
        right.step(budgets, [predict(mu, sd, b, k) for b in budgets], where="post", color=color, lw=1.5)
        right.step(budgets, [expected_best(values, min(b // k, len(values))) for b in budgets], where="post",
                   color=color, lw=1.7, ls=":")
        print(f"{'agent' if k == 1 else 'team of ten'}: n={len(values)} mu={mu:.2f} sigma={sd:.2f}; at {B} agents "
              f"predicted {predict(mu, sd, B, k):.2f}, measured {expected_best(values, min(B // k, len(values))):.2f}")
    left.set(xlabel="Score", ylabel="Probability density", xlim=(low, high), xticks=[0, 50, 100])
    right.set(xlabel="Total agents", ylabel="Expected best score", xlim=(1, B))
    for ax in (left, right):
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    fig.text(.55, .94, "Machine learning", ha="center", fontsize=fs["title"], fontweight="bold")
    fig.text(.55, .88, "(Graph Node Classification, EdgeBench)", ha="center", fontsize=fs["sub"])
    fig.legend(handles=[Patch(facecolor=C_SOLO, label="One agent"), Patch(facecolor=C_TEAM, label="One team of 10"),
                        Line2D([], [], color="black", lw=1.5, label="Predicted by normal fit"),
                        Line2D([], [], color="black", lw=1.7, ls=":", label="Measured")],
               loc="lower center", bbox_to_anchor=(.53, .0), ncol=2, frameon=False, fontsize=fs["legend"],
               handlelength=2, columnspacing=1.5)
    save(fig, "fig_normal_fit")


if __name__ == "__main__":
    main()
