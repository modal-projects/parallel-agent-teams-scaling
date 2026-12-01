"""Figure 8 (fig:duration): longer sessions on Graph Node Classification, Qwen3.8-27B. Two PDFs.
fig_duration_scaling: expected best score against agent-hours for 12-hour agents (12 agent-hours each), 6-hour agents
(6 each) and teams of two read at hour 6 (12 each). fig_duration_dist: their score distributions with normal fits.
Every run was scheduled for 12 hours; "6-hour" scores are each run's best dev-judge score by hour 6
(data/checkpoints.csv). A pool smaller than the budget buys is not extended: the x-axis ends where the smallest
pool (ten teams, 120 agent-hours) ends."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..bestofn import expected_best
from ..data import pool
from ..normal_model import a, fit
from ..style import C_SOLO, C_SOLO_6H, C_TEAM, save, scaled, setup

ARMS = [  # key, label, colour, pool, cost in agent-hours
    ("team2_6h", "Parallel team of 2 (6h)", C_TEAM, lambda: pool("graph", "forum", 2, measure="checkpoint", hours=6), 12),
    ("solo_6h", "Parallel agent (6h)", C_SOLO_6H, lambda: pool("graph", measure="checkpoint", hours=6), 6),
    ("solo_12h", "Parallel agent (12h)", C_SOLO, lambda: pool("graph", measure="checkpoint", hours=12), 12),
]


def main():
    pools = {k: (f(), c) for k, _, _, f, c in ARMS}
    B = min(len(v) * c for v, c in pools.values())
    for k, (v, c) in pools.items():
        mu, sd = fit(v)
        m = B // c
        print(f"{k:9s} n={len(v):3d} mean {mu:6.2f} sd {sd:5.2f} | at {B} agent-hours: measured "
              f"{expected_best(v, min(m, len(v))):6.2f}, normal fit {mu + sd * a(m):6.2f}")
    print(f"better of two 6-hour agents: {expected_best(pools['solo_6h'][0], 2):.2f}")

    plt = setup()
    fs = scaled(plt, 0.782)
    H = 1.98
    fig, ax = plt.subplots(figsize=(3.5, H))
    fig.subplots_adjust(left=.17, right=.97, top=1 - .10 / H, bottom=.80 / H)
    for key, label, color, _, cost in ARMS:
        v = pools[key][0]
        xs = list(range(cost, B + 1))
        ax.step(xs, [expected_best(v, min(b // cost, len(v))) for b in xs], where="post", color=color, lw=1.6, label=label)
    ax.set(xlabel="Budget (agent-hours)", ylabel="Expected best score", xlim=(6, B))
    ax.set_xticks([12, 36, 60, 84, 108, 120] if B == 120 else plt.MaxNLocator(5).tick_values(6, B))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    h, l = ax.get_legend_handles_labels()
    fig.legend([h[i] for i in (0, 2, 1)], [l[i] for i in (0, 2, 1)], loc="lower center", bbox_to_anchor=(.51, .0),
               ncol=2, frameon=False, fontsize=fs["legend"], handlelength=1.5, columnspacing=1.2, handletextpad=.45)
    save(fig, "fig_duration_scaling")

    fig, ax = plt.subplots(figsize=(3.5, H))
    fig.subplots_adjust(left=.17, right=.97, top=1 - .10 / H, bottom=.80 / H)
    x = np.linspace(0, 100, 1001)
    handles = []
    for key, label, color, _, _ in ARMS:
        v = np.asarray(pools[key][0])
        mu, sd = fit(v)
        ax.hist(v, bins=np.linspace(0, 90, 13 if key == "team2_6h" else 37), density=True, color=color, alpha=.09,
                edgecolor="white", linewidth=.35)
        style = (0, (4, 2.5)) if key == "solo_6h" else "-"
        ax.plot(x, np.exp(-.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=color, lw=1.9, ls=style,
                zorder=7 if key == "solo_6h" else 5)
        handles.append(Line2D([], [], color=color, lw=1.9, ls=style, label=label))
    ax.set(xlabel="Score", ylabel="Probability density", xlim=(0, 100), xticks=[0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_locator(plt.MaxNLocator(5)); ax.set_ylim(0, ax.get_ylim()[1] * 1.27)
    ax.legend(handles=[Patch(facecolor="#777777", alpha=.25, edgecolor="none", label="Histogram"),
                       Line2D([], [], color="black", lw=1.6, label="Normal fit")],
              loc="upper left", ncol=2, frameon=False, fontsize=fs["legend"], handlelength=2, columnspacing=1)
    fig.legend(handles=[handles[i] for i in (0, 2, 1)], loc="lower center", bbox_to_anchor=(.51, .0), ncol=2,
               frameon=False, fontsize=fs["legend"], handlelength=1.5, columnspacing=1.2, handletextpad=.45)
    save(fig, "fig_duration_dist")


if __name__ == "__main__":
    main()
