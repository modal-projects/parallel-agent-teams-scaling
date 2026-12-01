"""Figure 6 (fig:theory): expected best of normal samples at equal budget, no data.
A base N(0,1) costs 1 per sample; three alternatives cost 10: a larger mean (mu=3) that wins at every budget, a
smaller mean gain (mu=1.3) that wins only at larger budgets, and a larger spread (sigma=3). A dot marks the budget
from which a cost-10 option beats the base at every larger budget."""
from ..normal_model import a
from ..style import C_SOLO, C_TEAM, save, scaled, setup

B_MAX = 200
CONFIGS = [("base", 0.0, 1.0, 1, r"$\mu=0,\ \sigma=1$, cost 1", C_SOLO),
           ("mean_large", 3.0, 1.0, 10, r"$\mu=3,\ \sigma=1$, cost 10", C_TEAM),
           ("mean_small", 1.3, 1.0, 10, r"$\mu=1.3,\ \sigma=1$, cost 10", "#2A9D6F"),
           ("std_large", 0.0, 3.0, 10, r"$\mu=0,\ \sigma=3$, cost 10", "#483E8C")]


def main():
    plt = setup()
    fs = scaled(plt, 0.806)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    fig.subplots_adjust(left=.13, right=.97, top=.96, bottom=.33)
    curves = {}
    for key, mu, sd, cost, label, color in CONFIGS:
        xs = list(range(cost, B_MAX + 1))
        ys = [mu + sd * a(b // cost) for b in xs]
        curves[key] = dict(zip(xs, ys))
        ax.step(xs, ys, where="post", color=color, lw=1.6, label=label)
    for key, mu, sd, cost, label, color in CONFIGS[1:]:
        losses = [b for b in range(cost, B_MAX + 1) if curves[key][b] <= curves["base"][b]]
        first = (max(losses) + 1) if losses else cost
        print(f"{key}: beats the base at every budget from {first}")
        if first > cost:
            ax.plot(first, curves[key][first], "o", ms=3.5, color=color, mec="white", mew=.6, zorder=6)
    ax.set(xlabel="Budget (cost units)", ylabel="Expected best score", xlim=(1, B_MAX), ylim=(-.3, 6))
    ax.set_xticks([1, 50, 100, 150, 200]); ax.set_yticks([0, 2, 4, 6])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53, .0), ncol=2, frameon=False,
               fontsize=fs["legend"], handlelength=1.9, columnspacing=1.1, handletextpad=.45)
    save(fig, "fig_normal_theory")


if __name__ == "__main__":
    main()
