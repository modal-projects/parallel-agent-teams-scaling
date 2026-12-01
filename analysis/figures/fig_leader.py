"""Appendix figure (fig:leader): team best score over the Borden Source Inversion forum-5 run f (judge log), with the
leader's numbered behaviours at the hour of the quoted post, the hours in which agent_2 posts coordination shaded, and
agent_4's hold interval darker. Input: data/leader_run.json (from the public dataset; post ids and times only)."""
from ..discourse import leader_run
from ..style import C_INK, C_INK2, C_TEAM, FIG_PT, TEXTWIDTH_IN, discourse_style, save, setup

EVENTS = [(1, "p00022"), (2, "p00023"), (3, "p00029"), (4, "p00088"), (5, "p00106"), (6, "p00205")]
TAKE, LAST, HOLD, RESUME = "p00022", "p00280", "p00205", "p00238"


def main():
    posts, curve = leader_run()
    best_at = lambda h: max([v for t, v, _ in curve if t <= h] or [0])
    print(f"team best when agent_2 takes charge ({posts[TAKE]:.2f} h): {best_at(posts[TAKE]):.1f}; at its last post "
          f"({posts[LAST]:.2f} h): {best_at(posts[LAST]):.1f}; at the end: {curve[-1][1]:.2f}; curve starts at {curve[0][1]}")
    plt = setup()
    discourse_style(plt)
    fig, ax = plt.subplots(figsize=(0.85 * TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN))
    xs = [t for t, _, _ in curve] + [12.0]
    ys = [v for _, v, _ in curve] + [curve[-1][1]]
    ax.step(xs, ys, where="post", color=C_INK, lw=1.1, zorder=3)
    ax.axvspan(posts[TAKE], posts[LAST], color=C_TEAM, alpha=0.08, lw=0, zorder=1)
    ax.axvspan(posts[HOLD], posts[RESUME] + 0.05, color=C_INK2, alpha=0.18, lw=0, zorder=1)
    for x, lab in [(posts[TAKE] / 2, "peers explore"), ((posts[TAKE] + posts[LAST]) / 2, "agent_2 posts coordination"),
                   ((posts[LAST] + 12) / 2, "after agent_2's last post")]:
        ax.text(x, 77.2, lab, ha="center", va="bottom", fontsize=FIG_PT["annot"], color=C_INK2)
    ax.text((posts[HOLD] + posts[RESUME]) / 2, 51, "agent_4 on hold", ha="center", va="bottom",
            fontsize=FIG_PT["annot"], color=C_INK2)
    stack, last = 0, -9.0
    for n, pid in EVENTS:
        h = posts[pid]; y = best_at(h)
        stack = stack + 1 if h - last < 0.6 else 0
        last = h
        ax.plot([h], [y], marker="o", ms=3, color=C_TEAM, zorder=4)
        ax.annotate(str(n), (h, y), textcoords="offset points", xytext=(0, 10 + 11 * stack), ha="center", va="center",
                    fontsize=5.5, color="white", zorder=5, bbox=dict(boxstyle="circle,pad=0.25", fc=C_TEAM, ec="none"),
                    arrowprops=dict(arrowstyle="-", color=C_TEAM, lw=0.5, shrinkA=0, shrinkB=3))
    ax.set_xlim(0, 12); ax.set_ylim(50, 80); ax.set_xticks(range(0, 13, 2)); ax.set_yticks([50, 55, 60, 65, 70, 75])
    ax.set_xlabel("Hours into the run"); ax.set_ylabel("Team best score")
    fig.tight_layout()
    save(fig, "fig_leader")


if __name__ == "__main__":
    main()
