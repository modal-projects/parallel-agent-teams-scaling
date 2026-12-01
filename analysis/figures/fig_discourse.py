"""The four forum-discourse figures drawn from the frozen aggregates (data/discourse.json):

    fig_register   (fig:register)  four surface statistics of forum-10 posts by 3-hour window vs solo agents' prose
    fig_protocols  (fig:protocols) share of a run's posts carrying each coordination marker, by window
    fig_tags       (fig:tags)      the ten most frequent ALLCAPS tags per model
    fig_stance     (fig:stance)    stance toward peers in the Borden and Graph forum runs

Run one with `python -m analysis.figures.fig_discourse register` (or protocols / tags / stance); no argument draws all."""
import sys

import numpy as np
from matplotlib.lines import Line2D

from ..discourse import MODELS, WINDOW_LABELS, WINDOWS, aggregates
from ..style import C_DS, C_GRID, C_INK2, C_ONE, C_SOLO, C_TEAM, FIG_PT, TEXTWIDTH_IN, discourse_style, save, setup

C_MODEL = {"qwen": C_TEAM, "dsv41": C_DS}
PRIMED = {"WIN", "FAIL", "FAILED", "NEW"}     # written in capitals in the forum note the agents receive


def register(plt, A):
    R = A["register"]
    panels = [("stop", "stopword share"), ("num", "numeric share"), ("cpt", "characters per token"),
              ("caps_per_1k", "tags per 1k tokens")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN, 0.3 * TEXTWIDTH_IN))
    for ax, (k, title) in zip(axes, panels):
        for m, _ in MODELS:
            ax.plot(range(4), [R[m]["forum10_posts"][w][k] for w in WINDOWS], color=C_MODEL[m], marker="o", ms=3.2,
                    lw=1.2, zorder=3)
            ax.axhline(R[m]["solo_prose"][k], color=C_MODEL[m], ls=(0, (3, 2)), lw=1.0, zorder=2)
        ax.set_xticks(range(4)); ax.set_xticklabels(WINDOW_LABELS); ax.set_title(title, loc="left"); ax.margins(y=0.15)
        ax.set_xlabel("Hours into the run")
    handles = [Line2D([], [], color=C_MODEL[m], marker="o", ms=3.2, label=f"{name}, forum posts") for m, name in MODELS]
    handles.append(Line2D([], [], color=C_INK2, ls=(0, (3, 2)), label="solo agents' prose, same model"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2,
               handlelength=1.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    save(fig, "fig_register")


def protocols(plt, A):
    P = A["protocols"]
    markers = [("reserve", "CLAIM $\\rightarrow$ FIRE", C_SOLO), ("bank_peer", "bank a teammate's solution", C_TEAM),
               ("thanks", "thanks", C_ONE), ("ack", "ACK / NAK", C_DS)]
    fig, axes = plt.subplots(1, 2, figsize=(0.8 * TEXTWIDTH_IN, 0.3 * TEXTWIDTH_IN))
    for ax, (scope, title) in zip(axes, [("all", "All Qwen forum runs"), ("borden", "Qwen Borden Source Inversion runs")]):
        for k, _, c in markers:
            ax.plot(range(4), [P[w][scope]["runmean_pct"][k] for w in WINDOWS], color=c, marker="o", ms=3.2, lw=1.2)
        ax.set_xticks(range(4)); ax.set_xticklabels(WINDOW_LABELS)
        ax.set_title(f"{title} ({P['3-6h'][scope]['runs']})", loc="left")
        ax.set_xlabel("Hours into the run"); ax.margins(y=0.15)
        print(scope, "runs posting per window:", [P[w][scope]["runs"] for w in WINDOWS])
    axes[0].set_ylabel("% of a run's posts")
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ms=3.2, label=lab) for _, lab, c in markers],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0)
    save(fig, "fig_protocols")


def tags(plt, A):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN))
    for ax, (m, name) in zip(axes, MODELS):
        top = A["tags"][m]["top"][:10][::-1]
        ys = range(len(top))
        ax.barh(ys, [n for _, n in top], color=[C_GRID if t in PRIMED else C_MODEL[m] for t, _ in top],
                edgecolor=[C_MODEL[m]] * len(top), linewidth=0.6, height=0.7)
        ax.set_yticks(list(ys)); ax.set_yticklabels([t for t, _ in top], fontfamily="monospace")
        ax.set_xlabel("Posts"); ax.set_title(name, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.grid(axis="y", visible=False)
        print(name, "first tag at a median", A["tags"][m]["first_tag_h_median"], "h; majority of agents tag in",
              A["tags"][m]["runs_majority_tagging_pct"], "% of runs")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_tags")


def stance(plt, A):
    S = A["stance"]
    cats = [("agrees with a named peer", "agree_directed_pct"), ("rejects a named peer", "reject_directed_pct"),
            ("corrects itself", "retract_pct"), ("asks the team", "question_pct")]
    fig, ax = plt.subplots(figsize=(0.62 * TEXTWIDTH_IN, 0.3 * TEXTWIDTH_IN))
    y = np.arange(len(cats))[::-1]
    h = 0.36
    for i, (m, name) in enumerate(MODELS):
        vals = [S[m][k] for _, k in cats]
        yy = y + (h / 2 if i == 0 else -h / 2)
        ax.barh(yy, vals, height=h, color=C_MODEL[m], label=name)
        for a, v in zip(yy, vals):
            ax.text(v + 0.6, a, f"{v:.0f}%", va="center", fontsize=FIG_PT["annot"], color=C_INK2)
        print(f"{name}: {S[m]['posts']} posts in {S[m]['runs']} runs; agree/reject = "
              f"{S[m]['agree_directed_pct'] / S[m]['reject_directed_pct']:.1f}")
    ax.set_yticks(y); ax.set_yticklabels([c for c, _ in cats]); ax.set_xlim(0, 52); ax.set_xlabel("Share of posts (%)")
    ax.grid(axis="y", visible=False); ax.legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.97, bottom=0.2)
    save(fig, "fig_stance")


FIGS = {"register": register, "protocols": protocols, "tags": tags, "stance": stance}


def main(which=None):
    plt = setup()
    discourse_style(plt)
    A = aggregates()
    for name in which or FIGS:
        FIGS[name](plt, A)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
