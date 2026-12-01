"""Task names, colours, font sizes and small drawing helpers shared by every figure.

The values match the submitted figures: Arial, horizontal light-grey grid, no top/right spines, blue for parallel
agents, coral for parallel teams, green for one big team. Font sizes are the printed sizes of the paper's figures
(7.2 pt titles, 6.7 pt labels and legends, 6.0 pt ticks, 5.6 pt annotations); a figure drawn at the text width and
shown at \\textwidth prints them at these sizes.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FIG_DIR, TAB_DIR, PREVIEW_DIR = OUT / "figures", OUT / "tables", OUT / "preview"

TEXTWIDTH_IN = 5.5          # ICLR text width in inches
PRINT_SCALE = 396 / 385     # figures are cropped to ~385 pt and shown at \textwidth (396 pt)
FIG_PT = {k: round(v / PRINT_SCALE, 2) for k, v in
          {"title": 7.2, "sub": 6.0, "label": 6.7, "tick": 6.0, "legend": 6.7, "annot": 5.6}.items()}
C_SOLO_6H = "#62A895"   # 6-hour agents in the duration figure

PRINTED_PT = {"title": 7.2, "sub": 6.0, "label": 6.7, "tick": 6.0, "legend": 6.7, "annot": 5.6}


def sizes(print_scale: float) -> dict:
    """Native font sizes for a figure printed at `print_scale` x its drawn size (included width / cropped width)."""
    return {k: round(v / print_scale, 2) for k, v in PRINTED_PT.items()}


def scaled(plt, print_scale: float) -> dict:
    """Set rc font sizes for a figure printed at `print_scale`; return the sizes."""
    s = sizes(print_scale)
    plt.rcParams.update({"font.size": s["label"], "axes.labelsize": s["label"], "xtick.labelsize": s["tick"],
                         "ytick.labelsize": s["tick"], "legend.fontsize": s["legend"], "axes.titlesize": s["title"]})
    return s


C_SOLO = "#2878B5"   # parallel agents
C_TEAM = "#E46C4C"   # parallel teams
C_ONE = "#1baf7a"    # one big team
C_ORCH = "#7b5ea7"   # orchestrated teams
C_GPT = "#62A895"    # GPT-5.6-sol
C_DS = "#7b5ea7"     # DeepSeek V4.1 Flash in the discourse figures
C_INK, C_INK2, C_GRID = "#0b0b0b", "#52514e", "#e6e5e1"

# Paper-facing task names: (category, name, benchmark). The Browser Exploit task of the paper is not part of the
# public analysis (see README), so it has no entry here.
TASK_META = {
    "dabic": ("Geophysics", "Dabic Gravity Inversion", "EdgeBench"),
    "borden": ("Hydrogeology", "Borden Source Inversion", "EdgeBench"),
    "graph": ("Machine learning", "Graph Node Classification", "EdgeBench"),
    "adplace": ("Heuristic optimization", "Ad Placement Optimization", "EdgeBench"),
    "carleson": ("Math formalization", "Carleson Formalization", "EdgeBench"),
    "moe": ("ML systems", "MoE Load Balance", "MLS-Bench"),
    "actlearn": ("Machine learning", "Active Learning", "MLS-Bench"),
    "kda": ("GPU kernel optimization", "KDA Chunk Forward", "KernelBench"),
    "mega": ("GPU kernel optimization", "Kimi-Linear Decode", "KernelBench"),
    "swinmlp": ("GPU kernel optimization", "SwinMLP BF16", "KernelBench-Verified"),
    "topopt": ("Structural design", "Multiscale Cantilever", "TopOpt"),
}
TASKS = list(TASK_META)                                  # display order, 11 tasks
NAME = {t: m[1] for t, m in TASK_META.items()}


def fmt(v: float | None, scale: float) -> str:
    """Print a score with 3 decimals on 0-1 scales, 2 below 20 and 1 above, as the paper's tables do."""
    if v is None:
        return "--"
    d = 3 if scale < 2 else (2 if scale < 20 else 1)
    return f"{v:.{d}f}"


def setup():
    """Import matplotlib headless with the paper's rc settings; return pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FIG_PT["label"], "axes.titlesize": FIG_PT["title"], "axes.labelsize": FIG_PT["label"],
        "xtick.labelsize": FIG_PT["tick"], "ytick.labelsize": FIG_PT["tick"], "legend.fontsize": FIG_PT["legend"],
        "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E5E7EB", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    })
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # no Arial on Linux: DejaVu Sans, quietly
    return plt


def discourse_style(plt):
    """The forum-discourse figures keep their original look: muted axes, full grid."""
    plt.rcParams.update({"axes.edgecolor": C_INK2, "axes.linewidth": 0.6, "xtick.color": C_INK2, "ytick.color": C_INK2,
                         "axes.labelcolor": C_INK, "text.color": C_INK, "axes.grid.axis": "both",
                         "grid.color": C_GRID, "grid.linewidth": 0.5})


def save(fig, name: str) -> None:
    """Write out/figures/<name>.pdf and a PNG preview."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=220)
    print("wrote", (FIG_DIR / f"{name}.pdf").relative_to(ROOT.parent))


def save_table(tex: str, name: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / f"{name}.tex").write_text(tex)
    print("wrote", (TAB_DIR / f"{name}.tex").relative_to(ROOT.parent))


def task_title(ax, task: str, two_line: bool = False, sub_gap: float = 4.0, title_gap: float = 3.0) -> None:
    """Bold category above "(Name, Benchmark)", centred on the panel."""
    cat, name, bench = TASK_META[task]
    sub = f"({name},\n{bench})" if two_line else f"({name}, {bench})"
    lines = 2 if two_line else 1
    ax.annotate(sub, (0.5, 1.0), xycoords="axes fraction", xytext=(0, sub_gap), textcoords="offset points",
                ha="center", va="bottom", fontsize=FIG_PT["sub"], linespacing=1.1)
    ax.set_title(cat, fontweight="bold", fontsize=FIG_PT["title"],
                 pad=sub_gap + lines * FIG_PT["sub"] * 1.2 + title_gap)


def gap_bracket(ax, x, y_lo, y_hi, label, color="black", tick=2.5, min_frac=0.03) -> None:
    """Bracket at data x between two curve ends, labelled to its right (may sit outside the axes)."""
    lo, hi = ax.get_ylim()
    if abs(y_hi - y_lo) >= min_frac * (hi - lo):
        ax.plot([x, x], [y_lo, y_hi], color=color, lw=0.6, clip_on=False, zorder=6)
        for y in (y_lo, y_hi):
            ax.plot([x - tick, x], [y, y], color=color, lw=0.6, clip_on=False, zorder=6)
    ax.text(x + tick * 1.2, (y_lo + y_hi) / 2, label, va="center", ha="left", color=color,
            fontsize=FIG_PT["annot"], clip_on=False, zorder=6)


def pct_label(pct: float) -> str:
    return "0%" if abs(pct) < 0.5 else f"{pct:+.0f}%"
