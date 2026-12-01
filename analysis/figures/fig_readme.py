"""The figure at the top of the repository README: parallel teams of ten against parallel agents, Qwen3.8-27B.

Left: the two curves of Figure 3(a), the task-averaged normalized expected best score at 10 to 100 agents. Each
curve passes through its ten budget points; between them it is a monotone cubic, so it never leaves the range of
two neighbouring points.
Right: per task, the gain of ten teams of ten over the expected best of 100 parallel agents.

Writes docs/figures/teams_vs_agents_{light,dark}.svg. The files are plain SVG with system fonts (no matplotlib),
and the output is the same on every run, so a rebuild only changes them when the data changes."""
from __future__ import annotations

from math import log
from statistics import mean, median

from ..style import NAME, ROOT
from .fig_gains import BUDGETS, averages, table

OUT = ROOT.parent / "docs" / "figures"
W, H = 960, 372
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
# Ink, grid and page colours follow GitHub's two themes. Teams are navy, the colour of the logo (docs/logo), in a
# lighter step on the dark page; both steps pass the palette checks against the grey of the parallel agents.
THEMES = {
    "light": {"page": "#ffffff", "ink": "#1f2328", "ink2": "#59636e", "muted": "#818b98", "grid": "#d1d9e0",
              "team": "#29499e", "solo": "#8a8a85"},
    "dark": {"page": "#0d1117", "ink": "#f0f6fc", "ink2": "#9198a1", "muted": "#7d8590", "grid": "#3d444d",
             "team": "#4f73d6", "solo": "#8a8a85"},
}

# Left panel: the plot area, and its two scales.
X0, X1, Y_TOP, Y_BOT = 44, 344, 78, 318
V_LO, V_HI = 1.0, 1.6
# Right panel: names end at NAME_X, bars grow from ZERO_X, values end at W.
RIGHT_X, NAME_X, ZERO_X = 540, 712, 742
PX_PER_PCT, CLIP_PCT = 2.55, 60.0
ROW_Y0, ROW_DY, BAR_H = 78, 24, 10      # the rows span the left plot's height


def data():
    """(norm, gains): norm[B] = (agents, teams) averaged normalized score; gains = [(pct, task)] at 100 agents."""
    tab = table()
    norm, _, _ = averages(tab)
    gains = sorted(((100 * (tab[t][100][1] - tab[t][100][0]) / tab[t][100][0], t) for t in tab), reverse=True)
    return norm, gains


def _n(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _x(b: float) -> float:
    return X0 + (b - BUDGETS[0]) / (BUDGETS[-1] - BUDGETS[0]) * (X1 - X0)


def _y(v: float) -> float:
    return Y_BOT - (v - V_LO) / (V_HI - V_LO) * (Y_BOT - Y_TOP)


def _smooth(values: dict) -> list:
    """[(budget, value)] at every agent count from the first budget to the last: the monotone cubic through the
    budget points (Fritsch-Carlson tangents), taken against log(budget), where these curves are close to lines."""
    bs = sorted(values)
    us, ys = [log(b) for b in bs], [values[b] for b in bs]
    d = [(ys[i + 1] - ys[i]) / (us[i + 1] - us[i]) for i in range(len(bs) - 1)]
    m = [d[0]] + [0.0 if a * b <= 0 else (a + b) / 2 for a, b in zip(d, d[1:])] + [d[-1]]
    for i, di in enumerate(d):
        if di == 0:
            m[i] = m[i + 1] = 0.0
            continue
        a, b = m[i] / di, m[i + 1] / di
        if a * a + b * b > 9:
            t = 3 / (a * a + b * b) ** 0.5
            m[i], m[i + 1] = t * a * di, t * b * di
    out = []
    for i in range(len(bs) - 1):
        h = us[i + 1] - us[i]
        for b in range(bs[i], bs[i + 1] + (i == len(bs) - 2)):
            t = (log(b) - us[i]) / h
            out.append((b, (2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h * m[i]
                        + (3 * t**2 - 2 * t**3) * ys[i + 1] + (t**3 - t**2) * h * m[i + 1]))
    return out


def _pts(ps) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in ps)


def _pct(p: float) -> str:
    return f"{'+' if p >= 0 else '−'}{abs(p):.0f}%"


def _bar(x0: float, x1: float, y: float, slant_start: bool = False, slant_end: bool = False) -> str:
    """A horizontal bar from x0 to x1: square at x0, rounded at x1 (the data end). A slanted side is one face of
    the break in an off-scale bar."""
    top, bot, s = y - BAR_H / 2, y + BAR_H / 2, (1 if x1 >= x0 else -1)
    r = min(4.0, abs(x1 - x0) / 2, BAR_H / 2)
    cut = 4.0   # how far a slanted side leans
    start = f"M{_n(x0 + cut)},{_n(top)}" if slant_start else f"M{_n(x0)},{_n(top)}"
    if slant_end:
        end = f"H{_n(x1 + cut)} L{_n(x1)},{_n(bot)}"
    else:
        end = (f"H{_n(x1 - s * r)} Q{_n(x1)},{_n(top)} {_n(x1)},{_n(top + r)} V{_n(bot - r)} "
               f"Q{_n(x1)},{_n(bot)} {_n(x1 - s * r)},{_n(bot)}")
    return f"{start} {end} H{_n(x0)} Z"


def svg(theme: str) -> str:
    c = THEMES[theme]
    norm, gains = data()
    solo = [(_x(b), _y(v)) for b, v in _smooth({b: norm[b][0] for b in BUDGETS})]
    team = [(_x(b), _y(v)) for b, v in _smooth({b: norm[b][1] for b in BUDGETS})]
    o = []
    add = o.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="{FONT}" role="img" aria-labelledby="t d">')
    add("<title id=\"t\">Parallel teams of ten against parallel agents</title>")
    add(f'<desc id="d">Averaged over {len(gains)} tasks and relative to the best of 10 parallel agents, the best '
        f"score of 100 agents is {norm[100][0]:.2f} as parallel agents and {norm[100][1]:.2f} as ten teams of ten. "
        f"Per task, teams change the score at 100 agents by "
        + ", ".join(f"{_pct(p)} on {NAME[t]}" for p, t in gains) + ".</desc>")
    add("<style>")
    add(f".h{{font-size:15px;font-weight:600;fill:{c['ink']}}} .s{{font-size:12.5px;fill:{c['ink2']}}} "
        f".a{{font-size:12px;fill:{c['muted']}}} .n{{font-size:13px;fill:{c['ink2']}}} "
        f".v{{font-size:13px;font-weight:600;fill:{c['ink']};font-variant-numeric:tabular-nums}} "
        f".e{{font-size:16px;font-weight:600;fill:{c['ink']}}} "
        f".g{{stroke:{c['grid']};stroke-width:1;fill:none}}")
    add("</style>")

    # ---- left: the two curves
    add('<text class="h" x="0" y="20">Best score as agents are added</text>')
    add(f'<text class="s" x="0" y="40">Mean of {len(gains)} tasks · 1.0× = best of 10 parallel agents</text>')
    for v in (1.0, 1.2, 1.4, 1.6):
        add(f'<path class="g" d="M{X0},{_n(_y(v))} H{X1}"/>')
        add(f'<text class="a" x="{X0 - 10}" y="{_n(_y(v) + 4)}" text-anchor="end">{v:.1f}×</text>')
    for b in BUDGETS:
        add(f'<text class="a" x="{_n(_x(b))}" y="{Y_BOT + 20}" text-anchor="middle">{b}</text>')
    add(f'<text class="a" x="{_n((X0 + X1) / 2)}" y="{Y_BOT + 42}" text-anchor="middle">Total agents</text>')
    add(f'<polygon points="{_pts(team + solo[::-1])}" fill="{c["team"]}" fill-opacity="0.10"/>')
    add(f'<polyline points="{_pts(solo)}" fill="none" stroke="{c["solo"]}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"/>')
    add(f'<polyline points="{_pts(team)}" fill="none" stroke="{c["team"]}" stroke-width="2.5" '
        'stroke-linecap="round" stroke-linejoin="round"/>')
    for (x, y), key, label, value in ((solo[-1], "solo", "Parallel agents", norm[100][0]),
                                      (team[-1], "team", "Parallel teams of ten", norm[100][1])):
        add(f'<circle cx="{_n(x)}" cy="{_n(y)}" r="5.5" fill="{c[key]}" stroke="{c["page"]}" stroke-width="2"/>')
        add(f'<text class="e" x="{_n(x + 16)}" y="{_n(y + 5.5)}">{value:.2f}×</text>')
        add(f'<text class="s" x="{_n(x + 16)}" y="{_n(y + 23)}">{label}</text>')

    # ---- right: the gain per task at 100 agents
    wins = sum(p > 0 for p, _ in gains)
    add(f'<text class="h" x="{RIGHT_X}" y="20">Gain from teams at 100 agents</text>')
    add(f'<text class="s" x="{RIGHT_X}" y="40">Ten teams of ten against the best of 100 parallel agents</text>')
    y_last = ROW_Y0 + ROW_DY * (len(gains) - 1)
    add(f'<path class="g" d="M{ZERO_X},{_n(ROW_Y0 - 13)} V{_n(y_last + 13)}"/>')
    for i, (p, t) in enumerate(gains):
        y = ROW_Y0 + ROW_DY * i
        add(f'<text class="n" x="{NAME_X}" y="{_n(y + 4.5)}" text-anchor="end">{NAME[t]}</text>')
        fill = c["team"] if p >= 0 else c["solo"]
        if p > CLIP_PCT:     # off the scale: a broken bar, the value column carries the number
            end = ZERO_X + CLIP_PCT * PX_PER_PCT
            add(f'<path d="{_bar(ZERO_X, end - 26, y, slant_end=True)}" fill="{fill}"/>')
            add(f'<path d="{_bar(end - 21, end, y, slant_start=True)}" fill="{fill}"/>')
        else:
            add(f'<path d="{_bar(ZERO_X, ZERO_X + p * PX_PER_PCT, y)}" fill="{fill}"/>')
        add(f'<text class="v" x="{W}" y="{_n(y + 4.5)}" text-anchor="end">{_pct(p)}</text>')
    add(f'<text class="a" x="{RIGHT_X}" y="{Y_BOT + 42}">Teams lead on {wins} of {len(gains)} tasks · mean '
        f"{_pct(mean(p for p, _ in gains))} · median {_pct(median(p for p, _ in gains))}</text>")
    add("</svg>")
    return "\n".join(o) + "\n"


def main():
    norm, gains = data()
    print(f"100 agents: parallel agents {norm[100][0]:.3f}, parallel teams of ten {norm[100][1]:.3f}")
    for p, t in gains:
        print(f"  {p:+7.1f}%  {NAME[t]}")
    print(f"  mean {mean(p for p, _ in gains):+.1f}%  median {median(p for p, _ in gains):+.1f}%  "
          f"teams lead on {sum(p > 0 for p, _ in gains)} of {len(gains)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        path = OUT / f"teams_vs_agents_{theme}.svg"
        path.write_text(svg(theme), encoding="utf-8")
        print("wrote", path.relative_to(ROOT.parent))


if __name__ == "__main__":
    main()
