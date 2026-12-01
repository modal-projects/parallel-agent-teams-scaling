"""The README figure and its caption come from analysis/data. These tests keep the committed SVGs and the numbers
in the README text in step with the data and the script (analysis/figures/fig_readme.py)."""
import re
import sys
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parents[1]


def _fig():
    sys.path.insert(0, str(REPO))
    try:
        from analysis.figures import fig_readme
    finally:
        sys.path.remove(str(REPO))
    return fig_readme


def test_committed_svgs_match_the_script():
    fig = _fig()
    for theme in fig.THEMES:
        path = fig.OUT / f"teams_vs_agents_{theme}.svg"
        assert path.read_text(encoding="utf-8") == fig.svg(theme), \
            f"{path.name} is stale: run `python -m analysis.figures.fig_readme`"


def test_readme_shows_both_themes_and_the_current_numbers():
    fig = _fig()
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for theme in fig.THEMES:
        assert f"docs/figures/teams_vs_agents_{theme}.svg" in readme
    norm, gains = fig.data()
    wins = sum(p > 0 for p, _ in gains)
    caption = readme[readme.index("</picture>"):readme.index("## What is in this repo")]
    for text in (f"reach {norm[100][1]:.2f}×", f"reach {norm[100][0]:.2f}×", f"lead on {wins} of the {len(gains)} tasks"):
        assert text in caption, text


def test_every_image_the_readme_shows_is_in_the_repo():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    paths = re.findall(r'(?:src|srcset)="([^"]+)"', readme)
    assert "docs/logo/agentteams_light.svg" in paths and "docs/logo/agentteams_dark.svg" in paths
    for path in paths:
        assert (REPO / path).is_file(), path


def test_figure_prints_the_numbers_it_draws():
    fig = _fig()
    norm, gains = fig.data()
    svg = fig.svg("light")
    for text in (f">{norm[100][0]:.2f}×<", f">{norm[100][1]:.2f}×<", f"mean {fig._pct(mean(p for p, _ in gains))}",
                 f"median {fig._pct(median(p for p, _ in gains))}"):
        assert text in svg, text
    assert svg.count('class="v"') == len(gains)              # one value per task
    assert all(f">{fig.NAME[t]}<" in svg for _, t in gains)


def test_curves_pass_through_the_budget_points_and_only_rise():
    fig = _fig()
    norm, _ = fig.data()
    for k in (0, 1):
        smooth = dict(fig._smooth({b: norm[b][k] for b in fig.BUDGETS}))
        assert all(abs(smooth[b] - norm[b][k]) < 1e-9 for b in fig.BUDGETS)
        values = [smooth[b] for b in range(fig.BUDGETS[0], fig.BUDGETS[-1] + 1)]
        assert all(b > a for a, b in zip(values, values[1:]))
