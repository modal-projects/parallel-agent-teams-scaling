#!/usr/bin/env bash
# Rebuild every figure and table of the paper from analysis/data, then check the numbers against the paper.
#
#   bash analysis/run_all.sh                          # from the repository root
#   bash analysis/run_all.sh --report-data FILE       # also compare every pool with the authors' report export
#
# Needs Python >= 3.10 with numpy and matplotlib. If `uv` is installed the script uses it to supply both;
# otherwise it uses `python3` as is. Output: analysis/out/{figures,tables}, numbers.json, numbers.txt, verification.md.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  PY=(uv run --no-project --with "numpy>=1.24" --with "matplotlib>=3.7" python3)
else
  PY=(python3)
fi

FIGURES=(
  fig_intro_scaling fig_teams_vs_solo fig_gains fig_team_size_sweep fig_equal_dollar fig_normal_theory
  fig_normal_fit tab_normal_gain tab_an fig_duration fig_deepseek_row fig_orchestrator fig_team_vs_bestofk
  tab_k10 fig_deepseek fig_discourse fig_leader fig_equal_dollar_all fig_readme
)
for m in "${FIGURES[@]}"; do
  echo "== $m"
  "${PY[@]}" -m "analysis.figures.$m"
done

echo "== numbers"
mkdir -p analysis/out
"${PY[@]}" -m analysis.figures.numbers > analysis/out/numbers.txt
echo "== check against the paper"
"${PY[@]}" -m analysis.check_paper "$@"
