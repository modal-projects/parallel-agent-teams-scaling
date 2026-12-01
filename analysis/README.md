# Analysis: rebuild the paper's figures and tables

This directory rebuilds the figures and tables of *Test-Time Compute Scales Better with Parallel Agent Teams*
([arXiv:2611.09798](https://arxiv.org/abs/2611.09798))
from per-run scores that anyone can download or read here.

**The public figures cover 11 of the paper's 12 tasks.** The Browser Exploit task is left out of the data, the
figures and the tables. Every count, average and panel here is over the other 11 tasks.

## Run it

```bash
bash analysis/run_all.sh                 # from the repository root, about 20 s
```

You need Python 3.10 or newer with `numpy` and `matplotlib`. If [`uv`](https://docs.astral.sh/uv/) is installed,
the script uses it to supply both. Otherwise install them and the script uses `python3`.

Output goes to `analysis/out/`:

* `figures/*.pdf`: the figures, sized for the paper's text width (PNG previews in `preview/`)
* `tables/*.tex`: the LaTeX tables
* `numbers.json` and `numbers.txt`: every number the text cites
* `verification.md`: each printed number of the paper next to the rebuilt one, with the cause of any difference

One script draws one figure. To redraw one, run its module, for example
`python -m analysis.figures.fig_teams_vs_solo`.

## Paper figure or table → script → output

Scripts are in `analysis/figures/`. Outputs are in `analysis/out/figures/` unless they are tables.

| paper | content | script | output | differs from the paper |
|---|---|---|---|---|
| Figure 1a | three ways to spend agents (drawing) | none | not rebuilt | |
| Figure 1b | agents, one big team, parallel teams on 4 tasks | `fig_intro_scaling.py` | `fig_intro_scaling.pdf` | |
| Figure 2 | parallel agents vs parallel teams of ten | `fig_teams_vs_solo.py` | `fig_teams_vs_solo.pdf` | 11 panels |
| Table 1 | the 12 tasks | none | static text in the paper | |
| Figure 3 | averages over tasks: normalized score, team gain | `fig_gains.py` | `fig_gains.pdf` | average over 11 tasks |
| Figure 4 | 100 agents as 100/k teams of size k | `fig_team_size_sweep.py` | `fig_team_size_sweep.pdf` | mean of all runs at each size (see below) |
| Figure 5 | equal dollars vs GPT-5.6-sol, 2 tasks | `fig_equal_dollar.py` | `fig_equal_dollar.pdf` | |
| Figure 6 | best-of-N of normal samples (no data) | `fig_normal_theory.py` | `fig_normal_theory.pdf` | |
| Figure 7 | normal fit vs measured curves | `fig_normal_fit.py` | `fig_normal_fit.pdf` | Graph only |
| Table 2 | the normal model on every task | `tab_normal_gain.py` | `tables/tab_normal_gain.tex` | 11 rows, main pools |
| Figure 8 | 12-hour agents vs teams of two 6-hour agents | `fig_duration.py` | `fig_duration_scaling.pdf`, `fig_duration_dist.pdf` | 100-agent cohort |
| Figure 9 | DeepSeek V4.1 Flash, 3 tasks | `fig_deepseek_row.py` | `fig_deepseek_row.pdf` | 3 panels |
| Figure 10 | orchestrated vs flat teams | `fig_orchestrator.py` | `fig_orchestrator.pdf` | 3 panels |
| Table 3 | exact and approximate a_N | `tab_an.py` | `tables/tab_an.tex` | |
| Figure 11 | one team of k vs best of k agents | `fig_team_vs_bestofk.py` | `fig_team_vs_bestofk.pdf` | 7 panels |
| Table 4 | one team, 5 and 10 teams vs best-of-N agents | `tab_k10.py` | `tables/tab_k10.tex` | 11 rows |
| Figure 12 | DeepSeek V4.1 Flash, every task | `fig_deepseek.py` | `fig_deepseek.pdf` | 7 panels |
| Figure 13 | protocol markers by window | `fig_discourse.py` | `fig_protocols.pdf` | frozen aggregates |
| Figure 14 | register of forum posts | `fig_discourse.py` | `fig_register.pdf` | frozen aggregates |
| Figure 15 | top ALLCAPS tags | `fig_discourse.py` | `fig_tags.pdf` | frozen aggregates |
| Figure 16 | stance toward peers | `fig_discourse.py` | `fig_stance.pdf` | frozen aggregates |
| Figure 17 | the emergent-leader run | `fig_leader.py` | `fig_leader.pdf` | |
| Figure 18 | equal dollars, the other 6 tasks | `fig_equal_dollar_all.py` | `fig_equal_dollar_all.pdf` | |
| numbers in the text | | `numbers.py` | `numbers.json`, `numbers.txt` | |
| not in the paper | the figure in the repository README | `fig_readme.py` | `docs/figures/teams_vs_agents_{light,dark}.svg` | |
| check | paper vs rebuild | `../check_paper.py` | `verification.md` | |

Notes on the last column:

* **Panels and rows.** The paper's Figures 7, 9 and 10 have a Browser Exploit panel, and Figures 2, 11 and 12 and
  Tables 2 and 4 have a Browser Exploit panel or row. They are gone here.
* **Figure 4.** At each team size the rebuild plots the mean over all graded runs of that size. The paper's figure
  plots one run at 100 members and the KDA agents before the grader v2.1 regrade. The paper's appendix text quotes
  the mean (27.5 on Dabic).
* **Table 2 and Figure 8.** The rebuild uses the main solo pools. The paper used earlier cohorts for these two (see
  `data/provenance.md`, section 5).
* **Figures 13 to 16.** These figures read `data/discourse.json`, the authors' aggregates of the forum posts. The
  per-post pipeline that computes them is not in this package yet.

## How the rebuild compares with the paper

`run_all.sh` ends with `check_paper.py`, which writes `out/verification.md`. It checks 245 printed values: 147 match
at the paper's printed precision, and 98 differ. Each difference has one of these causes:

| code | cause |
|---|---|
| X | Browser Exploit is left out: counts are out of 11 tasks, averages run over 11 tasks |
| S | 1 to 4 top-up agents joined most solo pools after the paper's tables were made |
| M | the MoE Load Balance full-budget re-run replaced 82 solo agents after the paper's tables were made |
| R | rounding in the paper (a value copied from a 2-decimal number, or truncated) |
| N | the paper's normal-model table used an earlier per-agent cohort |
| D | the paper's longer-sessions cohort had 101 agents, the rebuild 100 |
| F | Figure 4 plots one run at 100 members in the paper, the mean of all runs here |
| C | the paper's token-cost range priced the first Carleson pool, the rebuild the offline re-run |
| T | no script survives for the paper's member-to-agent token ratio |

With `--report-data FILE` the check also compares every pool with an export of the authors' scaling report. That
file is not public.

## Package layout

| file | what it does |
|---|---|
| `data.py` | the one loader: `pool(task, arm, k, model)` gives the scores that best-of-N draws from |
| `bestofn.py` | expected best of N from a pool of L runs (exact average over all N-subsets), and the curve for teams |
| `normal_model.py` | expected maximum a_N of N standard normals, the normal fit, Shapiro-Wilk W |
| `cost.py` | dollar cost per run: GPT-5.6-sol and Qwen3.8-27B tokens at list prices, Qwen3.8-27B GPU share |
| `discourse/` | reads the discourse aggregates and the leader-run judge log |
| `style.py` | the paper's sizes, fonts and colours; task names |
| `figures/` | one script per figure or table, plus `numbers.py` |
| `check_paper.py` | the comparison with the paper |
| `data/` | the inputs, `from_hf.py` (rebuilds or checks them from Hugging Face) and `provenance.md` |

## Data

`data/samples.csv` has one row per independent agent or team run: model, task, arm, team size, final score and
token usage. All 2,740 rows come from the Hugging Face dataset
[`junlinw/autoresearch-solo-vs-forum`](https://huggingface.co/datasets/junlinw/autoresearch-solo-vs-forum).
`data/provenance.md` gives the dataset revision, the selection rules and the checks. To check every row yourself
(needs `huggingface_hub`, about 6 MB):

```bash
python analysis/data/from_hf.py check
```

## Your own runs

`analysis/data/from_runs.py` turns run directories written by `agentteams` into rows of the `samples.csv` format,
with the same selection rules as the paper's data:

```bash
python analysis/data/from_runs.py results/paper/<run> [more run dirs] > mine.csv
```

Download a run from the Modal results Volume first (`modal volume get agentteams-results <group>/<run> results/`).
