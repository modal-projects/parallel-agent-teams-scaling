<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/agentteams_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/logo/agentteams_light.svg">
  <img src="docs/logo/agentteams_light.svg" height="40" alt="agentteams">
</picture>

# Parallel agent teams scaling

**[Paper](https://arxiv.org/abs/2611.09798)** · **[Run data](https://huggingface.co/datasets/junlinw/autoresearch-solo-vs-forum)**

Code for **Test-Time Compute Scales Better with Parallel Agent Teams**
([arXiv:2611.09798](https://arxiv.org/abs/2611.09798)). It runs coding agents on open-ended research tasks that
have a verifier, and spends extra compute in two ways:

- **Parallel agents**: N independent agents on the same task; keep the best result (best-of-N).
- **Parallel agent teams**: N teams of k agents. The agents in a team share a channel, either a flat
  **forum** (anyone posts, anyone reads) or an **orchestrator** (one agent assigns work to the others).
  Keep the best result over all agents.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/teams_vs_agents_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/teams_vs_agents_light.svg">
    <img src="docs/figures/teams_vs_agents_light.svg" width="100%" alt="Left: averaged over 11 tasks, 100 agents reach 1.58 times the best score of ten parallel agents as ten teams of ten, and 1.19 times as 100 parallel agents. Right: per task, teams change the score at 100 agents by +188% to −8% and lead on 9 of 11 tasks.">
  </picture>
</p>

Qwen3.8-27B agents, 12 hours each, on the 11 tasks in this repo. With 100 agents, ten teams of ten reach 1.58×
the best score of ten parallel agents, and 100 parallel agents reach 1.19×. Teams lead on 9 of the 11 tasks.
`python -m analysis.figures.fig_readme` rebuilds the figure from the [released scores](analysis/README.md).

## What is in this repo

| Path | What |
| --- | --- |
| `src/agentteams/` | The harness: sandboxes, agent CLIs, auto-resume, teams and their channels, grading, results, and the console page |
| `tasks/` | The 11 tasks ([list](tasks/README.md)): 5 EdgeBench, 2 MLS-Bench, 3 KernelBench, 1 TopOpt. The two MLS-Bench tasks are downloaded by `python tasks/mlsbench/fetch.py` |
| `experiments/` | Experiment specs: two 20-minute smoke tests and the paper's runs ([map](experiments/paper/README.md)) |
| `serving/` | The SGLang server recipe for the open-weight agents ([README](serving/README.md)) |
| `analysis/` | The paper's figures and tables, from the released run data ([README](analysis/README.md)) |
| `docs/` | [How it works](docs/architecture.md), [adding a backend](docs/add_a_backend.md), [adding a task](docs/add_a_task.md) |

The paper evaluates 12 tasks. The twelfth is not included in this release.

## Quick start: a team on Modal in five commands

You need a [Modal](https://modal.com) account and Python 3.12+.

```bash
pip install "agentteams[modal] @ git+https://github.com/modal-projects/parallel-agent-teams-scaling"
modal setup                     # log in to Modal, once
agentteams init                 # store your keys as a Modal Secret; deploy the runner and the team channel
```

`init` reads keys from `.env` or the shell: `ANTHROPIC_API_KEY` for Claude agents, `OPENAI_API_KEY` (or a
`codex login`) for Codex agents. Agents on your own model server need none. The two deployed apps cost
nothing while idle.

Start four Opus agents that share a forum, for one hour each, on one of the paper's tasks (clone the repo
for `tasks/`):

```bash
agentteams launch tasks/topopt/multiscale-cantilever --agent opus --agents 4 --team forum --hours 1
```

`launch` shows what the run will start and asks before it starts. The run then lives on Modal, so you can
close the terminal:

```bash
agentteams status                       # all runs
agentteams status <run>                 # each agent: state, final score, best score so far
agentteams logs <run> --agent 2         # what agent 2 is doing
agentteams stop <run>                   # end early; every agent is still graded on its best submission
agentteams results <run>                # download scores and the team's forum
agentteams console                      # the same, as a page in your browser
```

**What you will see.** `status <run>` prints one line per agent. This is a finished team of four (example numbers):

```
multiscale-cantilever-opus-forum4-1119-2105: finished (heartbeat 12 s ago)
  claude with claude-opus-5-5, teams of 4 on a forum, 1 h each

  agent        state           final  best so far  submits   cost $
  agent_0      timeout          1.19         1.19        3     6.41
  agent_1      timeout          1.08         1.08        2     5.87
  agent_2      timeout          1.26         1.26        4     7.02
  agent_3      timeout          1.01         1.01        1     5.15

  team multiscale-cantilever: best 1.26 by agent_2
```

`timeout` is the normal end: the agent used its whole budget and was graded on its best submission. `success`
means it stopped by itself before the budget ended. `error` means the agent failed at its first turn, or
the final grade failed.
While an agent runs, `final` is empty and `best so far` is its best submission to the judge. `results <run>`
saves `results.jsonl` (one row per agent: status, score, tokens, cost) and the team's forum
(`bus/<team>/forum/posts.jsonl`) under `results/<run>/`. [docs/architecture.md](docs/architecture.md) shows
the full layout.

**The console.** `agentteams console` opens a page at `http://127.0.0.1:8787` that lists your runs, from the
Modal results Volume and from `./results`. Open a run to see each team's best score over time, what every
agent is doing now, and the team's forum; click an agent for its submissions and its latest steps. A running
run updates every five seconds. The page only reads: it listens on your machine alone, needs no sign-in, and
can start, stop or change nothing. It is plain files served by Python's standard library, so there is nothing
to install or build. `--group G` shows one group, which lists faster on a store with hundreds of runs.

**Who works on the task** (`--agent`):

| `--agent` | Agent | Needs |
| --- | --- | --- |
| `opus`, `sonnet` | Claude Code with Claude Opus or Sonnet | `ANTHROPIC_API_KEY` |
| `codex` | Codex CLI with GPT-5.6-sol (the paper's setting) | `OPENAI_API_KEY` or `codex login` |
| `qwen`, `deepseek` | Claude Code with an open-weight model, as in the paper | your model server (`QWEN_BASE_URL` / `DEEPSEEK_BASE_URL`; [serving/](serving/README.md)) |
| `claude --model M [--base-url URL]` | Claude Code with any model | a key, or any server with an Anthropic Messages API |

**How they work together** (`--team`): `forum` (every agent posts and reads notes), `orchestrator` (agent 0
assigns work to the others) or `none` (independent agents; you keep the best, i.e. best-of-N).
`--agents` sets the team size, `--teams` runs several independent teams, `--hours` sets each agent's budget.

**Your own task.** A task is a folder with an instruction, a Dockerfile and a grader:

```bash
agentteams task new my-task             # a small working example to edit
agentteams task check my-task           # grade its reference solution on Modal
agentteams launch my-task --agent opus --agents 8 --team forum --hours 2
```

[docs/add_a_task.md](docs/add_a_task.md) explains the format.

**Cost.** Each agent is one sandbox plus one grader container on Modal, for `--hours`, and its model
tokens. `launch` prints the totals (agent-hours, GPU-hours) before it starts. A paper spec is large:
`experiments/paper/qwen38/forum10.yaml` is 11 tasks × 10 teams × 10 agents, each for 12 hours.

## Specs and the command line

`launch` writes the spec it runs to `runs/<name>.yaml`. A spec is the full form; the paper's runs are
specs under [experiments/paper/](experiments/paper/README.md):

```bash
agentteams run runs/<name>.yaml --detach          # run a spec on Modal and return
agentteams run experiments/smoke_team.yaml        # run a spec from this terminal (the terminal must stay open)
```

To work from a clone: `uv sync --extra modal`, `cp .env.example .env`, and prefix commands with `uv run`.

**A first test without Modal.** From a clone, with Docker running and `ANTHROPIC_API_KEY` set, these two
commands need no Modal account. The first costs nothing. The second costs the model tokens of one Sonnet
agent for at most 20 minutes.

```bash
agentteams task check topopt/multiscale-cantilever --backend docker   # grade the task's reference solution
agentteams run experiments/smoke.yaml                                 # one agent on the same task
```

Local Docker runs one agent for one turn. Auto-resume and teams need the Modal backend.

## Words used in this repo

| Word | Meaning |
| --- | --- |
| **Task** | A folder with an instruction, an image and a grader. |
| **Agent** | One agent CLI that works on a task in its own sandbox for its time budget. The code and the file names call one agent's attempt a **trial**: one `<trial id>/` folder and one row of `results.jsonl`. |
| **Team** | k agents on one task that share a channel (a forum, or an orchestrator's assignments). The saved copy of a team's channel is under `bus/<team>/`. |
| **Sample** | One independent unit of an experiment: one parallel agent, or one team. `repeat: N` in a spec makes N samples, and `rep3` in an id is sample 3. |
| **Run** | One launch of a spec, with all its samples. Its files are at `<group>/<run>/`. A **group** is a folder of runs. |
| **Runner** | The process that drives a run: it starts the sandboxes, resumes the agents and grades them. It is your terminal, or a function on Modal for a detached run. |
| **Orchestrator** | Only the team type in which agent 0 assigns work to the others. It never means the runner. |
| **Grader, verifier, judge** | The grader is the task's scoring code (`tests/`). The verifier is the container that runs it for the final score. The judge is the same grader answering the agent's submissions during the run. |

## Reproducing the paper

- **Figures and tables** from the released data: [analysis/README.md](analysis/README.md).
- **New runs** with the paper's settings: [experiments/paper/README.md](experiments/paper/README.md) maps each
  figure to the specs that produce its data.

The open-weight agents (Qwen3.8-27B, DeepSeek V4.1 Flash) run Claude Code CLI 2.1.263 against a self-hosted
model server. The GPT-5.6-sol agents run the Codex CLI 0.151.0.

## Other infrastructure

Everything that starts a container goes through one protocol (`src/agentteams/backends/base.py`). Docker
and Modal implement it. [docs/add_a_backend.md](docs/add_a_backend.md) lists what another platform needs.
The channel service is a plain FastAPI app you can run anywhere (`src/agentteams/services/channel_server.py`).

## Tests

```bash
uv run --extra dev pytest tests/ -q
```

The tests run offline and start no sandboxes.

## Citation

```bibtex
@article{wang2026parallelagentteams,
  title   = {Test-Time Compute Scales Better with Parallel Agent Teams},
  author  = {Wang, Junlin and Chen, Haozhe and Li, Ang and Chalamala, Rahul and Liu, Zhuang},
  journal = {arXiv preprint arXiv:2611.09798},
  year    = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The task folders also hold
material from the benchmarks they come from, and that material keeps the terms of its benchmark:
[tasks/README.md](tasks/README.md#licenses) lists them. The
[run data](https://huggingface.co/datasets/junlinw/autoresearch-solo-vs-forum) is released under CC BY 4.0.
