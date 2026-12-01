# The paper's runs

Each spec here reproduces one arm of the paper for one model, with the settings the paper used: 12-hour agents,
Claude Code (open-weight models) or the Codex CLI (GPT-5.6-sol), and the tasks' own verifiers.

| Spec | Arm | Tasks | Samples per task |
| --- | --- | --- | --- |
| `qwen38/parallel.yaml` | parallel agents | 11 | 100 agents |
| `qwen38/forum10.yaml` | flat teams of 10 | 11 | 10 teams |
| `qwen38/orchestrator10.yaml` | orchestrated teams of 10 | Borden, Dabic, Graph, KDA | 10 teams |
| `deepseek_v41_flash/parallel.yaml` | parallel agents | 7 | 100 agents |
| `deepseek_v41_flash/forum10.yaml` | flat teams of 10 | 7 | 10 teams |
| `gpt56sol/parallel.yaml` | parallel agents | 8 | 5 agents |

Run one with `agentteams run <spec> --detach` (see the top-level README). Then turn the runs into analysis rows with
`analysis/data/from_runs.py`.

Every spec except `qwen38/orchestrator10.yaml` names MLS-Bench tasks. They are downloaded, not stored in this
repository: run `python tasks/mlsbench/fetch.py` once before the first run.

**Cost.** Each spec holds every sample's sandboxes and verifiers for 12 hours, plus the model servers.
`qwen38/parallel.yaml` alone is 1,100 agents. Edit `tasks`, `repeat` and `workers` to run a slice.

## Figure and table → specs

Figure numbers follow the paper. The analysis scripts are in `analysis/figures/` ([README](../../analysis/README.md)).

| Paper | Data from |
| --- | --- |
| Fig 1b, Fig 2, Fig 3, Fig 11, Table 4 | `qwen38/parallel.yaml` + `qwen38/forum10.yaml` |
| Fig 4 (team-size sweep) | `qwen38/forum10.yaml` with other `team.size` values (below) + `qwen38/parallel.yaml` |
| Fig 5, Fig 18 (equal cost) | `gpt56sol/parallel.yaml` + the Qwen arms |
| Fig 7, Table 2 (normal model) | `qwen38/parallel.yaml` |
| Fig 8 (longer sessions) | `qwen38/parallel.yaml` on Graph, read at hour 6 and 12, + teams of 2 on Graph read at hour 6 |
| Fig 9, Fig 12 | `deepseek_v41_flash/parallel.yaml` + `deepseek_v41_flash/forum10.yaml` |
| Fig 10 | `qwen38/orchestrator10.yaml` + the Qwen arms on the same 4 tasks |
| Figs 13–16 (forum discourse) | the forum posts of the team runs (`bus/<team>/forum/posts.jsonl`) |
| Fig 17 (a team leader) | one Borden team of 5 |

## The team-size sweep (Qwen3.8-27B)

The paper ran flat teams of these sizes. Copy `qwen38/forum10.yaml`, set `team.size`, `tasks` and `repeat`:

| Team size | Tasks | Teams per task |
| --- | --- | --- |
| 2, 3, 4, 6, 7, 8, 9 | Active Learning, Ad Placement, Borden, Carleson, Dabic, Graph, MoE | 10 |
| 5 | the same 7, + KDA | 10 (20 on Borden, Dabic, Graph, KDA) |
| 16, 32 | Borden, Dabic, Graph | 4–5 |
| 50, 64, 100 | Borden, Dabic, Graph, KDA | 2 |

Teams of 50 and more start 50–100 sandboxes at once: set `team.spawn_stagger_s` to a few seconds.
