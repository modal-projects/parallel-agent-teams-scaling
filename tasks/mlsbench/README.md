# MLS-Bench tasks

The paper uses two tasks from [MLS-Bench](https://github.com/Imbernoulli/MLS-Bench):
`mlsbench/mlsys-moe-load-balance` and `mlsbench/ml-active-learning`. MLS-Bench publishes no license, so its
files are not stored in this repository. Download them once:

```bash
python tasks/mlsbench/fetch.py
```

The script needs git 2.25 or newer and access to github.com. It takes a few seconds and writes about 2 MB
into `tasks/mlsbench/ml-active-learning/` and `tasks/mlsbench/mlsys-moe-load-balance/`. Both folders are in
`.gitignore`.

## What the script does

1. It downloads the two tasks from MLS-Bench at one fixed commit (`cfd57a7`, 2026-08-14), in the form
   MLS-Bench's own Harbor adapter renders them (`harbor/tasks/mls-bench__<task>/`).
2. It makes the four changes the harness needs:

   | File | Change | Where the change is kept |
   | --- | --- | --- |
   | `task.toml` | The task id, the one file that is graded, a 12-hour agent budget, the verifier's size | `TASK_TOML` in `fetch.py` |
   | `environment/Dockerfile` | The base image by digest, then the lines that install Node for the agent CLI | `TASKS` in `fetch.py`, `_harness/Dockerfile.tail` |
   | `environment/docker-compose.yaml` | Written for this repository | `_harness/docker-compose.yaml` |
   | `resume_prompt.md` | Written for this repository | `_harness/<task>/resume_prompt.md` |

3. It checks every file against `files.sha256`. A task that passes is byte for byte the one the paper ran.

Run the script again at any time to repeat the check. `--force` downloads the tasks again.

The 12-hour budget is the paper's. MLS-Bench's own protocol gives the agent 5 hours, so scores from these
task folders are not comparable with the MLS-Bench leaderboard; `task.toml` says how to set it back.
