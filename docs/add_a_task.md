# Adding a task

A good task for agent teams is open-ended (no known optimum, so more compute can keep paying), has a
deterministic grader that returns a continuous score, and fits in one container per agent.

The fastest start is the example:

```bash
agentteams task new my-task        # 12 points in a square, scored by their smallest distance
agentteams task check my-task      # grade the reference solution on Modal (expect score 0.3333)
```

Edit its files into your problem. A task can live in any folder.

## The directory

```
my-task/
  task.toml               budgets, resources, the deliverable path, the grader type
  instruction.md          what the agents read
  environment/
    Dockerfile            the agents' container (the grader runs in a copy of it)
    docker-compose.yaml   optional: workspace mounts and env for the `main` service
  tests/
    test.sh               the grader; agents never see this directory
  solution/
    solve.sh              a reference solution, for `task check`
```

## `task.toml`

```toml
[task]
name = "my-task"
artifact = "/app/best/points.txt"    # the ONE file the final grade reads
verifier = "shared_judge"            # or "final_only" (below)
score_direction = "max"              # max | min

[agent]
timeout_sec = 3600                   # default budget per agent; `launch --hours` overrides it

[verifier]
timeout_sec = 300                    # how long one grade may take

[verifier.resources]                 # the grader's container
cpus = 1
memory_mb = 2048
# gpus = 1
# gpu_type = "H100!"                 # on Modal, "!" pins the exact GPU type

[environment]                        # each agent's container
cpus = 2
memory_mb = 4096
gpus = 0
# internet = true                    # open egress for this task (default: offline)
```

**`verifier`** picks how grading works:

- `shared_judge` (default): agents can grade their work during the run. The harness puts a submit tool at
  `/app/submit.py` and a judge next to each agent that runs your `tests/test.sh` on each submission, the
  same grader as the final grade. `python3 /app/submit.py <file>` prints the score and keeps the best file
  at `artifact`. Tell the agents about it in `instruction.md`. If your `environment/` has its own
  `submit.py`, the harness leaves it alone.
- `final_only`: no grading during the run. The final grade runs `tests/test.sh` once on `artifact`.

The paper's tasks live under `tasks/<benchmark>/` and take these settings from
[`src/agentteams/sources.py`](../src/agentteams/sources.py) instead.

## The grader

`tests/test.sh` runs in the grader's container, never in an agent's, with the submitted file at
`artifact`. It must write:

- `/logs/verifier/reward.txt`: one number in [0, 1], the normalized reward;
- `/logs/verifier/reward.json`: `{"score": <the task's own metric>, "valid": true|false, ...}`. What
  `test.sh` prints is shown to the agent as feedback.

An invalid deliverable scores reward 0. The agents see the score, never the normalized reward: a visible
"1.0" reads as a signal to stop.

## The agents' container

Start from the example's `Dockerfile`. It installs what the agent CLIs need (bash, curl, CA certificates,
and node for Codex). Copy starter files into `/app`; the agents start there and read
`/app/instruction.md`. Agents are offline: they reach only their judge, their team's channel and their
model.

## Checking it

```bash
agentteams task check my-task                    # on Modal
agentteams task check my-task --backend docker   # on local Docker
agentteams launch my-task --agent opus --agents 2 --team forum --hours 0.25
```

`task check` runs `solution/solve.sh` in an agent container and grades the result the way a real run
does. A short launch with two agents then shows that the instruction and the submit tool work.
