# How it works

A run takes an experiment spec, expands it into **samples**, and runs each sample to a graded result. A sample
is one parallel agent, or one team of k agents. The top-level README defines these words
([Words used in this repo](../README.md#words-used-in-this-repo)).

```
experiment.yaml --load_experiment--> samples --runner--> run_trial (one agent)  --> results.jsonl row
                                                  \-> run_team  (k agents)  --> k rows + bus/<team>/...
```

[`runner.py`](../src/agentteams/runner.py) is the loop in the middle. It starts each sample, `workers` at a time,
appends every agent's row to `results.jsonl` and rewrites `heartbeat.json` every 30 s. The runner is your terminal
(`agentteams run <spec>`) or a function on Modal (`--detach`). If Modal restarts that function, the runner finds the
run directory it already created (same call id) and resumes it, so no agent is launched a second time.

## One agent: `trial.py`

Every agent, alone or in a team, runs in two containers.

- The **agent sandbox** holds the task's `environment/` at `/app` and the agent CLI. It never contains the
  grader (`tests/`).
- The **verifier** holds the grader. It is up for the whole run: during the run it serves the judge the agent
  submits to (if the task has one), and at the end it runs the final grade.

**Phase 1, the agent.** An agent CLI does one turn and exits, often hours before its budget ends. With a
backend that keeps the sandbox alive (Modal), the harness re-runs the CLI in place (same files, same
session, a short "keep going" prompt) until the budget is spent. This is **auto-resume**. Around it:

| Mechanism | What it handles |
| --- | --- |
| Killed-turn resume | A turn killed in place (out of memory) is resumed with a note to use less memory, up to 3 times in a row |
| Fast-turn breaker | 20 back-to-back turns shorter than 20 s mean the agent is wedged (e.g. every request fails); the phase stops |
| Session rotation | Claude Code's `--continue` can reload a session larger than the model's context window. When a resume turn fails that way, the harness starts a new session from the last compaction summary |
| Preemption restart | If the whole sandbox is lost (preemption), the harness starts a new one from the latest filesystem snapshot, or re-seeds a fresh one from the agent's durable submission log (team members only, by default) |
| Stall watchdog | If the count of completed tool calls stops growing for 40 minutes while the sandbox is alive, the sandbox is stopped and the preemption path recovers it (team members only) |
| STOP flag | A `STOP` file at the run root ends every agent's phase at its next check; grading runs normally |
| Offline egress | Agent sandboxes reach only the hosts the harness hands them (model server, judge, channel service, the CLI's API host) unless the agent spec sets `internet: true` or the task sets `[environment] internet = true` |

Everything the agent writes under `/logs` lands in the run store as it happens, so a lost sandbox loses no
logs or submissions.

**Phase 2, the grade.** Only the task's declared artifact (one file, e.g. `/app/best/solution.py`) and the
agent's submission log cross to the verifier. The verifier runs its pristine `tests/test.sh` against the
artifact and writes `reward.txt` (0 to 1) and `reward.json` (the raw score). That is the score of record; the
harness never parses scores from the agent's side.

## Teams: `team.py`, `channels.py`

A team runs k agent phases side by side, each exactly as above, with its own verifier. The only difference
is the channel, which the agent learns about from one note in its first prompt (`prompts/team_*_note.md`):

- **forum**: `/app/comm.py post | list | read`. Titled notes; everyone reads everything; nobody manages.
- **orchestrator**: `/app/orch.py`. agent_0 assigns work and waits for reports; agents 1..k-1 do the work and
  report. Workers never see each other. agent_0 submits nothing and is not graded.

Both channels live on one HTTP service ([`services/channel_server.py`](../src/agentteams/services/channel_server.py)),
shared by all runs and namespaced per team by a random, unguessable path. The host copies the team's channel
into the run store every 30 minutes and at the end (`bus/<team>/forum/posts.jsonl` or
`bus/<team>/orch/messages.jsonl`), so analysis never needs the service.

A team's score is its best member's score. Best-of-N over teams is computed afterwards, from the rows
(`analysis/bestofn.py`).

A team runs for many hours, and Modal can restart the function that drives it. A team is never launched
twice: it writes `bus/<team>/launch.json` before its first sandbox, and each member writes
`member_result.json` when it is done. A restarted team rebuilds its rows from those files. If any member left
none, the team refuses (`NEEDS_RECOVERY.json`, heartbeat status `needs_recovery`) rather than relaunch.

## Agents: `agents/`

`CliAgent` runs Claude Code or the Codex CLI headless in the sandbox, at a pinned version installed into a
cached image layer. For an open-weight model, Claude Code talks to a localhost shim
([`sandbox_tools/anthropic_shim.py`](../src/agentteams/sandbox_tools/anthropic_shim.py)) that forwards to the
model server (`agent.base_url`). `OracleAgent` runs the task's `solution/solve.sh` instead of a model.

Prompts are in `src/agentteams/prompts/`: the time-budget note, the resume prompts and the team role notes.
They are the text the paper's agents received.

## Tasks and verifiers: `task.py`, `sources.py`

A task directory is loaded into a `Task` (budgets, resources, the artifact path, the agent's environment).
`sources.py` maps each of the paper's benchmarks to its default artifact and one of three verifier shapes. A
task anywhere else names its shape in `task.toml` (`shared_judge` or `final_only`) and, with
`shared_judge`, gets the built-in submit tool
([`sandbox_tools/submit.py`](../src/agentteams/sandbox_tools/submit.py)) at `/app/submit.py`:

| Shape | Judge during the run | Used by |
| --- | --- | --- |
| `shared_judge` | The agent's own image serves `tests/test.sh` over HTTP, so in-run feedback and the final grade are the same grader | KernelBench, TopOpt |
| `edgebench_judge` | A separate judge image with the hidden evaluator, the official submission cooldown and a per-evaluation pristine workspace | EdgeBench |
| `final_only` | None; the verifier only runs the final grade | MLS-Bench |

## Backends and stores: `backends/`, `stores/`

Every container goes through the `Backend` protocol ([`backends/base.py`](../src/agentteams/backends/base.py)).
`docker.py` runs one-turn agents locally (no auto-resume, no teams). `modal.py` runs everything, and
`modal_services.py` / `modal_runner.py` deploy the channel service and the runner for detached runs
(`agentteams init` deploys both). A detached run carries its spec and task directories with it
([`bundle.py`](../src/agentteams/bundle.py)), so the runner needs a redeploy only when the harness changes.

## The short commands: `onboard.py`, `scaffold.py`, `launch.py`, `monitor.py`

`init`, `task new`, `launch` and `status` / `logs` / `stop` / `results` are thin layers over the rest.
`launch` turns its flags into a spec (written to `runs/<name>.yaml`) and detaches it; the monitor
commands read the run's files on the results Volume.

`console` ([`console/`](../src/agentteams/console/)) shows the same files as a page. `data.py` reads run
directories from `./results` and from the results Volume and turns each run into units (one per team, or
the independent agents of a task); `server.py` serves that as JSON on `127.0.0.1` with the standard
library's HTTP server; `web/` is the page, plain files with no build step. Every route is a read. A running
team's forum comes from the channel service when it answers, else from the copy in the run store.

A run's results go to a `RunStore`: a local directory (`./results`) or a Modal Volume. Layout:

```
<group>/<run>/
  config.json        the resolved spec + provenance (git commit, host, Modal call id)
  heartbeat.json     rewritten every 30 s while the runner is alive (`agentteams status` reads it)
  results.jsonl      one row per agent: task, agent spec, status, reward, score, usage
  <trial id>/        agent_logs/ (CLI output, submissions.jsonl), artifacts/, verifier_logs/
  bus/<team>/        the team's channel copy, launch.json, summary
```
