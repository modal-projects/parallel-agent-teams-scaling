"""agentteams: run parallel agents and agent teams on open-ended tasks, and grade what they produce.

The command line is `agentteams` (cli.py). The pieces, from the outside in:

  launch.py       `launch`: flags -> a spec, sent to the runner on Modal;  monitor.py: `status`, `logs`, `stop`, `results`
  experiment.py   an experiment YAML -> the samples to run
  runner.py       one run: every sample of a spec, the heartbeat, results.jsonl, resume after a restart
  team.py         one team: N agents sharing a channel (channels.py, services/channel_server.py)
  trial.py        one agent: sandbox, auto-resume, restarts, grading
  agents/         the agent CLIs (claude, codex) and their prompts
  backends/       where sandboxes run (docker.py, modal.py) behind one protocol (base.py)
  stores/         where results go (a local dir or a Modal Volume)
  sources.py      per-benchmark conventions (artifact path, verifier shape)
"""

__version__ = "0.1.0"
