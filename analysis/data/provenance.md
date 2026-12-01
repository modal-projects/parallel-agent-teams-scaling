# Where the data comes from

Every figure and table reads only the four files in this directory:

| file | rows | what it holds |
|---|---|---|
| `samples.csv` | 2,740 | one row per independent agent or per team run: final score and token usage |
| `checkpoints.csv` | 210 | Graph Node Classification, Qwen3.8-27B: each agent's best dev-judge score by hour 6 and hour 12, and each team of two at hour 6 |
| `leader_run.json` | 494 posts, 2,192 judge events | the Borden Source Inversion team-of-five run of the emergent-leader case study: post ids, times and authors, and the judge log |
| `discourse.json` | 5.5 KB | frozen aggregates of the forum-discourse analysis (see below) |

The paper's twelfth task, Browser Exploit, is left out of all four files. The public figures and tables cover 11 of
the 12 tasks.

## 1. The public dataset (all 2,740 rows)

Source: the Hugging Face dataset
[`junlinw/autoresearch-solo-vs-forum`](https://huggingface.co/datasets/junlinw/autoresearch-solo-vs-forum),
revision `9a961182505a2d8c4da745dc70d675c162ef7459` (2026-11-19). `manifest/agents.csv` and `manifest/runs.csv` give
every agent's status, final score and token usage. The `run_id` and `agent_id` of a row are the dataset's.

* `source = hf` (2,376 rows): the score is the dataset's `metric_value`.
* `source = hf+grader-v2.1` (364 rows): KDA Chunk Forward and Kimi-Linear Decode rows of all three models. The score
  is the grader v2.1 regrade the paper uses, which the dataset holds as `score_v21` next to the first grade. Grader
  v2.1 is a stricter regrade that closes three ways of faking a speedup.

`python analysis/data/from_hf.py check` downloads the manifest (about 6 MB) and checks every row against it:
2,740 rows match the dataset, 0 differ.

`checkpoints.csv` and `leader_run.json` are rebuilt from the same revision by `from_hf.py checkpoints` (about 18 MB of
`submissions.jsonl` files) and `from_hf.py leader` (about 2 MB). Both commands reproduce the checked-in files byte
for byte.

## 2. Runs added to the dataset on 2026-11-19 (502 rows)

The dataset revision of 2026-10-24 (`a550ceb8`) did not hold these runs. They are `source = hf` rows now:

| rows | what | dataset `campaign` | `run_id` |
|---|---|---|---|
| 218 | Carleson Formalization re-run with no internet access in the sandbox: Qwen3.8-27B 100 agents and 10 teams of ten, DeepSeek V4.1 Flash 98 agents and 10 teams of ten. The paper uses this pool and not the first Carleson pool | `qwen-carleson-offline`, `dsv41flash-carleson-offline` | `cof7_qwen_carleson_*`, `cof2_dsv41flash_carleson_*` |
| 110 | DeepSeek V4.1 Flash on Multiscale Cantilever: 100 agents, 10 teams of ten | `dsv41flash` | `dsv41flash_cantilever_*` |
| 82 | MoE Load Balance, Qwen3.8-27B: 82 solo agents re-run with the full 12-hour budget; they replace agents that an early 60-turn cap had stopped after a few hours | `qwen-moefill` | `moefill_qwen_solo_*` |
| 40 | orchestrated teams of ten (one planner, nine workers) on Dabic, Borden, Graph and KDA, 10 runs each | `qwen-orchestrator` | `orch10_qwen_*` |
| 40 | DeepSeek V4.1 Flash SwinMLP BF16 solo agents from 4 batches; 4 of these agents failed in the first export and were regraded later | `dsv41flash` | `dsv41flash_swinmlp_solo_r03`, `_r04`, `_r07`, `_r08` |
| 12 | Borden Source Inversion, Qwen3.8-27B: 10 teams of five and 2 teams of fifty | `qwen-f5f50` | `f5f50_borden_f5_*`, `f5f50_borden_f50_*` |

## 3. Selection rules (all rows)

These are the rules of the authors' scaling report, which the paper's figures were drawn from.

* A sample is one independent agent ("solo") or one team run ("forum" for flat teams, "orch" for orchestrated teams).
* An agent counts when its status is success or timeout. An agent that ended with an infrastructure error is left
  out of the pool. A counted agent with no valid submission scores 0.
* Kernel tasks have a plausibility cap: a score above 60 (KDA Chunk Forward), 10 (Kimi-Linear Decode) or 25 (SwinMLP
  BF16), about four times the best real result, comes from a timing exploit. Such an agent does not count.
* A team run counts when at least half of its members count (rounded down). Its score is the best score among the
  members that count.
* A short list of runs that the authors voided is left out, although they are in the dataset: one KDA team run in
  which half the members drew the wrong GPU type and were voided, one Multiscale Cantilever solo batch that a turn
  cap stopped after a few hours, and the 82 MoE Load Balance agents that the full-budget re-run replaces (the dataset
  marks them with `superseded_by`).
* The first Carleson pool of Qwen3.8-27B and DeepSeek V4.1 Flash (solo agents and teams of ten, with three early runs
  graded before a judge fix) is left out, because the offline re-run replaces it. The dataset removed these 38 runs
  at this revision and lists them in `manifest/removed.csv`.
* Token usage of a team row is the sum over its members that count. `input_tokens` is uncached input only.

## 4. Differences from the paper's data snapshot

The paper's tables were made from a snapshot of the same runs. Since then:

1. A top-up batch added 1 to 4 agents to most 12-hour Qwen3.8-27B solo pools, so every main pool has 100 agents
   (106 on Kimi-Linear Decode and SwinMLP BF16). These agents are in the dataset (run ids ending in `solofill`).
   Best-of-10 and best-of-50 move by about 0.1.
2. The MoE Load Balance full-budget re-run (above).
3. DeepSeek V4.1 Flash has 100 SwinMLP BF16 agents here against 96 in the paper's snapshot, and 100 Multiscale
   Cantilever agents against 98.

`analysis/check_paper.py` lists every number of the paper that these changes move, with the cause.

## 5. What the public data cannot rebuild

* **The forum-discourse analysis** (four appendix figures). `discourse.json` holds the authors' aggregates: the top
  tags per model, the stance shares, the register statistics by three-hour window and the protocol-marker shares by
  window. The forum posts themselves are in the dataset (about 570 MB), but the per-post pipeline is not in this
  package, and the solo-transcript baseline of the register figure needs agent transcripts.
* **The paper's normal-model cohort** (Table 2). The paper fitted the normal model to an earlier per-agent export,
  which scored agents with infrastructure errors as 0 and predates the MoE re-run. The rebuild fits the same pools as
  every other figure.
* **The paper's longer-sessions cohort** (Figure 8). The paper used 101 Graph agents: it kept 3 agents with
  infrastructure errors and left out 2 top-up agents. The rebuild uses the 100 agents of the main Graph pool.
* **GPT-5.6-sol on Kimi-Linear Decode and SwinMLP BF16** has one run each, so it is in `samples.csv` but in no figure.
