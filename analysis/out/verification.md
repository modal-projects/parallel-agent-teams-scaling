# Rebuilt numbers vs the paper

245 printed values checked: 147 match, 98 differ. A value matches when the rebuilt number, rounded to the printed precision, gives the same text.

Cause codes:

* **X**: Browser Exploit is excluded here, so counts are out of 11 tasks, averages run over 11 tasks and its cells are gone.
* **S**: Solo pools grew after the paper's data snapshot: a top-up added 1-4 agents to most 12-hour Qwen3.8-27B solo pools. Best-of-10 and best-of-50 move by about 0.1.
* **M**: MoE Load Balance: 82 solo agents that an early 60-turn cap had stopped were re-run with the full budget after the paper's tables were made.
* **R**: Rounding in the paper: the value was copied from a number already rounded to 2 decimals (MoE Load Balance and Active Learning cells; 84.5497 -> 84.55 -> 84.6) or truncated (Kimi-Linear Decode 1.336 -> 1.33).
* **N**: The paper's normal-model table used an earlier per-agent export: it scored agents that died of infrastructure failures as 0 and predates the MoE re-run. The rebuild uses the same solo pools as every other figure.
* **D**: The paper's longer-sessions cohort had 101 Graph agents: it kept 3 agents that died of infrastructure failures (scored 0) and left out 2 top-up agents. The rebuild uses the 100 agents of the main Graph pool.
* **F**: Figure 4: the paper plots a single run at 100 members (rep 1) and the KDA agent point before the v2.1 regrade. The rebuild plots the mean of all graded runs at each size; the paper's appendix text quotes that mean (27.5 on Dabic).
* **C**: Carleson Formalization: the cost text priced the solo agents of the first (online) Carleson pool, about $29 each. The paper's scores, and this rebuild, use the offline re-run pool, whose agents cost about $51 each.
* **T**: No script for this number survives. The same rule on the paper's own cost snapshot gives 1.03-2.30 (Active Learning 2.30).

| where | claim | paper | rebuilt | match or cause |
|---|---|---|---|---|
| Abstract, Sec. 3 | 10 teams of ten beat best-of-100 agents on | 10 of 12 | 9 of 11 | X |
| Sec. 3 | tasks where agents beat teams at 100 | mega, actlearn | mega, actlearn | match |
| Sec. 3 | 5 teams beat best-of-50 agents on | 11 of 12 | 10 of 11 | X |
| Sec. 3 | Carleson best-of-100 agents | 19.0 | 19.0 | match |
| Sec. 3 | Carleson best of 10 teams | 54.8 | 54.8 | match |
| Sec. 3 | mean team advantage at 10 agents (%) | 10 | 10 | match |
| Sec. 3 | mean team advantage at 100 agents (%) | 27 | 28 | X |
| Sec. 3.2 | share of the 100-agent gain reached at 20 agents (%) | 60-94 | 60-94 | match |
| Sec. 3.2, 4 | per extra agent, 10 to 20 agents, teams (%) | 1.27 | 1.29 | X |
| Sec. 3.2, 4 | per extra agent, 10 to 20 agents, agents (%) | 0.64 | 0.61 | X S |
| Abstract, Fig. 1 | teams of ten beat one team of 100 on (of 4) | 4 | 4 | match |
| Sec. 3.1 | one team's score drops from 64 to 100 agents on (of 4) | 4 | 4 | match |
| Sec. 3.1 | one team of 100 scores below best-of-100 agents on (of 4) | 2 | 2 | match |
| Sec. 3.1 | gain of teams of ten over one team of 100, range (%) | 8-30 | 8-30 | match |
| Sec. 3.3 | 8 Carleson teams for the price of 5 GPT-5.6-sol agents | 52.0 | 52.0 | match |
| Sec. 3.3 | 5 GPT-5.6-sol agents on Carleson | 47.9 | 47.9 | match |
| Sec. 3.3 | Carleson teams of ten affordable at 5 GPT agents | 8 | 8 | match |
| Sec. 3.3, App. cost | Qwen beats 5 GPT agents at equal price (GPU basis), of 8 | 4 | 4 | match |
| Sec. 4 | Graph team-of-ten mean | 79.0 | 79.0 | match |
| Sec. 4 | Graph agent mean | 52.1 | 53.3 | N |
| Sec. 4 | Graph agent sigma | 11.8 | 9.1 | N |
| Sec. 4 | Graph team mean above agent mean (sigma) | 2.3 | 2.8 | N |
| Sec. 4 | Graph required mean gain at B=100 (sigma) | 1.4 | 1.1 | N |
| Sec. 4, App. | team mean above agent mean, range (sigma) | 0.5-4.4 | 0.4-4.4 | N |
| Sec. 4, App. | model predicts the sign of the gain on | 9 of 12 | 8 of 11 | X N |
| App. normal | fit predicts best-of-100 above the best agent on | 9 of 12 | 8 of 11 | X N |
| Sec. 4, App. | Ad Placement agent W | 0.66 | 0.69 | N |
| App. normal | Active Learning agent W | 0.70 | 0.70 | match |
| App. normal | KDA agent W | 0.93 | 0.94 | N |
| App. normal | KDA measured team gain (%) | 40 | 40 | match |
| Sec. 4 | model ratio of marginal returns, sqrt(ln 20 / ln 2) | 2.1 | 2.1 | match |
| Sec. 5, App. duration | Graph agent mean at 6 h | 52.0 | 52.6 | D |
| Sec. 5, App. duration | Graph agent mean at 12 h | 52.7 | 53.3 | D |
| Sec. 5 | mean rise needed to pay for double cost | 3.4 | 2.9 | D |
| Sec. 5 | team of two (6 h each) minus a 6-hour agent | 5.4 | 4.8 | D |
| App. duration | team of two, 6 h each, mean | 57.4 | 57.4 | match |
| App. duration | better of two 6-hour agents | 57.6 | 57.7 | D |
| App. duration | teams lead from (agent-hours) | 60 | 60 | match |
| App. duration | at 120 agent-hours, teams of two | 75.5 | 75.5 | match |
| App. duration | at 120 agent-hours, 6-hour agents | 71.4 | 71.4 | match |
| App. duration | lead at 120 agent-hours | 4.1 | 4.1 | match |
| App. duration | fitted spread, teams of two | 8.1 | 8.1 | match |
| App. duration | fitted spread, 6-hour agents | 10.5 | 9.0 | D |
| App. duration | fitted best at 120, teams of two | 69.8 | 69.8 | match |
| App. duration | fitted best at 120, 6-hour agents | 71.6 | 69.3 | D |
| Sec. 6 | Graph one team of ten (mean) | 79.0 | 79.0 | match |
| Sec. 6 | Graph best of ten agents | 69.1 | 69.0 | S |
| Sec. 6, App. best-of-k | one team of ten beats best-of-10 on | 8 of 12 | 7 of 11 | X |
| App. best-of-k | tasks where one team loses at k=10 | borden, adplace, moe, mega | borden, adplace, moe, mega | match |
| App. best-of-k | team beats best-of-k individuals, k = 2..9 cells | 48 of 65 | 41 of 57 | X |
| App. best-of-k | KDA team-of-ten mean | 13.1 | 13.1 | match |
| App. best-of-k | KDA best of 100 agents | 11.8 | 11.8 | match |
| App. best-of-k | KDA teams of ten above that, of 10 | 8 | 8 | match |
| App. best-of-k | Carleson best of five teams | 45.8 | 45.8 | match |
| App. team size | KDA 20 teams of five (k=5 point of Fig. 4) | 13.9 | 13.9 | match |
| App. team size | KDA 2 teams of 50 | 14.5 | 14.5 | match |
| App. team size | Graph 20 teams of five | 77.6 | 77.6 | match |
| App. team size | Graph 2 teams of 50 | 100.0 | 100.0 | match |
| App. team size | Dabic one team of 100 | 27.5 | 27.5 | match |
| Fig. 4 (plot only) | Dabic k=100 point | 33.9 | 27.5 | F |
| Fig. 4 (plot only) | Graph k=100 point | 94.5 | 88.4 | F |
| Fig. 4 (plot only) | KDA k=100 point | 13.9 | 15.2 | F |
| Fig. 4 (plot only) | KDA agents (k=1) point | 12.0 | 11.8 | F |
| Sec. 6 | Borden best of ten orchestrated teams | 68.4 | 68.4 | match |
| Sec. 6 | Borden flat team mean | 76.5 | 76.5 | match |
| Sec. 6 | orchestrated below flat teams and agents at every budget (tasks of 3) | 3 | 3 | match |
| App. DeepSeek | teams ahead at every budget | borden, kda, swinmlp | borden, kda, swinmlp | match |
| App. DeepSeek | SwinMLP teams' lead at 10 agents (%) | 11 | 11 | match |
| App. DeepSeek | SwinMLP teams' lead at 100 agents (%) | 2 | 2 | match |
| App. DeepSeek | Carleson: agents ahead at every budget, by at most (points) | 1 | 1 | match |
| App. DeepSeek | best KDA team | 31.8 | 31.8 | match |
| App. cost | Dabic, 4 teams of ten at 5 GPT agents' price | 29.0 | 29.0 | match |
| App. cost | Dabic, 5 GPT-5.6-sol agents | 19.7 | 19.7 | match |
| App. cost | Graph, one GPT-5.6-sol agent | 83.0 | 83.0 | match |
| App. cost | Graph, 3 teams of ten at 5 GPT agents' price | 86.9 | 86.9 | match |
| App. cost | Graph, 5 GPT-5.6-sol agents | 84.6 | 84.5 | R |
| App. cost | MoE, 5 GPT agents vs best Qwen at that price | 0.78 vs 0.77 | 0.78 vs 0.77 | match |
| App. cost | KDA, best GPT-5.6-sol run | 20.2 | 20.2 | match |
| App. cost | Qwen wins at 1x / 5x GPT price, GPU basis (of 8) | 4 / 4 | 4 / 4 | match |
| App. cost | Qwen wins at 1x / 5x GPT price, token basis (of 8) | 6 / 6 | 6 / 6 | match |
| App. cost | Qwen token-basis USD per agent-run, range | 4-29 | 4-51 | C |
| App. cost | team member's token USD over an agent's, range | 1.0-2.2 | 1.0-2.3 | T |
| App. cost | GPU USD per Qwen agent-run (kernel tasks: 10 agents per engine) | 18.16 | 18.16 | match |
| App. leader | team-best curve starts at | 7.0 | 7.0 | match |
| App. leader | final score | 73.05 | 73.05 | match |
| App. leader | coordination hours (first, last post) | 1.6-6.7 | 1.6-6.7 | match |
| Table 4 | Dabic Gravity Inversion bo10 | 21.0 | 20.9 | S |
| Table 4 | Dabic Gravity Inversion one | 22.3 | 22.3 | match |
| Table 4 | Dabic Gravity Inversion bo50 | 28.7 | 28.7 | match |
| Table 4 | Dabic Gravity Inversion t5 | 30.5 | 30.5 | match |
| Table 4 | Dabic Gravity Inversion bo100 | 33.1 | 33.1 | match |
| Table 4 | Dabic Gravity Inversion t10 | 34.6 | 34.6 | match |
| Table 4 | Borden Source Inversion bo10 | 79.9 | 79.8 | S |
| Table 4 | Borden Source Inversion one | 76.5 | 76.5 | match |
| Table 4 | Borden Source Inversion bo50 | 87.9 | 87.8 | S |
| Table 4 | Borden Source Inversion t5 | 98.2 | 98.2 | match |
| Table 4 | Borden Source Inversion bo100 | 89.3 | 89.3 | match |
| Table 4 | Borden Source Inversion t10 | 109.0 | 109.0 | match |
| Table 4 | Graph Node Classification bo10 | 69.1 | 69.0 | S |
| Table 4 | Graph Node Classification one | 79.0 | 79.0 | match |
| Table 4 | Graph Node Classification bo50 | 76.8 | 76.7 | S |
| Table 4 | Graph Node Classification t5 | 90.0 | 90.0 | match |
| Table 4 | Graph Node Classification bo100 | 81.5 | 81.5 | match |
| Table 4 | Graph Node Classification t10 | 95.1 | 95.1 | match |
| Table 4 | Ad Placement Optimization bo10 | 74.5 | 74.6 | S |
| Table 4 | Ad Placement Optimization one | 74.3 | 74.3 | match |
| Table 4 | Ad Placement Optimization bo50 | 76.6 | 76.6 | match |
| Table 4 | Ad Placement Optimization t5 | 76.7 | 76.7 | match |
| Table 4 | Ad Placement Optimization bo100 | 77.3 | 77.3 | match |
| Table 4 | Ad Placement Optimization t10 | 77.8 | 77.8 | match |
| Table 4 | Carleson Formalization bo10 | 12.2 | 12.2 | match |
| Table 4 | Carleson Formalization one | 23.2 | 23.2 | match |
| Table 4 | Carleson Formalization bo50 | 17.7 | 17.7 | match |
| Table 4 | Carleson Formalization t5 | 45.8 | 45.8 | match |
| Table 4 | Carleson Formalization bo100 | 19.0 | 19.0 | match |
| Table 4 | Carleson Formalization t10 | 54.8 | 54.8 | match |
| Table 4 | MoE Load Balance bo10 | 0.720 | 0.716 | M R |
| Table 4 | MoE Load Balance one | 0.643 | 0.643 | match |
| Table 4 | MoE Load Balance bo50 | 0.750 | 0.745 | M R |
| Table 4 | MoE Load Balance t5 | 0.797 | 0.799 | M R |
| Table 4 | MoE Load Balance bo100 | 0.750 | 0.751 | M R |
| Table 4 | MoE Load Balance t10 | 0.820 | 0.822 | M R |
| Table 4 | Active Learning bo10 | 0.520 | 0.521 | R |
| Table 4 | Active Learning one | 0.530 | 0.529 | R |
| Table 4 | Active Learning bo50 | 0.540 | 0.543 | R |
| Table 4 | Active Learning t5 | 0.548 | 0.546 | R |
| Table 4 | Active Learning bo100 | 0.560 | 0.559 | R |
| Table 4 | Active Learning t10 | 0.550 | 0.549 | R |
| Table 4 | KDA Chunk Forward bo10 | 11.21 | 11.21 | match |
| Table 4 | KDA Chunk Forward one | 13.12 | 13.12 | match |
| Table 4 | KDA Chunk Forward bo50 | 11.77 | 11.77 | match |
| Table 4 | KDA Chunk Forward t5 | 15.25 | 15.25 | match |
| Table 4 | KDA Chunk Forward bo100 | 11.83 | 11.83 | match |
| Table 4 | KDA Chunk Forward t10 | 16.54 | 16.54 | match |
| Table 4 | Kimi-Linear Decode bo10 | 1.77 | 1.77 | match |
| Table 4 | Kimi-Linear Decode one | 1.33 | 1.34 | R |
| Table 4 | Kimi-Linear Decode bo50 | 2.12 | 2.12 | match |
| Table 4 | Kimi-Linear Decode t5 | 2.04 | 2.04 | match |
| Table 4 | Kimi-Linear Decode bo100 | 2.36 | 2.36 | match |
| Table 4 | Kimi-Linear Decode t10 | 2.16 | 2.16 | match |
| Table 4 | SwinMLP BF16 bo10 | 5.65 | 5.65 | match |
| Table 4 | SwinMLP BF16 one | 6.74 | 6.74 | match |
| Table 4 | SwinMLP BF16 bo50 | 6.20 | 6.20 | match |
| Table 4 | SwinMLP BF16 t5 | 8.08 | 8.08 | match |
| Table 4 | SwinMLP BF16 bo100 | 6.29 | 6.29 | match |
| Table 4 | SwinMLP BF16 t10 | 8.33 | 8.33 | match |
| Table 4 | Multiscale Cantilever bo10 | 11.06 | 11.05 | S |
| Table 4 | Multiscale Cantilever one | 11.60 | 11.60 | match |
| Table 4 | Multiscale Cantilever bo50 | 11.44 | 11.44 | match |
| Table 4 | Multiscale Cantilever t5 | 11.69 | 11.69 | match |
| Table 4 | Multiscale Cantilever bo100 | 11.50 | 11.50 | match |
| Table 4 | Multiscale Cantilever t10 | 11.70 | 11.70 | match |
| Table 2 | Dabic Gravity Inversion solo_mean | 9.5 | 9.6 | N |
| Table 2 | Dabic Gravity Inversion solo_std | 8.6 | 8.6 | match |
| Table 2 | Dabic Gravity Inversion solo_w | 0.79 | 0.79 | match |
| Table 2 | Dabic Gravity Inversion team_mean | 22.3 | 22.3 | match |
| Table 2 | Dabic Gravity Inversion team_std | 5.4 | 5.4 | match |
| Table 2 | Dabic Gravity Inversion team_w | 0.73 | 0.73 | match |
| Table 2 | Dabic Gravity Inversion pred_gain | -1.4 | -1.7 | N |
| Table 2 | Dabic Gravity Inversion meas_gain | +4.6 | +4.5 | N |
| Table 2 | Borden Source Inversion solo_mean | 49.1 | 50.0 | N |
| Table 2 | Borden Source Inversion solo_std | 18.9 | 17.8 | N |
| Table 2 | Borden Source Inversion solo_w | 0.96 | 0.94 | N |
| Table 2 | Borden Source Inversion team_mean | 76.5 | 76.5 | match |
| Table 2 | Borden Source Inversion team_std | 19.5 | 19.5 | match |
| Table 2 | Borden Source Inversion team_w | 0.93 | 0.93 | match |
| Table 2 | Borden Source Inversion pred_gain | +10.5 | +12.7 | N |
| Table 2 | Borden Source Inversion meas_gain | +22.1 | +22.1 | match |
| Table 2 | Graph Node Classification solo_mean | 52.1 | 53.3 | N |
| Table 2 | Graph Node Classification solo_std | 11.8 | 9.1 | N |
| Table 2 | Graph Node Classification solo_w | 0.89 | 0.97 | N |
| Table 2 | Graph Node Classification team_mean | 79.0 | 79.0 | match |
| Table 2 | Graph Node Classification team_std | 8.5 | 8.5 | match |
| Table 2 | Graph Node Classification team_w | 0.96 | 0.96 | match |
| Table 2 | Graph Node Classification pred_gain | +12.7 | +20.8 | N |
| Table 2 | Graph Node Classification meas_gain | +17.0 | +16.7 | N |
| Table 2 | Ad Placement Optimization solo_mean | 62.0 | 64.5 | N |
| Table 2 | Ad Placement Optimization solo_std | 17.9 | 13.2 | N |
| Table 2 | Ad Placement Optimization solo_w | 0.66 | 0.69 | N |
| Table 2 | Ad Placement Optimization team_mean | 74.3 | 74.3 | match |
| Table 2 | Ad Placement Optimization team_std | 1.8 | 1.8 | match |
| Table 2 | Ad Placement Optimization team_w | 0.99 | 0.99 | match |
| Table 2 | Ad Placement Optimization pred_gain | -28.0 | -21.1 | N |
| Table 2 | Ad Placement Optimization meas_gain | +0.7 | +0.7 | match |
| Table 2 | Carleson Formalization solo_mean | 3.5 | 3.5 | match |
| Table 2 | Carleson Formalization solo_std | 4.5 | 4.5 | match |
| Table 2 | Carleson Formalization solo_w | 0.78 | 0.78 | match |
| Table 2 | Carleson Formalization team_mean | 23.2 | 23.2 | match |
| Table 2 | Carleson Formalization team_std | 15.7 | 15.7 | match |
| Table 2 | Carleson Formalization team_w | 0.93 | 0.93 | match |
| Table 2 | Carleson Formalization pred_gain | +222.7 | +222.7 | match |
| Table 2 | Carleson Formalization meas_gain | +187.7 | +187.8 | N |
| Table 2 | MoE Load Balance solo_mean | 0.566 | 0.586 | N |
| Table 2 | MoE Load Balance solo_std | 0.146 | 0.144 | N |
| Table 2 | MoE Load Balance solo_w | 0.80 | 0.78 | N |
| Table 2 | MoE Load Balance team_mean | 0.643 | 0.643 | match |
| Table 2 | MoE Load Balance team_std | 0.222 | 0.222 | match |
| Table 2 | MoE Load Balance team_w | 0.59 | 0.60 | N |
| Table 2 | MoE Load Balance pred_gain | +5.7 | +4.0 | N |
| Table 2 | MoE Load Balance meas_gain | +9.2 | +9.5 | N |
| Table 2 | Active Learning solo_mean | 0.451 | 0.451 | match |
| Table 2 | Active Learning solo_std | 0.083 | 0.083 | match |
| Table 2 | Active Learning solo_w | 0.70 | 0.70 | match |
| Table 2 | Active Learning team_mean | 0.530 | 0.529 | N |
| Table 2 | Active Learning team_std | 0.015 | 0.014 | N |
| Table 2 | Active Learning team_w | 0.87 | 0.93 | N |
| Table 2 | Active Learning pred_gain | -15.9 | -16.4 | N |
| Table 2 | Active Learning meas_gain | -1.6 | -1.7 | N |
| Table 2 | KDA Chunk Forward solo_mean | 7.27 | 7.34 | N |
| Table 2 | KDA Chunk Forward solo_std | 3.27 | 3.22 | N |
| Table 2 | KDA Chunk Forward solo_w | 0.93 | 0.94 | N |
| Table 2 | KDA Chunk Forward team_mean | 13.12 | 13.12 | match |
| Table 2 | KDA Chunk Forward team_std | 1.61 | 1.61 | match |
| Table 2 | KDA Chunk Forward team_w | 0.96 | 0.96 | match |
| Table 2 | KDA Chunk Forward pred_gain | +0.8 | +1.2 | N |
| Table 2 | KDA Chunk Forward meas_gain | +39.8 | +39.8 | match |
| Table 2 | Kimi-Linear Decode solo_mean | 0.724 | 0.752 | N |
| Table 2 | Kimi-Linear Decode solo_std | 0.712 | 0.711 | N |
| Table 2 | Kimi-Linear Decode solo_w | 0.83 | 0.84 | N |
| Table 2 | Kimi-Linear Decode team_mean | 1.334 | 1.336 | N |
| Table 2 | Kimi-Linear Decode team_std | 0.646 | 0.647 | N |
| Table 2 | Kimi-Linear Decode team_w | 0.92 | 0.92 | match |
| Table 2 | Kimi-Linear Decode pred_gain | -7.2 | -8.0 | N |
| Table 2 | Kimi-Linear Decode meas_gain | -7.9 | -8.3 | N |
| Table 2 | SwinMLP BF16 solo_mean | 3.58 | 3.72 | N |
| Table 2 | SwinMLP BF16 solo_std | 1.50 | 1.35 | N |
| Table 2 | SwinMLP BF16 solo_w | 0.97 | 0.98 | N |
| Table 2 | SwinMLP BF16 team_mean | 6.74 | 6.74 | match |
| Table 2 | SwinMLP BF16 team_std | 1.02 | 1.02 | match |
| Table 2 | SwinMLP BF16 team_w | 0.96 | 0.96 | match |
| Table 2 | SwinMLP BF16 pred_gain | +13.2 | +16.9 | N |
| Table 2 | SwinMLP BF16 meas_gain | +32.5 | +32.4 | N |
| Table 2 | Multiscale Cantilever solo_mean | 7.81 | 8.05 | N |
| Table 2 | Multiscale Cantilever solo_std | 2.58 | 2.23 | N |
| Table 2 | Multiscale Cantilever solo_w | 0.91 | 0.90 | N |
| Table 2 | Multiscale Cantilever team_mean | 11.60 | 11.60 | match |
| Table 2 | Multiscale Cantilever team_std | 0.12 | 0.12 | match |
| Table 2 | Multiscale Cantilever team_w | 0.77 | 0.77 | match |
| Table 2 | Multiscale Cantilever pred_gain | -17.5 | -13.6 | N |
| Table 2 | Multiscale Cantilever meas_gain | +1.7 | +1.7 | match |
| Table 3 | a_2 | 0.564 | 0.564 | match |
| Table 3 | a_10 | 1.539 | 1.539 | match |
| Table 3 | a_20 | 1.867 | 1.867 | match |
| Table 3 | a_100 | 2.508 | 2.508 | match |
| Table 3 | a_200 | 2.746 | 2.746 | match |
