# DRL4IM — Condition-Based Maintenance of a Multi-Component Machine with Deep RL

Term project for the graduate course *Deep Reinforcement Learning for Intelligent Manufacturing* (제조지능화를 위한 심층강화학습).

At every periodic inspection, an agent decides which components of a machine to replace. This repository contains the simulator, tuned threshold rules, an exact benchmark by dynamic programming, and value-based RL agents (tabular MC / SARSA / Q-learning, DQN, DDQN, Multi-Critic DDQN) for that decision.

The problem setting follows [Zhang & Si (2020)](#reference). Reproducing the paper is the starting point, not the goal. On top of it, this project adds:

- **Tuned threshold rules as the baseline.** The paper compares RL only with fixed rules.
- **An exact benchmark.** For two components the optimal policy is computed by dynamic programming, so the room above the rules can be measured.
- **Two conditions the paper does not have**: a cap on replacements per inspection, and a downtime cost that changes over time (a production calendar).
- **Rule extraction**: shallow decision trees fitted to a trained or optimal policy, to see what rule it amounts to.
- **Four objectives per step** (downtime, replacement cost, system failures, number of replacements) and a **Multi-Critic DDQN** with one Q-head per objective.
- **Larger scenarios of our own**: four components, and six heterogeneous components with a set-up cost.

## Main findings

1. **Refined DDQN and a tuned threshold rule reach the same cost, and that cost is the optimum.** With two components the rule is 0.05–0.12% above the exact optimum and DDQN 0.05–0.21%. There was nothing left for RL to gain.
2. **A two-level threshold rule stays near-optimal across machine conditions.** Over 64 conditions it is within 1% of the optimum. A single threshold per component is not, as soon as there is a set-up cost (up to 10.8% above).
3. **DDQN was ahead only where the rule lacked information.** With a downtime cost that changes over time, a rule that does not know the calendar is up to 3.0% above the optimum. A rule given the same information is at parity with DDQN for two components and 1.0–1.7% better for six.
4. **DDQN was useful in another way.** It reached the neighbourhood of the optimum under new conditions with unchanged settings, and a tree fitted to it showed what a rule was missing.
5. **Training details decide whether DDQN works at all.** Base DDQN is 2–33% above the rule; reward centering and learning-rate decay close the gap.

## Results

Cost rate on 1000 test episodes, lower is better. RL columns are mean ± SD over 5 training seeds. Two methods are called different only if their cost rates differ by at least 1% with the same sign for all five training seeds.

### Cost rate by scenario

| Scenario | Actions | Optimum (DP) | Tuned rule | DDQN, base | DDQN, refined |
|---|---:|---:|---:|---:|---:|
| `cpp_A`: 2 components, independent shocks (paper) | 4 | 5.061 | 5.066 | 5.217 ± 0.174 | 5.072 ± 0.005 |
| `cpp_B`: 2 components, shared shocks (paper) | 4 | 6.798 | 6.802 | 7.013 ± 0.216 | 6.807 ± 0.004 |
| `gp_K2`: 2 components, gamma process (paper) | 4 | 6.884 | 6.892 | 7.022 ± 0.102 | 6.887 ± 0.002 |
| `gp_K4`: 4 components (ours) | 16 | – | 11.451 | 12.560 ± 0.596 | 11.456 ± 0.008 |
| `gp_K6s`: 6 components + set-up cost (ours) | 64 | – | 5.252 | 6.970 ± 1.738 | 5.279 ± 0.020 |

- The optimum is known for two components only.
- "Tuned rule" is the two-level threshold rule per component, tuned with 300 episodes per candidate (200 for four and six components). The experiment log entries of 2026-11-17 use an earlier tuning with 100 episodes, which is 0.1–0.6% higher.
- Refined DDQN is within −0.07% to +0.51% of the rule in every scenario.

### When does the parity hold?

Questions and hypotheses were written down before the runs (E10–E16 in the [experiment log](docs/experiment-log.md)).

| Question | Result |
|---|---|
| How close to the optimum are the rules? | With two components the tuned two-level rule is 0.05–0.12% above the exact optimum in the paper's scenarios, and refined DDQN 0.05–0.21%. |
| Which machine conditions break that? | Over 64 conditions (six factors at two levels) the two-level rule stays within 1% of the optimum. A single threshold per component is 1% or more above it in 26 conditions, up to 10.8%; the main factor is the set-up cost. |
| A downtime cost that changes over time | A rule that does not know the calendar is 0.7%, 1.7% and 3.0% above the optimum at peak/off-peak ratios 2, 4 and 8. A rule with separate thresholds for peak and off-peak intervals is at parity with DDQN for two components and 1.0–1.7% better than DDQN for six. DDQN without the calendar in its state is worse than the rule without it. |
| A cap on replacements per inspection | With two components the threshold rule is 0.13–0.92% above the optimum and at parity with DDQN. With six components DDQN is 0.3–1.5% above the rule. |
| What rule does a learned policy amount to? | Under the two-component cap a depth-3 tree reproduces 97.6% of the optimal policy's actions, and the tree extracted from DDQN has the same structure. With six components and no cap the depth-2 tree is the two-level rule. With six components and extra conditions the agreement drops to about 80%. |
| A wrong degradation model | A policy moved to a machine that degrades differently loses at most 1.4% with four components, and 1.8% (rule) or 3.4% (DDQN) with six. |
| Cost of obtaining a policy | With the procedures used here, tuning a rule took 14 to 18 times as many simulated steps as one DDQN seed. |

### Other results

- **Multi-objective trade-off.** With a penalty on failures, Multi-Critic DDQN follows the rules' cost–failure trade-off curve (figure).
- **Tabular agents.** With 5 bins per component SARSA and Q-learning are about 4% above the optimum; finer tables are worse at the same training budget.
- **Q overestimation.** Base DQN's Q-values are 4–9% more optimistic than what its policy earns; base DDQN's are within 1%. The cost rates do not differ consistently.

![Cost rate vs. system failures on the four-component scenario](results/figures/pareto_gp_K4_fr-v2.png)

Full numbers, settings and dates are in the [experiment log](docs/experiment-log.md). Where the model applies in industry is surveyed in [docs/industry-applications.md](docs/industry-applications.md).

## Problem in brief

- **System**: K components in series. Each degrades by its own random process plus a process shared by all. A component fails when its degradation reaches its threshold, and the machine stays down until the next inspection.
- **State**: for each component, a working flag and the degradation ratio `d_i / δ_i`.
- **Action**: replace any subset of components (2^K actions).
- **Reward**: minus the downtime cost and replacement cost of the interval.
- **Metric**: cost rate = (inspection + downtime + replacement cost) / horizon, with horizon 1000 and inspection every 10 time units.
- **Replacement cap** (ours): at most m components can be replaced at one inspection; the agent chooses among the allowed actions only.
- **Production calendar** (ours): the downtime cost follows a cycle of 10 inspections, five off-peak and five peak intervals with mean 1; the position in the cycle is added to the state.

The formulation is written out in the [problem definition](<docs/Problem Definition — DRL for CBM of Multi-Component Systems (Zhang & Si, 2020).md>).

## Quick start

Python 3.12. Run everything from the repository root.

```bash
pip install -r requirements.txt
python -m pytest                                   # 94 tests, about 10 minutes

python -m scripts.validate_env                     # simulator vs. the paper's fixed rules
python -m scripts.tune_heuristics --scenario gp_K4 # grid search for threshold rules
python -m scripts.train_dqn --scenario gp_K4 --double   # base DDQN

# refined DDQN
python -m scripts.train_dqn --scenario gp_K4 --double \
    --dueling --center --lr-end 0.05 --eval-every 5000 --tag v2

# Multi-Critic DDQN with a penalty of 150 per system failure
python -m scripts.train_dqn --scenario gp_K4_fr --double --multicritic --fail-penalty 150 \
    --dueling --center --lr-end 0.05 --eval-every 5000 --tag v2

python -m scripts.summarize                        # results/summary.csv
```

## Interactive simulator

A browser app for the final presentation: the methods run side by side on the same machine, decision by decision, with live cost charts, and Batch mode re-runs the report's test episodes. It runs locally and needs no network.

```bash
pip install -r requirements.txt     # adds fastapi, uvicorn, websockets
python -m simulator.warm            # once: DP solutions and tabular Q tables (time: see below)
python -m simulator                 # opens http://127.0.0.1:8765/  (--port, --no-browser)
```

`simulator.warm` runs on all cores but four (`--workers` to change): about 15 minutes on a 24-core desktop, roughly 40 minutes on an 8-core laptop and over two hours on four cores. It writes the DP solutions to `~/.cache/drl4im-sim` (set `DRL4IM_SIM_CACHE` to move it) and a `q_table.npz` into each tabular run folder; it checks both against the saved results and ends with "all reproduced". Without it, a DP line is solved on first use, which takes 60–90 seconds.

- **Live**: one episode, every line on common random numbers: the same degradation path and the same shocks hit every running machine, so cost differences come from the decisions alone. The cumulative cost chart shows each line's difference to line 1 ("vs 1") or the plain totals; click a name in its legend to hide that line. Click the timeline to jump; the cube button on the stage explains what each object on the 3D floor means; the Explain panel shows why the selected line acted at the current inspection (Q values, rule thresholds, DP cost-to-go, tree conditions).
- **Batch**: N episodes (100, 300 or 1000) on the report's test seeds 10000+i, the same as `cbm.metrics.evaluate`, so the means match the saved `eval.csv` files. Shows the running mean with its 95% interval, the paired gap to the first method with ±0.5% / ±1% bands, the tail (P95, P99, mean of the worst 5%), and the saved and reported values as markers.
- **Methods** (at most six): DP, tuned and paper rules, extracted trees, every trained run in `results/`, and a `q.pt` + `config.json` opened from disk. Models whose state or action size does not fit the scenario are disabled.

| Key | Action |
|---|---|
| Space | play / pause |
| ← → | previous / next inspection (Shift: ten) |
| Ctrl+← →, `,` `.` | one animation frame back / ahead (1/20 of an inspection interval) |
| G | how to read the 3D floor |
| 1 2 3 | demo scenes |
| E | Explain panel |
| B | Live / Batch |
| M | Methods drawer |
| T, L | dark / light theme, English / Korean |
| F | full screen |
| ? , Esc | key list, close |

Presets: scene 1 (same shocks, `cpp_A`), scene 2 (where RL wins: production calendar, `gp_K2s_cal8`), scene 3 (why did it replace?), and one per experiment: E0, E1–E2, E3/E18, E4, E5/E8, E6, E7, E9, E10, E11, E12, E13, E14, E15, E17 and E19. E16 is an information card, as it has no episode to simulate.

## Reproducing the experiments of 2026-11-30 and 2026-12-07

Many runs go through `scripts.run_batch`, which starts one process per line of a job file.

| Experiment | Command |
|---|---|
| E10 exact benchmark | `python -m scripts.dp_benchmark --scenario cpp_A cpp_B gp_K2 --grid 20 40 60 --save-grid 40` |
| Optimum and tuned rules for one scenario | `python -m scripts.headroom --scenario gp_K2s_cal4 --families` (add `--tune-episodes 200` for four or six components) |
| E11 condition sweep | `python -m scripts.run_batch results/jobs_e11_k2.txt --workers 10 --prefix e11 --module scripts.headroom`, then `python -m scripts.sweep_k2` |
| E12 wrong degradation model | `python -m scripts.run_batch results/jobs_e12.txt --workers 6 --prefix e12 --module scripts.headroom`, then `python -m scripts.eval_cross --base gp_K6s` (and `--base gp_K4`) |
| E13, E14 calendar and cap: agents | `python -m scripts.run_batch results/jobs_e13_e14.txt --workers 14 --prefix e1314` |
| E13, E14: gaps with the decision rule | `python -m scripts.analyze_gap --scenario gp_K2s_cap1 gp_K2s_cal4 gp_K6s_cal4` |
| E15 rule extraction | `python -m scripts.extract_rules --scenario gp_K2s_cap1 --source dp --depth 1 2 3 4` (or `--source ddqn-v2 --seed 0`) |
| E16 cost of obtaining a policy | `python -m scripts.acquisition_cost` |
| E17 Q overestimation | `python -m scripts.q_overestimation` |
| E18 tabular agents | `python -m scripts.run_batch results/jobs_tabular.txt --workers 15 --prefix tab --module scripts.train_tabular` |
| E19 equivalence and tail risk (no new simulation) | `python -m scripts.equivalence --method ddqn-v2 --margins 0.5 1.0` |
| E20 inspection interval | `python -m scripts.run_batch results/jobs_e20_rules.txt --workers 8 --prefix e20r --module scripts.headroom`, then `python -m scripts.run_batch results/jobs_e20.txt --workers 14 --prefix e20` |
| E21 gamma-process step (re-scoring of the saved policies) | `python -m scripts.eta_check --base gp_K2 gp_K2s gp_K4`; only if the DDQN-minus-rule gap shifts by 0.5 points or more: `python -m scripts.run_batch results/jobs_e21_rules.txt --workers 6 --prefix e21r --module scripts.headroom` and `python -m scripts.run_batch results/jobs_e21.txt --workers 10 --prefix e21` |
| E22 noisy inspection | `python -m scripts.run_batch results/jobs_e22_rules.txt --workers 6 --prefix e22r --module scripts.noisy_inspection`, then `python -m scripts.run_batch results/jobs_e22.txt --workers 14 --prefix e22` and `python -m scripts.analyze_noisy --base gp_K2 gp_K2s --noise 5 10 20` (`gp_K2s` replaced `gp_K4` before the runs) |
| E23 replacement takes time | `python -m scripts.run_batch results/jobs_e23_rules.txt --workers 8 --prefix e23r --module scripts.headroom`, then `python -m scripts.run_batch results/jobs_e23.txt --workers 14 --prefix e23` |

Rule tuning is the expensive part: on one core about 15–30 minutes for a two-component scenario and about an hour or more for a six-component one. One refined DDQN run of 200k steps takes about 5–10 minutes.

## Layout

```
cbm/        simulator: degradation processes, scenarios (config.py) and their variants (variants.py),
            Gymnasium environment, metrics, dynamic programming on a grid (dp.py)
policies/   fixed rules, threshold rules (single, two-level, calendar, advance), tuning
agents/     tabular (MC, SARSA, Q-learning), DQN / DDQN, Multi-Critic DDQN
scripts/    validation, tuning, training, batch runs, summaries, and the experiments above
simulator/  interactive simulator: server (FastAPI), engine, method adapters, and the web app in web/
tests/      pytest suite
results/    one folder per run, job files, summary tables and figures
docs/       problem definition, experiment log, industry survey
```

## Status and limits

Work in progress. Still to do: the condition sweep with four components and trained agents, and the report.

- The optimum is known for two components only. For four and six components rules and DDQN are compared with each other, which cannot rule out that both are far from the optimum.
- Every number comes from simulation with made-up parameters. No data from a real machine was used.
- A replacement is instantaneous and perfect. With replacements that take time or with partial repairs, the conclusion for the production calendar could change.
- Rule tuning is noisy: with 300 episodes per candidate, one of the 64 sweep conditions was mistuned by 1.8 percentage points and had to be retuned with 1000.
- `cpp_B` does not match the paper: the paper's DDQN value (6.31) is below the optimum of this simulator (6.798), so the difference lies in the model definition.

## Reference

Zhang, N., & Si, W. (2020). Deep reinforcement learning for condition-based maintenance planning of multi-component systems under dependent competing risks. *Reliability Engineering & System Safety*, 203, 107094. [doi:10.1016/j.ress.2020.107094](https://doi.org/10.1016/j.ress.2020.107094)
