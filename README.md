# DRL4IM — Condition-Based Maintenance of a Multi-Component Machine with Deep RL

Term project for the graduate course *Deep Reinforcement Learning for Intelligent Manufacturing* (제조지능화를 위한 심층강화학습).

At every periodic inspection, an agent decides which components of a machine to replace. This repository contains the simulator, tuned threshold heuristics, and value-based RL agents (tabular MC / SARSA / Q-learning, DQN, DDQN, Multi-Critic DDQN) for that decision.

The problem setting follows [Zhang & Si (2020)](#reference). Reproducing the paper is the starting point, not the goal. On top of it, this project adds:

- **Tuned threshold heuristics as the baseline.** The paper compares RL only with fixed rules.
- **Four objectives per step**: downtime, replacement cost, system failures, number of replacements.
- **Multi-Critic DDQN**: one Q-head per objective, actions chosen by the weighted sum of the heads.
- **Larger scenarios of our own**: four components, and six heterogeneous components with a set-up cost.
- **An exact benchmark**: for two components the optimal policy is computed by dynamic programming, so the room above the rules can be measured.
- **Two conditions the paper does not have**: a cap on replacements per inspection, and a downtime cost that changes over time (a production calendar).
- **Rule extraction**: shallow decision trees fitted to a trained or optimal policy, to see what rule it amounts to.

## Results so far

Cost rate on 1000 test episodes, lower is better. RL columns are mean ± SD over 5 training seeds.

| Scenario | Actions | Best tuned heuristic | DDQN, base | DDQN, refined |
|---|---:|---:|---:|---:|
| `cpp_A`: 2 components, independent shocks (paper) | 4 | 5.074 | 5.217 ± 0.174 | 5.072 ± 0.005 |
| `cpp_B`: 2 components, shared shocks (paper) | 4 | 6.810 | 7.013 ± 0.216 | 6.807 ± 0.004 |
| `gp_K2`: 2 components, gamma process (paper) | 4 | 6.897 | 7.022 ± 0.102 | 6.887 ± 0.002 |
| `gp_K4`: 4 components (ours) | 16 | 11.461 | 12.560 ± 0.596 | 11.456 ± 0.008 |
| `gp_K6s`: 6 components + set-up cost (ours) | 64 | 5.281 | 6.970 ± 1.738 | 5.279 ± 0.020 |

- Base DDQN is 2–32% worse than a tuned threshold rule.
- With reward centering and learning-rate decay ("refined"), DDQN matches the heuristic in every scenario. It does not clearly beat it: the differences are at most 0.14%.
- With a penalty on failures, Multi-Critic DDQN follows the heuristics' cost–failure trade-off curve (figure below).

![Cost rate vs. system failures on the four-component scenario](results/figures/pareto_gp_K4_fr-v2.png)

## What the parity means (insight experiments, 2026-11-30)

The questions and hypotheses were written down before the runs; see E10 to E16 in the [experiment log](docs/experiment-log.md). Two methods are called different only if their cost rates differ by at least 1% with the same sign for all five training seeds.

| Question | Result |
|---|---|
| How close to the optimum are the rules? | With two components the tuned two-level rule is 0.05–0.12% above the exact optimum in the paper's scenarios, and refined DDQN 0.05–0.21%. Parity was parity next to the optimum. |
| Which machine conditions break that? | Over 64 conditions (six factors, two levels each) the two-level rule stays within 1% of the optimum. A single threshold per component is 1% or more above it in 26 conditions, up to 10.8%, whenever there is a set-up cost. |
| A downtime cost that changes over time | A rule that does not know the calendar is up to 3.0% above the optimum. A rule with separate thresholds for peak and off-peak intervals is at parity with DDQN for two components and 1.0–1.7% better than DDQN for six. DDQN without the calendar in its state is worse than the rule without it. |
| A cap on replacements per inspection | With two components the threshold rule is 0.13–0.92% above the optimum and at parity with DDQN. With six components DDQN is 0.3–1.5% above the rule. |
| What rule does a learned policy amount to? | Under the two-component cap a depth-3 tree reproduces 97.6% of the optimal policy's actions, and the tree extracted from DDQN has the same structure. With six components and no cap, the depth-2 tree is the two-level rule. |
| A wrong degradation model | A policy moved to a machine that degrades differently loses at most 1.4% (four components) or 1.8% for the rule and 3.4% for DDQN (six components). |
| Cost of obtaining a policy | With the procedures used here, tuning a rule took 14 to 18 times as many simulated steps as one DDQN seed. |
| Tabular agents and Q overestimation | With 5 bins per component SARSA and Q-learning are about 4% above the optimum; finer tables are worse at the same training budget. Base DQN's Q-values are 4–9% too optimistic, base DDQN's within 1%. |

In short: DDQN did not beat a well-tuned rule that had the same information. Its use was elsewhere: it reached the neighbourhood of the optimum under new conditions with unchanged settings, and a tree fitted to it showed what a rule was missing. Where the model applies in industry is surveyed in [docs/industry-applications.md](docs/industry-applications.md).

Full numbers, settings and dates are in the [experiment log](docs/experiment-log.md).

## Problem in brief

- **System**: K components in series. Each degrades by its own random process plus a process shared by all. A component fails when its degradation reaches its threshold, and the machine stays down until the next inspection.
- **State**: for each component, a working flag and the degradation ratio `d_i / δ_i`.
- **Action**: replace any subset of components (2^K actions).
- **Reward**: minus the downtime cost and replacement cost of the interval.
- **Metric**: cost rate = (inspection + downtime + replacement cost) / horizon, with horizon 1000 and inspection every 10 time units.

## Quick start

Python 3.12. Run everything from the repository root.

```bash
pip install -r requirements.txt
python -m pytest                                   # 41 tests, about 10 minutes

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

# insight experiments
python -m scripts.dp_benchmark --scenario cpp_A cpp_B gp_K2     # exact optimum for two components
python -m scripts.headroom --scenario gp_K2s_cal4 --families    # optimum and tuned rules for one scenario
python -m scripts.extract_rules --scenario gp_K2s_cap1 --source dp   # decision trees from a policy
python -m scripts.sweep_k2                                      # analysis of the 64-condition sweep
python -m scripts.eval_cross --base gp_K6s                      # policies moved to a changed machine
python -m scripts.analyze_gap --scenario gp_K2s_cap1 gp_K2s_cal4   # gaps with the decision rule
python -m scripts.q_overestimation                              # logged against realised Q, DQN and DDQN
```

## Layout

```
cbm/        simulator: degradation processes, scenarios and their variants, Gymnasium environment, metrics,
            dynamic programming on a grid (dp.py)
policies/   fixed rules, threshold heuristics (single, two-level, calendar, advance), tuning
agents/     tabular (MC, SARSA, Q-learning), DQN / DDQN, Multi-Critic DDQN
scripts/    validation, tuning, training, batch runs, summaries, figures, and the insight experiments
tests/      pytest suite
results/    one folder per run, plus summary tables and figures
docs/       problem definition, experiment log, industry survey
```

## Status

Work in progress. Still to do: the condition sweep with four components and trained agents, and the report. Limits of what is shown above: the optimum is known for two components only, and every number comes from simulation with made-up parameters.

## Reference

Zhang, N., & Si, W. (2020). Deep reinforcement learning for condition-based maintenance planning of multi-component systems under dependent competing risks. *Reliability Engineering & System Safety*, 203, 107094. [doi:10.1016/j.ress.2020.107094](https://doi.org/10.1016/j.ress.2020.107094)
