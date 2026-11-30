# DRL4IM — Condition-Based Maintenance of a Multi-Component Machine with Deep RL

Term project for the graduate course *Deep Reinforcement Learning for Intelligent Manufacturing* (제조지능화를 위한 심층강화학습).

At every periodic inspection, an agent decides which components of a machine to replace. This repository contains the simulator, tuned threshold heuristics, and value-based RL agents (tabular MC / SARSA / Q-learning, DQN, DDQN, Multi-Critic DDQN) for that decision.

The problem setting follows [Zhang & Si (2020)](#reference). Reproducing the paper is the starting point, not the goal. On top of it, this project adds:

- **Tuned threshold heuristics as the baseline.** The paper compares RL only with fixed rules.
- **Four objectives per step**: downtime, replacement cost, system failures, number of replacements.
- **Multi-Critic DDQN**: one Q-head per objective, actions chosen by the weighted sum of the heads.
- **Larger scenarios of our own**: four components, and six heterogeneous components with a set-up cost.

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
python -m pytest                                   # 18 tests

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

## Layout

```
cbm/        simulator: degradation processes, scenarios, Gymnasium environment, metrics
policies/   fixed rules, threshold heuristics, tuning (grid search, coordinate descent)
agents/     tabular (MC, SARSA, Q-learning), DQN / DDQN, Multi-Critic DDQN
scripts/    validation, tuning, training, batch runs, summaries, figures
tests/      pytest suite
results/    one folder per run, plus summary tables and figures
docs/       problem definition, experiment log
```

## Status

Work in progress. Still to do: full tabular experiments, sensitivity analysis (inspection interval, shared degradation), and a scenario where threshold rules stop being near-optimal.

## Reference

Zhang, N., & Si, W. (2020). Deep reinforcement learning for condition-based maintenance planning of multi-component systems under dependent competing risks. *Reliability Engineering & System Safety*, 203, 107094. [doi:10.1016/j.ress.2020.107094](https://doi.org/10.1016/j.ress.2020.107094)
