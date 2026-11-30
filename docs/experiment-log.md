# Experiment log

Dated record of every experiment run in this project. New entries go at the end, under their date.

**Last updated:** 2026-11-18. Covers all runs up to 2026-11-17 (218 evaluated RL runs).

## Current status (2026-11-18)

Cost rate on the test episodes, lower is better.

| Scenario | Reference heuristic | DDQN, base | DDQN-v2 | Picked run − heuristic |
|---|---:|---:|---:|---:|
| `cpp_A` | 5.074 | 5.217 ± 0.174 | 5.072 ± 0.005 | −0.006 ± 0.002 (−0.12%) |
| `cpp_B` | 6.810 | 7.013 ± 0.216 | 6.807 ± 0.004 | −0.007 ± 0.002 (−0.10%) |
| `gp_K2` | 6.897 | 7.022 ± 0.102 | 6.887 ± 0.002 | −0.006 ± 0.002 (−0.09%) |
| `gp_K4` | 11.461 | 12.560 ± 0.596 | 11.456 ± 0.008 | −0.012 ± 0.004 (−0.10%) |
| `gp_K6s` | 5.281 | 6.970 ± 1.738 | 5.279 ± 0.020 | −0.018 ± 0.008 (−0.33%) |

- Refined DDQN (v2) matches the tuned threshold heuristics in all five scenarios. The seed-mean difference is −0.14% to −0.03%.
- The run picked on validation episodes is 0.09–0.33% below the heuristic. This is parity, not a meaningful advantage.
- The two refinements that matter are reward centering and learning-rate decay (E6).

## Conventions

- **Metric**: cost rate = (inspection + downtime + replacement cost) / H, with H = 1000.
- **Test episodes**: 1000 episodes, seeds 10000–10999, the same for every policy.
- **Heuristic tuning episodes**: 100 episodes, seeds 0–99.
- **RL validation episodes**: 100 episodes, seeds 5000–5099. Used for checkpoint selection and for picking one run among seeds.
- **"± x" after an RL number**: SD over training seeds of the per-seed test means.
- **Reference heuristic**: the threshold rule with the lowest cost on the tuning episodes (`policies.tuning.best_heuristic`).
- **Picked run − heuristic**: the RL run with the best validation cost, compared with the reference heuristic on the same test episodes. "±" is the standard error of the paired difference.
- **Times** are local (KST) and come from the timestamps of the result files.
- **Raw outputs**: `results/<method>_<scenario>_s<seed>/`. Aggregate: `results/summary.csv` (`python -m scripts.summarize`).

### Scenarios

| Name | K | Actions | Description |
|---|---:|---:|---|
| `cpp_A` | 2 | 4 | Compound Poisson shocks, no shared process (paper, Tables 1–2) |
| `cpp_B` | 2 | 4 | Compound Poisson shocks plus shared shocks (paper) |
| `gp_K2` | 2 | 4 | Gamma process plus shared gamma process (paper, Table 6) |
| `gp_K2_joint`, `gp_K12` | 2, 12 | – | Paper scenarios, used only for simulator validation |
| `gp_K4` | 4 | 16 | Our own: four components with different rates and costs |
| `gp_K4_fr` | 4 | 16 | `gp_K4` with forced repair: failed components are always replaced |
| `gp_K6s` | 6 | 64 | Our own: six heterogeneous components, downtime cost 30, set-up cost 30 per visit |

### Method names

| Name in `results/` | Meaning |
|---|---|
| `dqn`, `ddqn` | Base agent: MLP 64-64, Adam 1e-3 (constant), batch 64, buffer 100k, target copy every 500 steps, ε 1.0 → 0.05 over the first 30%, γ = 0.99, 200k steps |
| `*-v2` | Base + dueling head + reward centering + linear learning-rate decay to 5% + checkpoint selection (validation every 5000 steps in the second half) |
| `ddqn-v2L` | v2 with 128 hidden units and 400k steps |
| `mcddqn-f<f>-r0` | Multi-Critic DDQN with weights `(c_D, 1, f, 0)` on (downtime, replacement cost, system failures, replacements) |
| `ddqn-ab-*` | Add-one ablation: `base`, `lr`, `ctr`, `duel`, `all` |
| `ddqn-lo-*` | Leave-one-out from v2: `dueling`, `center`, `lrdecay`, `ckpt` |
| `mc_b10`, `sarsa_b10`, `qlearning_b10` | Tabular agent with 10 bins per component (`mc` here is Monte Carlo control) |

---

## 2026-11-17

### E0. Simulator validation against the paper's fixed rules (18:01)

`python -m scripts.validate_env`. 1000 episodes per rule. The paper fixes the first action to "do nothing" (99 decisions); the script corrects for this.

| Scenario | Rule | Ours | Paper | Difference |
|---|---|---:|---:|---:|
| `cpp_A` | a: do nothing | 15.86 | 15.85 | +0.01 |
| `cpp_A` | b: replace 1 | 17.84 | 17.82 | +0.02 |
| `cpp_A` | c: replace 2 | 19.95 | 19.95 | 0.00 |
| `cpp_A` | d: replace all | 8.50 | 8.49 | +0.01 |
| `cpp_A` | e: replace failed | 6.43 | 6.43 | 0.00 |
| `cpp_B` | a: do nothing | 15.95 | 15.93 | +0.02 |
| `cpp_B` | b: replace 1 | 17.93 | 17.89 | +0.04 |
| `cpp_B` | c: replace 2 | 20.50 | 20.40 | +0.10 |
| `cpp_B` | d: replace all | 9.28 | 9.18 | +0.10 |
| `cpp_B` | e: replace failed | **8.00** | 7.24 | **+0.76** |
| `gp_K2` | a: do nothing | 15.97 | 15.96 | +0.01 |
| `gp_K2` | b: replace 1 | 17.95 | 17.94 | +0.01 |
| `gp_K2` | c: replace 2 | 20.74 | 20.74 | 0.00 |
| `gp_K2` | d: replace all | 8.35 | 8.35 | 0.00 |
| `gp_K2` | e: replace failed | 9.08 | 9.12 | −0.04 |
| `gp_K2_joint` | d: replace all | 7.36 | 7.36 | 0.00 |
| `gp_K12` | a: do nothing | 20.83 | 20.88 | −0.05 |
| `gp_K12` | d: replace all | 24.98 | 25.01 | −0.03 |
| `gp_K12` | e: replace failed | **18.69** | 19.12 | **−0.43** |

- 15 of 19 values are within 0.05 of the paper, and 2 more are within 0.11.
- Two values do not match: "replace failed" on `cpp_B` (+0.76) and on `gp_K12` (−0.43). Both are unresolved (see Open issues).

### E1. Threshold heuristics, grid search (17:47–17:56; `gp_K6s` at 19:34)

`python -m scripts.tune_heuristics --scenario <name>`. Thresholds from 0.10 to 1.00 in steps of 0.05.

- **Single threshold**: replace component i when `d_i / δ_i ≥ θ`. One θ per component for K = 2 (361 candidates), a common θ for K ≥ 4 (19 candidates).
- **Two-level** (opportunistic): if any component is failed or above θ_U, replace every component above θ_L (171 candidates).
- Both rules always replace failed components.

| Scenario | Single: θ | Single: test | Two-level: (θ_L, θ_U) | Two-level: test |
|---|---|---:|---|---:|
| `cpp_A` | (0.70, 0.60) | 5.073 | (0.60, 0.65) | 5.089 |
| `cpp_B` | (0.60, 0.55) | 6.805 | (0.60, 0.65) | 6.813 |
| `gp_K2` | (0.60, 0.60) | 6.897 | (0.55, 0.60) | 6.898 |
| `gp_K4` | 0.70 | 11.461 | (0.65, 0.70) | 11.460 |
| `gp_K6s` | 0.70 | 6.135 | (0.40, 0.80) | 5.274 |

- Without a set-up cost, the two rule families are within 0.02 of each other.
- With a set-up cost (`gp_K6s`), grouping replacements matters: the two-level rule is 14% cheaper than the single threshold.

### E2. Per-component thresholds, coordinate descent (19:19–19:44)

`python -m scripts.tune_heuristics_cd --scenario <name>`. Starts from the grid winner and moves one threshold at a time (4 sweeps, same tuning episodes).

| Scenario | Single, per component: test | Two-level, per component: test | Reference heuristic |
|---|---:|---:|---|
| `cpp_A` | 5.073 | 5.074 | two-level, per component |
| `cpp_B` | 6.805 | 6.810 | two-level, per component |
| `gp_K2` | 6.897 | 6.897 | single (0.60, 0.60) |
| `gp_K4` | 11.461 | 11.461 | two-level, per component |
| `gp_K6s` | 6.130 | 5.281 | two-level, per component |

- Per-component thresholds give no measurable gain on the test episodes. In every scenario the best per-component rule is within 0.007 of the best grid rule from E1, which is within the standard error of a test mean (0.007–0.013).
- The reference heuristic is chosen on the tuning episodes, so it is not always the best on the test episodes. On `cpp_B` the single rule scores 6.805 and on `gp_K6s` the grid two-level rule scores 5.274, both slightly below the reference.
- The same tuning was run on `gp_K4_fr` with failure penalties 0, 50, 150, 400, 1000 (19:42–20:11) for E8.

### E3. Tabular agents, first run (17:32–17:35)

`python -m scripts.train_tabular`. `cpp_A`, 10 bins per component, 5000 training episodes, 1 seed, 300 test episodes.

| Algorithm | Cost rate |
|---|---:|
| SARSA | 5.440 |
| Q-learning | 6.366 |
| Monte Carlo control | 6.473 |
| Reference heuristic | 5.074 |

- Preliminary only: one seed, one bin count. Repeats and bin-count sensitivity are pending.

### E4. Base DQN and DDQN (17:35–17:45)

`python -m scripts.train_dqn --scenario <name> [--double]`. 5 seeds, 200k steps.

| Scenario | Paper DDQN | DQN, base | DDQN, base | Reference heuristic |
|---|---:|---:|---:|---:|
| `cpp_A` | 5.08 | 5.125 ± 0.041 | 5.217 ± 0.174 | 5.074 |
| `cpp_B` | 6.31 | 7.147 ± 0.327 | 7.013 ± 0.216 | 6.810 |
| `gp_K2` | 6.90 | 6.948 ± 0.036 | 7.022 ± 0.102 | 6.897 |
| `gp_K4` | – | – | 12.560 ± 0.596 | 11.461 |

- Base agents are 0.7–10% above the tuned heuristic, with large variation between seeds.
- DDQN is not consistently better than DQN: it is worse in two of three scenarios.
- On `cpp_B` even the tuned heuristic (6.810) is 0.5 above the paper's DDQN value. This agrees with the E0 mismatch on that scenario: our scenario B appears harsher than the paper's (inference).

### E5. Multi-Critic DDQN, base training (17:45–17:58)

`python -m scripts.train_dqn --double --multicritic --fail-penalty <f>`.

**(a) Cost weights only (f = 0).** Should equal DDQN, because the weighted sum is the same reward.

| Scenario | Multi-Critic, f = 0 | DDQN, base |
|---|---:|---:|
| `cpp_A` (5 seeds) | 5.228 ± 0.131 | 5.217 ± 0.174 |
| `gp_K2` (5 seeds) | 7.026 ± 0.110 | 7.022 ± 0.102 |
| `gp_K4` (3 seeds) | 11.767 ± 0.134 | 12.560 ± 0.596 |

- The two agree only within the large seed noise of base training. The clean check is in E7.

**(b) Failure penalty without forced repair** (`gp_K4`, 3 seeds).

| f | System failures | Downtime (of 1000) | Cost rate |
|---:|---:|---:|---:|
| 0 | 69.7 | 276 | 11.77 |
| 50 | 14.4 | 732 | 15.80 |
| 150 | 6.2 | 823 | 15.78 |
| 400 | 1.0 | 982 | 17.60 |
| 1000 | 1.1 | 976 | 17.55 |

- The agent learns to fail once and leave the machine down: a stopped machine cannot fail again. This minimises the failure count but is not maintenance.
- Fix: scenario `gp_K4_fr`, where failed components are always replaced. All later multi-objective runs use it.

**(c) Failure penalty with forced repair** (`gp_K4_fr`, 3 seeds). Objective J_f = cost rate + f × failures / H.

| f | Multi-Critic, base | Grid heuristic | Difference |
|---:|---:|---:|---:|
| 0 | 11.932 | 11.461 | +4.1% |
| 50 | 14.679 | 14.205 | +3.3% |
| 150 | 17.540 | 16.826 | +4.2% |
| 400 | 22.074 | 20.754 | +6.4% |
| 1000 | 32.350 | 29.254 | +10.6% |

- The degenerate policy is gone, but base training is still 3–11% behind the heuristic.

### E6. Which training refinements matter (19:24–19:29, 19:59–20:05)

DDQN, 3 seeds per variant, 200k steps.

**Add one refinement to the base agent.**

| Variant | `cpp_A` | `gp_K4` |
|---|---:|---:|
| Base | 5.230 ± 0.222 | 12.411 ± 0.106 |
| + learning-rate decay | 5.079 ± 0.004 | 11.521 ± 0.024 |
| + reward centering | 5.086 ± 0.010 | 11.510 ± 0.030 |
| + dueling head | 5.109 ± 0.032 | 13.312 ± 2.302 |
| All four (= v2) | 5.074 ± 0.007 | 11.455 ± 0.006 |
| Reference heuristic | 5.074 | 11.461 |

**Remove one refinement from v2** (`gp_K4`).

| Variant | Cost rate |
|---|---:|
| v2 | 11.455 ± 0.006 |
| v2 without dueling head | 11.453 ± 0.006 |
| v2 without checkpoint selection | 11.457 ± 0.001 |
| v2 without learning-rate decay | 11.479 ± 0.002 |
| v2 without reward centering | 11.506 ± 0.001 |

- Learning-rate decay and reward centering each close most of the gap, and removing either one makes v2 worse.
- The dueling head and checkpoint selection can be removed without loss. Dueling alone is unstable on `gp_K4`.
- Likely cause (inference): the gap between the best and second-best action is tiny compared with the Q-values themselves, so a constant learning rate keeps flipping the greedy action. Centering removes the common offset; decay removes the noise.

### E7. Refined training (v2) on all scenarios (19:37–20:00)

`--dueling --center --lr-end 0.05 --eval-every 5000 --tag v2`. 5 seeds.

| Scenario | Reference heuristic | DQN-v2 | DDQN-v2 | Multi-Critic-v2, f = 0 |
|---|---:|---:|---:|---:|
| `cpp_A` | 5.074 | 5.074 ± 0.001 | 5.072 ± 0.005 | 5.075 ± 0.004 |
| `cpp_B` | 6.810 | 6.803 ± 0.002 | 6.807 ± 0.004 | – |
| `gp_K2` | 6.897 | 6.889 ± 0.002 | 6.887 ± 0.002 | 6.888 ± 0.001 |
| `gp_K4` | 11.461 | 11.462 ± 0.006 | 11.456 ± 0.008 | – |
| `gp_K4_fr` | 11.461 | – | 11.460 ± 0.006 | 11.468 ± 0.010 |

Run picked on validation episodes, compared with the reference heuristic on the same test episodes:

| Scenario | Picked run | Cost rate | Difference |
|---|---|---:|---:|
| `cpp_A` | DDQN-v2, seed 4 | 5.068 | −0.006 ± 0.002 |
| `cpp_B` | DDQN-v2, seed 3 | 6.802 | −0.007 ± 0.002 |
| `gp_K2` | DDQN-v2, seed 3 | 6.890 | −0.006 ± 0.002 |
| `gp_K4` | DDQN-v2, seed 0 | 11.449 | −0.012 ± 0.004 |

- All three agents reach the heuristic's level. Seed-to-seed SD drops from 0.04–0.60 (base) to at most 0.010.
- DQN-v2 and DDQN-v2 differ by at most 0.006. Multi-Critic with cost weights matches DDQN, as it should.
- The picked runs are about 0.1% below the heuristic. The difference is 2.4–3.2 standard errors, so it is probably real, but it is too small to matter.

### E8. Cost–failure trade-off with refined Multi-Critic DDQN (19:52–20:00; aggregated 20:22)

`python -m scripts.pareto --scenario gp_K4_fr --tag v2`. 5 seeds per penalty. The heuristic is re-tuned for each penalty (E2). Figure: `results/figures/pareto_gp_K4_fr-v2.png`.

| f | Heuristic: cost rate | Heuristic: failures | Multi-Critic: cost rate | Multi-Critic: failures | Objective J_f, heuristic | Objective J_f, Multi-Critic | Difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.461 | 66.8 | 11.468 | 65.7 | 11.461 | 11.468 ± 0.010 | +0.07% |
| 50 | 12.117 | 41.0 | 12.039 | 41.2 | 14.166 | 14.101 ± 0.003 | −0.45% |
| 150 | 13.997 | 18.2 | 13.976 | 18.6 | 16.719 | 16.762 ± 0.012 | +0.25% |
| 400 | 14.647 | 14.9 | 14.748 | 14.8 | 20.597 | 20.660 ± 0.016 | +0.30% |
| 1000 | 14.867 | 14.4 | 15.049 | 14.2 | 29.233 | 29.274 ± 0.015 | +0.14% |

- Multi-Critic follows the heuristics' trade-off curve within −0.5% to +0.3% of the objective. Base training was 3–11% behind (E5c).
- Raising the penalty from 0 to 1000 cuts failures from 66 to 14 per episode and raises the cost rate from 11.5 to 15.0.

### E9. Harder scenario `gp_K6s` (heuristics 19:34–19:44; RL 20:10–20:19)

Added to test whether the earlier scenarios were simply too easy. 64 actions and a set-up cost, so replacements should be grouped. 5 seeds per RL method.

| Policy | Cost rate | Failures | Replacements |
|---|---:|---:|---:|
| Single threshold 0.70 | 6.135 | 6.6 | 118.7 |
| Two-level (0.40, 0.80) | 5.274 | 6.5 | 140.2 |
| Two-level, per component (reference) | 5.281 | 6.3 | 141.6 |
| DDQN, base | 6.970 ± 1.738 | 3.5 | 201.9 |
| DDQN-v2 | 5.279 ± 0.020 | 5.5 | 145.1 |
| DDQN-v2L (128 hidden, 400k steps) | 5.281 ± 0.013 | 5.3 | 145.9 |

- Base DDQN fails here: seeds range from 5.99 to 10.06, and it replaces far too often.
- DDQN-v2 reaches the two-level heuristic's level. A larger network and twice the training give the same value.
- Picked run (DDQN-v2 seed 4, chosen among the 10 v2 and v2L runs): 5.263, which is −0.018 ± 0.008 (−0.33%) against the reference heuristic.
- RL and the heuristic converge to the same value again. Threshold-type rules are probably close to optimal for this problem family (inference).

---

## Open issues

- **`cpp_B` does not match the paper.** "Replace failed" gives 8.00 against 7.24, and the best policies sit near 6.81 against the paper's DDQN 6.31. Five hypotheses about the shared-shock model were tested and rejected.
- **`gp_K12` "replace failed"** gives 18.69 against 19.12.
- **No clear RL advantage yet.** A scenario where threshold rules stop being near-optimal is needed, for example a limit on replacements per visit or a downtime cost that changes over time.
- **Tabular agents**: one seed only. Repeats and bin-count sensitivity are pending.
- **Not yet run**: sensitivity to the inspection interval and to shared degradation; Q-value overestimation of DQN against DDQN; a smaller discretisation step for the gamma process (currently 0.1).
- **`r_bar`** (the average reward learned by centering) is saved in `config.json` only for runs made after 2026-11-17 20:23. Earlier v2 runs do not have it.

## Entry template

```markdown
### E<n>. <title> (<HH:MM–HH:MM>)

`<command>`. <scenario, seeds, steps, anything that differs from the conventions>

| ... | ... |

- <what the numbers show>
- <what to do next, or "(inference)" for an explanation that was not tested>
```
