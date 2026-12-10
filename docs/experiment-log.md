# Experiment log

Dated record of every experiment run in this project. New entries go at the end, under their date.

**Last updated:** 2026-12-10 (E24–E31 run; Marcel ran the E21 re-scoring and the calendar case of E23; E20 and E22 run by Yeongchan). Before that: 2026-12-07 (E19 run; E20–E23 implemented and pre-registered); 2026-11-30, which covered all runs up to that day: the 218 RL runs of 2026-11-17, and the experiments E10–E18 of 2026-11-30 (75 more RL runs, 45 tabular runs, and rule tunings on 100 scenarios, 64 of them in the condition sweep).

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

## What the parity means (2026-11-30, E10–E16)

- **Parity was parity next to the optimum.** With two components the tuned two-level rule is 0.05–0.12% above the exact optimum and DDQN-v2 0.05–0.21% (E10, E10b).
- **The two-level rule is near-optimal across machine conditions.** Over 64 conditions it stays within 1% of the optimum; a single threshold does not as soon as there is a set-up cost (E11).
- **DDQN beat a rule only where the rule lacked information.** With a downtime cost that changes over time, the rule without the calendar is up to 3.0% above the optimum. A rule with the same information is at parity with DDQN for two components and 1.0–1.7% better for six (E13).
- **Under a replacement cap the rule holds.** It is at parity with DDQN for two components and 0.3–1.5% better for six, once the priority among components is tuned as well (E14).
- **A trained policy can be read.** Shallow trees reproduce 97–98% of the decisions for two components and show what a rule is missing; with six components and extra conditions the agreement drops to about 80% (E15).
- **A wrong degradation model costs little** for either kind of policy; with six components the rule loses less (E12).
- **Tuning a rule was not cheaper than training.** It took 14 to 18 times as many simulated steps as one DDQN seed (E16).
- **Two carry-over items are done.** DQN's Q-values are 4–9% too optimistic and DDQN's are within 1% (E17). The best tabular agents (5 bins) are about 4% above the optimum, and finer tables are worse at the same training budget (E18).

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
| `gp_K2s` | 2 | 4 | Components 1 and 2 of `gp_K6s`: slow degradation and a set-up cost, small enough for the exact optimum |
| `<base>_cap<m>` | – | fewer | At most m replacements per inspection (2026-11-30) |
| `<base>_cal<r>` | – | – | Downtime cost with a peak/off-peak ratio r over a cycle of 10 inspections; `_blind` hides the cycle position (2026-11-30) |
| `f2_<six digits>`, `f4_<…>` | 2, 4 | 4, 16 | Conditions of the factorial sweep E11 (`cbm/variants.py`) |
| `gp_K4_<change>`, `gp_K6s_<change>` | 4, 6 | 16, 64 | Machines with a changed degradation process, E12 |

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
| `dp-finite`, `dp-stationary` | Exact optimum by dynamic programming (two components): of the reported metric, and for a policy that does not know the remaining time |
| `rule-blind`, `rule-single`, `rule-two` | Threshold rules retuned with 300 episodes per candidate (`scripts/headroom.py`): the one chosen on validation episodes, and each family |
| `rule-phase2`, `rule-phase3`, `rule-advance` | Rules with calendar-dependent thresholds, and with an advance under a replacement cap |
| `tree<d>-<source>` | Decision trees of depth d extracted from a policy (`scripts/extract_rules.py`) |
| `cross-<method>` | A policy of the base scenario evaluated on a changed machine (`scripts/eval_cross.py`) |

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

## 2026-11-30

### Plan for the insight experiments (E10–E16), written before they were run

Parity with tuned threshold rules is the result so far. The next experiments ask when that parity holds and when it breaks. Questions, hypotheses and decision rules are fixed here first; a result that contradicts a hypothesis is reported as it is.

| | Question | Hypothesis | Experiment |
|---|---|---|---|
| Q1 | How close to optimal are the threshold rules? | With two components the gap to the optimum is below 1%: there is no headroom for RL | E10 |
| Q2 | Under which machine conditions does that closeness break? | In stationary, unconstrained problems it stays within 1% whatever the set-up cost, shared share or cost ratio | E11 |
| Q3 | What happens under conditions a fixed rule cannot express? | With a production calendar and with a cap on replacements per inspection, fixed thresholds fall behind; a rule given the same information closes only part of the gap | E13, E14 |
| Q4 | What rule does the learned policy amount to? | A shallow rule reproduces most decisions, and turning it back into a heuristic closes most of the gap | E15 |
| Q5 | Which is safer when the degradation model is wrong? | No hypothesis (both are functions of d/δ); exploratory | E12 |
| Q6 | What does it cost to obtain a policy? | Tuning a rule is cheaper for few components; rule design and tuning grow with the complexity of the conditions | E16 |

Decision rules for all of them:

- **Replication unit**: the training seed (5 per cell, 3 in screening). The 1000 test episodes of one trained network are repeated measurements of that network and are used only for paired differences.
- **Response**: gap = (cost rate of the method − cost rate of the reference) / cost rate of the reference, on the same test episodes.
- **"Different"** means a gap of at least 1% with the same sign in every seed. Anything smaller is reported as parity.
- **Fair baseline**: when the agent is given new information (for example the calendar phase), a rule that uses the same information is tuned as well, and the number of simulations spent on tuning is recorded.
- **Order** (changed after a design review on the same day): E10, replacement cap (E14), informed rules, rule extraction (E15), calendar (E13), condition sweep (E11), robustness (E12).

Not blind: before this section was written, a prototype of E10 and one coarse run (grid 20, 200 episodes) had already shown the optimum about 0.2% below the reference rule on `cpp_A`. Q1 is therefore a confirmation, not a prediction.

Facts taken from the existing results on the same day (`results/*/eval.csv`): under the best policies `gp_K4` fails in about 65 of 100 inspection intervals and is down 22% of the time, with 1.9 replacements per inspection; `gp_K6s` fails 5–6 times, is down 1.5% of the time, with 1.4 replacements per inspection. The paper-like settings leave the policy little to choose, which may be one reason for the parity (inference).

### E10. Exact benchmark for two components (12:10–12:25)

`python -m scripts.dp_benchmark --scenario cpp_A cpp_B gp_K2 --grid 20 40 60 --paths 20000 --save-grid 40`. Dynamic programming on a grid of post-decision states (`cbm/dp.py`): n + 1 ratio nodes per component plus one "failed" node, one inspection interval simulated from every node with the same 20,000 sampled paths, bilinear interpolation between nodes. Three objectives were solved: finite horizon (100 inspections, no discount; the optimum of the reported metric), γ = 0.99 (the problem the agents solve) and long-run average cost. Each DP policy was then scored in the simulator on the test episodes. Those simulated values are the reference, not the values inside the grid model.

Grid 40, cost rate on the test episodes:

| Scenario | Replace failed | Reference rule | DDQN-v2 (5 seeds) | DP, γ = 0.99 | DP, finite horizon | DP finite − rule |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_A` | 6.428 | 5.074 | 5.072 ± 0.005 | 5.064 | 5.061 | −0.013 ± 0.002 (−0.25%) |
| `cpp_B` | 8.001 | 6.810 | 6.807 ± 0.004 | 6.801 | 6.798 | −0.011 ± 0.003 (−0.16%) |
| `gp_K2` | 9.077 | 6.897 | 6.887 ± 0.002 | 6.885 | 6.884 | −0.013 ± 0.002 (−0.19%) |

- **Q1 confirmed.** The tuned threshold rule is 0.16–0.25% above the optimum. The DDQN-v2 seed mean is 0.05–0.21% above it. Parity between the two was parity at the optimum: there was nothing left to gain.
- **Grid convergence.** Grids 20, 40 and 60 give finite-horizon costs within 0.002 of each other in every scenario (for example `cpp_B`: 6.7997, 6.7985, 6.7981), which is the size of the paired standard error.
- **Discounting costs nothing measurable.** The γ = 0.99 policy is 0.001–0.003 (0.01–0.05%) above the finite-horizon policy. The γ = 0.99 and average-cost policies choose the same action in at least 99.9% of grid states.
- **Values inside the grid model are biased** by up to 0.5% (`cpp_B`: 6.835 in the model against 6.798 simulated), which is why the simulated value is used.
- **`cpp_B` and the paper.** The paper's DDQN value (6.31) is 7.2% below the optimum of our simulator (6.798). No policy can reach 6.31 in our model, so the mismatch comes from the model definition, not from training.

### E10b. Rules retuned with more episodes, and the stationary optimum (12:56–13:09)

`python -m scripts.headroom --scenario <name> --families` for `cpp_A`, `cpp_B`, `gp_K2`. Two changes against E10: (1) the rules are tuned again with 300 episodes per candidate and a grid twice as fine (`policies.tuning.tune_two_level`), and the family is chosen on 300 validation episodes; (2) besides the finite-horizon optimum the script scores the best policy that does not know how much of the episode is left ("stationary optimum": the finite-horizon solution at mid-episode, used at every step). Rules and agents do not know the remaining time either, so this is the limit they can reach.

| Scenario | Optimum | Stationary optimum | Two-level rule | Single-threshold rule | Rule of E10 | DDQN-v2 |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_A` | 5.0612 | 5.0634 (+0.04%) | 5.0657 (+0.09%) | 5.0657 (+0.09%) | 5.0738 (+0.25%) | 5.0720 (+0.21%) |
| `cpp_B` | 6.7985 | 6.8008 (+0.03%) | 6.8021 (+0.05%) | 6.8148 (+0.24%) | 6.8096 (+0.16%) | 6.8067 (+0.12%) |
| `gp_K2` | 6.8838 | 6.8849 (+0.02%) | 6.8920 (+0.12%) | 6.8968 (+0.19%) | 6.8968 (+0.19%) | 6.8869 (+0.05%) |

- With more tuning episodes the two-level rule is 0.05–0.12% above the optimum, down from 0.16–0.25%. Part of the earlier gap was tuning noise: 100 episodes per candidate were too few to tell neighbouring thresholds apart.
- Knowing the remaining time is worth 0.02–0.04% here. On the slow-degradation machine `gp_K2s` it is worth 0.23% (2.8627 against 2.8692), because a replacement near the end of the episode is mostly wasted.
- In `cpp_A` and `cpp_B` the retuned rule is now slightly below the DDQN-v2 seed mean. All of these differences are far below the 1% decision threshold.

### E16. Cost of obtaining a policy (12:22)

`python -m scripts.acquisition_cost`. Counts simulated environment steps from saved files. Rule: (grid-search candidates + coordinate-descent candidates) × 100 episodes × 100 steps. DDQN-v2: training steps plus validation episodes of one seed. "First check" is the first validation check at which the run was within 0.5% of the reference rule on the validation episodes (checks start at 100k steps).

| Scenario | K | Rule candidates | Rule steps | DDQN-v2 steps, one seed | DDQN ÷ rule | First check within 0.5% (median of 5 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_A` | 2 | 685 | 6.85M | 0.41M | 0.060 | 100k |
| `cpp_B` | 2 | 651 | 6.51M | 0.41M | 0.063 | 100k |
| `gp_K2` | 2 | 642 | 6.42M | 0.41M | 0.064 | 100k |
| `gp_K4` | 4 | 567 | 5.67M | 0.41M | 0.072 | 100k |
| `gp_K6s` | 6 | 728 | 7.28M | 0.41M | 0.056 | 120k |

- **The first half of Q6 is contradicted.** With the procedures used here, tuning the rule took 14–18 times as many simulated steps as one DDQN-v2 seed, and about 3 times as many as all five seeds. All five seeds were within 0.5% of the rule at the first check in every scenario.
- **What the comparison does not show.** (1) The tuning procedure was not built to be frugal; a smaller search might find the same rule. (2) The first check is at 100k steps, so the true crossing may be earlier. (3) The DDQN count leaves out the runs that found the v2 settings (E6). (4) Steps are not time: a training step includes a network update. Wall-clock time was not compared.
- The number of rule candidates does not grow with K here, because the grid search covers two shared parameters and coordinate descent is linear in K. The second half of Q6 (cost under more complex conditions) is checked in E13 and E14, where the simulations spent on each rule are recorded.

### E13. Production calendar: a downtime cost that changes over time (12:19–14:48)

New condition (`cbm/config.py`, `c_D_profile`): the downtime cost is multiplied by a profile with a period of 10 inspections, off-peak for the first five intervals and peak for the last five. The multipliers average 1; the peak/off-peak ratio is 2, 4 or 8. The observation gains the position in the cycle (one-hot, 10 entries). Scenarios `gp_K2s_cal<r>` (two components, exact optimum available) and `gp_K6s_cal<r>`; `*_cal4_blind` has the same costs with the position hidden.

- DDQN-v2, 5 seeds each, settings unchanged: `python -m scripts.run_batch results/jobs_e13_e14.txt --workers 14` (12:19–13:05).
- Rules and optimum: `python -m scripts.headroom --scenario <name> --families` (two components 12:56–13:58; six components with `--tune-episodes 200`, 13:10–14:48).
- `rule-blind`: the two-level rule tuned under the calendar without seeing it. `rule-phase2`: the two-level rule with separate thresholds for peak and off-peak intervals (twice the parameters). `rule-phase3` (two components only): a third set of thresholds for the last off-peak interval.

Two components, percent above the optimum:

| Ratio | Optimum | Stationary optimum | `rule-blind` | `rule-phase2` | `rule-phase3` | DDQN-v2 (range over seeds) | DDQN-v2, position hidden |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.8546 | +0.24% | +0.71% | +0.37% | +0.37% | +0.48% (+0.35 to +0.60) | – |
| 4 | 2.8300 | +0.27% | +1.66% | +0.65% | +0.83% | +0.45% (+0.21 to +0.60) | +2.07% (+1.53 to +3.02) |
| 8 | 2.7911 | +0.29% | +3.00% | +0.57% | +1.08% | +0.61% (+0.40 to +0.86) | – |

Six components, cost rate (no optimum available):

| Ratio | `rule-blind` | `rule-phase2` | DDQN-v2 | DDQN − `rule-blind` | DDQN − `rule-phase2` |
|---:|---:|---:|---:|---:|---:|
| 2 | 5.2716 | 5.2496 | 5.2999 ± 0.0104 | +0.54% (+0.27 to +0.78), parity | +0.96% (+0.69 to +1.20), parity |
| 4 | 5.2513 | 5.1912 | 5.2548 ± 0.0197 | +0.07% (−0.51 to +0.44), parity | +1.22% (+0.64 to +1.60), different |
| 8 | 5.2618 | 5.0770 | 5.1634 ± 0.0296 | −1.87% (−2.50 to −1.14), different | +1.70% (+1.05 to +2.45), different |

- **Q3, first half: confirmed.** A rule that cannot see the calendar falls behind as the contrast grows (two components: 0.71%, 1.66%, 3.00% above the optimum). DDQN with the position in its state stays within 0.45–0.61% and is "different" from that rule at ratios 4 and 8 (two components) and at ratio 8 (six components).
- **Q3, second half: contradicted.** A rule given the same information does not catch up "only in part". With two components it is at parity with DDQN (DDQN − rule: +0.12%, −0.20%, +0.04%). With six components it is ahead of DDQN by 0.96–1.70%, "different" at ratios 4 and 8.
- **Without the information DDQN is worse than the rule.** Position hidden, ratio 4: +2.07% above the optimum against +1.66% for `rule-blind` (two components), and 5.3233 ± 0.0314 against 5.2513 (six components, +1.37%).
- **Shape of the optimal policy** (two components, `results/dp_map_gp_K2s_cal*.npz`): the level at which a component is replaced depends on whether the coming interval is a peak interval, for example 0.85 off-peak and 0.72 in peak for component 1 at ratio 8. There is no replacement ahead of the peak. A replacement takes no time in this model, so the policy can react when the interval changes (inference).
- **A finer calendar rule did not help**: `rule-phase3` is equal at ratio 2 and worse at ratios 4 and 8. More parameters made the tuning harder (inference).
- **The first calendar rule failed to tune.** It shifted the thresholds of all components by one amount per group of intervals. Coordinate descent found no improving move from the calendar-blind rule and returned it unchanged. Lowering the peak thresholds pays only together with raising the off-peak ones. The rule was redesigned with separate thresholds per group and per component (`policies.tuning.tune_phased`), and all calendar tunings were rerun.
- **Simulations spent on rules** (units of 100 episodes): two components 1075–1225 for `rule-blind` plus 822–1479 for `rule-phase2`; six components 1778–2118 plus about 3000. One DDQN seed uses 410k steps, the equivalent of 41 such units.

### E14. A cap on replacements per inspection (12:19–15:40)

New condition (`cbm/config.py`, `max_replacements`): at most m components can be replaced at one inspection (crew or spare parts). If more components have failed than the cap allows, the machine stays down until the next inspection. The agent chooses among the allowed actions only. Scenarios: cap of 1 on `cpp_B`, `gp_K2` and `gp_K2s` (exact optimum available), caps of 1, 2 and 3 on `gp_K6s`.

- DDQN-v2, 5 seeds each, settings unchanged (same batch as E13, 12:19–13:05).
- Rules: `python -m scripts.headroom --scenario <name> --families` (six components with `--tune-episodes 200`). First tuning 12:21–14:15, second tuning 14:17–15:40.
- `rule-blind`: single-threshold or two-level rule, whichever is better on the validation episodes. When more components are due than the cap allows, failed components go first; among the others the first tuning took the largest margin over the threshold. The second tuning also tried "highest degradation ratio first" and kept the better priority on the validation episodes; that priority was chosen in all six scenarios. The table shows the second tuning.
- `rule-advance`: the two-level rule plus the structure found in E15: a component triggers a visit earlier when at least m other components are above some level (`policies.threshold.Advance`).

| Scenario | Cap | Optimum | `rule-blind` | `rule-advance` | DDQN-v2 | DDQN − `rule-blind` (range over seeds) |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_B_cap1` | 1 | 7.2850 | 7.3008 (+0.22%) | 7.3079 (+0.31%) | 7.3002 ± 0.0016 (+0.21%) | −0.01% (−0.04 to +0.02), parity |
| `gp_K2_cap1` | 1 | 7.5159 | 7.5257 (+0.13%) | 7.5305 (+0.19%) | 7.5197 ± 0.0027 (+0.05%) | −0.08% (−0.11 to −0.04), parity |
| `gp_K2s_cap1` | 1 | 3.3174 | 3.3478 (+0.92%) | 3.3371 (+0.59%) | 3.3348 ± 0.0041 (+0.52%) | −0.39% (−0.54 to −0.28), parity |
| `gp_K6s_cap3` | 3 | – | 5.5632 | 5.5688 | 5.6444 ± 0.0124 | +1.46% (+1.24 to +1.76), different |
| `gp_K6s_cap2` | 2 | – | 6.1209 | 6.1209 | 6.1437 ± 0.0138 | +0.37% (−0.01 to +0.52), parity |
| `gp_K6s_cap1` | 1 | – | 9.5614 | 9.5736 | 9.5915 ± 0.0119 | +0.32% (+0.10 to +0.41), parity |

Percentages in brackets are above the optimum. Without a cap the optimum is 6.7985, 6.8838 and 2.8627 for the three two-component machines, and the retuned rule on `gp_K6s` costs 5.2524.

- **Q3 for the cap: the first half is rejected.** A fixed threshold rule does not fall behind under a cap. With two components it is 0.13–0.92% above the optimum and at parity with DDQN in all three scenarios. With six components DDQN is behind the rule in all three, by 1.46% ("different") with a cap of 3.
- **The priority matters more than the advance.** Changing the priority from "largest margin" to "highest ratio" lowered the cost of `rule-blind` in every scenario that has both tunings, by 0.08–0.35% (`gp_K2_cap1`: 7.5521 to 7.5257, which took its gap to the optimum from 0.48% to 0.13%). The first tunings are kept in `results/headroom-margin_*.json`.
- **Q4, second half: only in part.** The advance rule helps in one of the six scenarios (`gp_K2s_cap1`: 0.92% to 0.59% above the optimum, the level of DDQN). In four it is slightly worse than `rule-blind` on the test episodes although it contains it as a special case, which is tuning noise from the extra parameters; in one it is identical.
- **The cap is expensive.** A cap of 1 raises the optimal cost rate by 7.2%, 9.2% and 15.9% on the two-component machines. On the six-component machine the rule costs 5.56, 6.12 and 9.56 with caps of 3, 2 and 1, against 5.25 without a cap.
- **Simulations spent on rules** (units of 100 episodes): 1240–1474 for `rule-blind` and 663–1200 for `rule-advance` with two components; about 2370 and 742–2400 with six.

### E15. Rules extracted from optimal and learned policies (12:27–14:25)

`python -m scripts.extract_rules --scenario <name> --source dp|ddqn-v2 --seed 0 --depth 1 2 3 4`. The source policy is run for 300 episodes (seeds 20000–20299). For each component a decision tree is fitted to "is this working component replaced?", on its own ratio, the highest ratio among the others, the number of components more degraded, the number of failed ones and, with a calendar, the interval type. Agreement is measured on 100 further episodes (10,000 states visited by the source); the tree is also run as a policy on the test episodes. Two details were needed to make this work under a cap: failed components are always replaced, and a component that was not replaced while the cap was used up is left out of the fit, because it may have lost on priority.

Two components, cap of 1 (`gp_K2s_cap1`):

| Depth | From the optimal policy (DP): same action | Cost above the source | From DDQN-v2 seed 0: same action | Cost above the source |
|---:|---:|---:|---:|---:|
| 1 | 94.9% | +1.07% | 95.4% | +0.64% |
| 2 | 94.9% | +1.07% | 95.4% | +0.64% |
| 3 | 97.6% | +0.44% | 98.0% | +0.10% |
| 4 | 97.8% | +0.43% | 98.3% | +0.10% |

Depth-3 conditions for replacing component 1 (own ratio `o`, ratio of the other component `x`):

- from DP: `o > 0.735`, or `0.713 < o ≤ 0.735` and `x > 0.328`, or `0.634 < o ≤ 0.713` and `x > 0.456`
- from DDQN: `o > 0.742`, or `0.713 < o ≤ 0.742` and `x > 0.262`, or `0.637 < o ≤ 0.713` and `x > 0.497`

- **Q4, first half: confirmed.** A depth-3 tree reproduces 97.6% of the optimal policy's actions and costs 0.44% more. What it adds to a plain threshold is "replace this component earlier when the other one is already worn".
- **DDQN found the same structure as the optimum.** The boundaries on the component's own ratio agree within 0.01 for both components.
- **Six components without a cap** (`gp_K6s`, DDQN-v2 seed 0): the depth-2 tree is the two-level rule. A component is replaced above 0.75–0.78, and from 0.35–0.48 when another component is above 0.77–0.78. As a policy it costs 0.74% more than the DDQN; the depth-1 tree costs 58% more.
- **Limits.** With six components and a cap of 2, depth 4 reaches 80.8% agreement (+0.40% cost); with six components and the calendar at ratio 4, depth 5 reaches 82.0% (+3.52%). Trees fitted per component miss part of the coordination between components (inference).
- **A by-product changed the baseline.** For `gp_K2_cap1` the depth-1 tree from the optimal policy (thresholds 0.33 and 0.57, the more degraded component first) cost 0.16% more than the optimum, while the tuned rule cost 0.48% more. The rule gave priority to the largest margin over the threshold. The priority (margin or level) was added to what is tuned, and all capped scenarios were rerun (E14).

### E11. Which machine conditions move the rules away from the optimum? (13:10–15:29)

`python -m scripts.run_batch results/jobs_e11_k2.txt --workers 10 --prefix e11 --module scripts.headroom`, then `python -m scripts.sweep_k2`. A two-component gamma-process machine with six factors at two levels each; all 64 conditions were run (2^6 full factorial, scenarios `f2_<six digits>` in `cbm/variants.py`). For every condition the exact optimum is computed by DP and two rules are tuned per component (single threshold, two-level), with 300 episodes per candidate. No RL agent is trained. Response: gap of the rule to the stationary optimum on the test episodes, in percent.

| Factor | Low | High | Held fixed |
|---|---|---|---|
| Set-up cost (saving when both are replaced together) | 0 | 50% of the mean replacement cost | cost of replacing one component |
| Share of shared degradation | 0% | 60% of the slower component's degradation | mean speed and volatility of each component |
| Downtime cost per unit time | 10 | 90 | replacement cost (mean 47.5) |
| Mean lifetime in inspections | 2 | 6 | inspection interval, episode length |
| Difference between components | none | lifetimes and costs ±30% | mean lifetime, mean replacement cost |
| Volatility (variance ÷ mean) | 0.5 | 2 | mean degradation speed |

| Rule | Median gap | Mean gap | Largest gap | Conditions at 1% or more |
|---|---:|---:|---:|---:|
| Single threshold per component | 0.28% | 2.60% | 10.77% | 26 of 64 |
| Two-level rule per component | 0.10% | 0.14% | 1.92% | 1 of 64 |

Largest effects (mean gap with the factor high minus mean gap with it low, percentage points; the standard error comes from the interactions of three or more factors):

- Single threshold (standard error 0.24): set-up cost +4.94, lifetime +1.94, set-up × lifetime +1.89, set-up × downtime cost −1.33, downtime cost −1.31, difference between components −1.19.
- Two-level rule (standard error 0.06): volatility +0.12, lifetime × volatility +0.11, lifetime +0.11. Nothing else is above 0.1.

- **Q2: confirmed for the two-level rule, rejected for the single threshold.** Whatever the condition, the two-level rule stays within 1% of the stationary optimum (see the next point for the one exception). The single threshold fails as soon as there is a set-up cost: it cannot say "replace this one too while the other is being replaced".
- **The one exception was tuning noise.** In `f2_101101` (set-up cost, no shared degradation, downtime cost 90, lifetime 6, identical components, high volatility) the tuned rule (0.375, 0.325, 0.6, 0.6) was 1.92% above the stationary optimum. It had the best score on the 300 tuning episodes but was 1% worse than its neighbours on the validation episodes. Failures are rare there (about 2 per episode) and expensive, so 300 episodes do not separate neighbouring thresholds. Retuned with 1000 episodes per candidate (`--tune-episodes 1000 --tag=-t1000`, 15:11–15:29) the rule is (0.35, 0.3, 0.55, 0.55) and its gap is 0.14%.
- The gaps therefore contain tuning noise as well as any real shortfall of the rule family; the numbers above are upper bounds on the shortfall.
- Knowing the remaining time is worth 0.10% at the median and 0.42% at most (stationary optimum against the finite-horizon optimum).
- Not done: the same sweep with four components and trained agents (the scenarios `f4_<six digits>` are defined).

### E12. When the machine degrades differently from the model (13:58–15:27)

A policy obtained on a base scenario is used, unchanged, on a machine whose degradation differs. Nothing is retrained or retuned. Reference ("oracle"): the two-level rule retuned on the changed machine. Regret = (cost rate of the transferred policy − cost rate of the oracle rule) ÷ cost rate of the oracle rule, paired on the test episodes.

- Changed machines (`cbm/variants.py`, `PERTURBATIONS`): degradation speed ×0.70, ×0.85, ×1.15, ×1.30, ×1.50 (own and shared part); shared process ×0.5 and ×2; variance ×2 at the same mean; component 1 alone ×2.
- Rules on the base and on every changed machine: `python -m scripts.run_batch results/jobs_e12.txt --workers 6 --prefix e12 --module scripts.headroom` (19 tunings, `--tune-episodes 200`).
- Transfer: `python -m scripts.eval_cross --base gp_K4` and `--base gp_K6s`. Transferred policies: the rule tuned on the base, and the five DDQN-v2 networks trained on the base.

Regret in percent; DDQN is the mean over five seeds with the range over seeds:

| Change | `gp_K4`: rule | `gp_K4`: DDQN-v2 | `gp_K6s`: rule | `gp_K6s`: DDQN-v2 |
|---|---:|---:|---:|---:|
| none (base) | 0.00 | +0.04 (−0.04 to +0.13) | 0.00 | +0.51 (+0.19 to +1.10) |
| speed ×0.70 | +0.03 | +0.31 (+0.25 to +0.37) | +0.14 | +0.67 (+0.49 to +0.89) |
| speed ×0.85 | +0.10 | +0.19 (+0.10 to +0.25) | +0.27 | +0.46 (+0.14 to +0.89) |
| speed ×1.15 | +0.10 | +0.12 (+0.06 to +0.17) | +0.45 | +0.63 (+0.20 to +1.11) |
| speed ×1.30 | +0.45 | +0.39 (+0.34 to +0.45) | +0.92 | +1.01 (+0.40 to +1.61) |
| speed ×1.50 | +1.37 | +1.26 (+1.20 to +1.36) | +1.61 | +1.85 (+1.27 to +2.52) |
| shared ×0.5 | −0.05 | +0.10 (+0.04 to +0.15) | −0.06 | +0.39 (+0.04 to +0.72) |
| shared ×2 | +0.36 | +0.29 (+0.22 to +0.32) | +0.27 | +0.32 (−0.15 to +0.63) |
| variance ×2 | +0.04 | +0.29 (+0.14 to +0.76) | +1.33 | +2.50 (+1.68 to +3.97) |
| component 1 ×2 | +0.60 | +0.50 (+0.43 to +0.64) | +1.80 | +3.44 (+2.38 to +5.69) |

- **Q5 (no hypothesis).** Both kinds of policy lose little when the model is wrong: at most 1.4% with four components, and at most 1.8% (rule) and 3.4% (DDQN) with six.
- **Four components: no clear difference.** The rule loses less in five of the nine changes, DDQN in four, and the two are never more than 0.3 percentage points apart.
- **Six components: the rule is safer.** Its regret is smaller in all nine changes. The gap is largest when the variance doubles (1.33% against 2.50%) and when one component alone degrades twice as fast (1.80% against 3.44%). For changes of the overall speed the two grow alike.
- Part of the six-component DDQN's regret is not caused by the change: it is already 0.51% behind the rule on the base machine. With that subtracted, DDQN's added loss is smaller than the rule's in six of the nine changes (four of the five speed changes and both changes of the shared process), about equal for speed ×0.70, and clearly larger for variance ×2 and component 1 ×2.
- Why the loss stays small (inference): both policies decide from the ratio d/δ, so "replace when close to the limit" stays right when degradation is faster or slower. A change in variance or in a single component moves the machine to states the network saw rarely in training (inference).

### E17. Q-value overestimation: DQN against DDQN (15:54)

`python -m scripts.q_overestimation`. No new training: the base `dqn` and `ddqn` runs of 2026-11-17 (5 seeds each, no reward centering) are compared. "Logged" is the mean Q(s, a) of the replay batches over the last 10% of training, in cost units. "Realised" is what the final greedy policy earns: its mean reward per step on the test episodes divided by (1 − γ) with γ = 0.99. The agents always bootstrap at the horizon, so this is the average value of the endless problem over the states the policy visits. Bias = (logged − realised) ÷ |realised|; positive means the network expects less cost than it gets.

| Scenario | Method | Logged Q | Realised | Bias (mean ± SD over seeds) | Cost rate |
|---|---|---:|---:|---:|---:|
| `cpp_A` | DQN | −3709 | −3925 | +5.50% ± 1.31 | 5.125 |
| `cpp_A` | DDQN | −4043 | −4017 | −0.83% ± 5.42 | 5.217 |
| `cpp_B` | DQN | −5374 | −5948 | +9.42% ± 5.29 | 7.147 |
| `cpp_B` | DDQN | −5845 | −5813 | −0.65% ± 3.24 | 7.013 |
| `gp_K2` | DQN | −5505 | −5748 | +4.23% ± 1.03 | 6.948 |
| `gp_K2` | DDQN | −5774 | −5822 | +0.79% ± 2.10 | 7.022 |

- **DQN overestimates and DDQN does not.** DQN's Q-values are 4–9% more optimistic than what its policy earns, in all three scenarios. DDQN's are within 1%. DQN − DDQN: +6.3 (standard error 2.5), +10.1 (2.8) and +3.4 (1.1) percentage points.
- **The overestimation did not cost anything measurable here.** The cost rates of base DQN and base DDQN do not differ consistently (E4), and with the refinements the two are equal (E7). With four actions and a bias that is similar across actions, the ranking of actions survives (inference).
- The comparison is rough: the replay batches also contain exploratory actions and older policies, which pushes the logged value down. It supports the difference between the two methods, not the size of the absolute bias.

### E18. Tabular agents: bin count and seeds (15:55–15:58)

`python -m scripts.run_batch results/jobs_tabular.txt --workers 15 --prefix tab --module scripts.train_tabular`. `cpp_A`; Monte Carlo control, SARSA and Q-learning; 5, 10 or 20 bins per component (36, 121 or 441 states); 5000 training episodes; seeds 1–5; 1000 test episodes. This replaces the single-seed trial E3 (seed 0, 300 test episodes), whose result folders are left as they were.

Cost rate, mean ± SD over five seeds:

| Algorithm | 5 bins | 10 bins | 20 bins |
|---|---:|---:|---:|
| SARSA | 5.274 ± 0.043 | 5.858 ± 0.213 | 7.547 ± 1.604 |
| Q-learning | 5.258 ± 0.097 | 7.330 ± 1.963 | 6.385 ± 0.374 |
| Monte Carlo control | 6.741 ± 0.597 | 6.720 ± 0.231 | 6.978 ± 0.370 |

For comparison on the same test episodes: optimum 5.061, tuned rule 5.066, DDQN-v2 5.072 ± 0.005.

- **The coarsest table is the best at this training budget.** With 5 bins Q-learning is 3.9% and SARSA 4.2% above the optimum. DDQN-v2, which needs no discretisation, is 0.2% above it.
- **Finer tables are worse and unstable.** In part of the test episodes the greedy policy leaves the machine down (cost rate above 10): Q-learning in 17.9% of the episodes with 10 bins and 5.9% with 20, SARSA in 2.9% and 20.7%; never with 5 bins. Table entries that were never updated keep their initial value 0, which is better than any real value because all rewards are negative, so the greedy policy picks actions it has not tried (inference).
- Monte Carlo control is the worst at every bin count (6.7–7.0).
- Not tested: more training episodes for the finer tables, or a pessimistic initial value.

## 2026-12-07

### Plan for E19–E23, written before E20–E23 were run

Five further experiments from the open issues and from the question "what would make RL win?". Questions, hypotheses and decision rules are fixed here first. The decision rules of 2026-11-30 (replication unit = training seed, "different" = gap of at least 1% with the same sign in every seed, fair baseline = a rule given the same information) apply unchanged.

| | Question | Hypothesis | Experiment |
|---|---|---|---|
| Q7 | Is "parity" equivalence, and does it hold in the tail of the cost distribution? | Where the mean gap is below 1%, the 90% interval of the seed-mean gap lies inside ±1%, and the 95th and 99th percentile and the mean of the worst 5% of episodes are not more than 1% above the reference | E19 |
| Q8 | Does the inspection interval change how much a rule can lose? | The rule's gap to the optimum grows with the interval: below 1% at 5 and 10, above 1% at 20 for at least one two-component scenario. DDQN stays at parity with the rule at every interval | E20 |
| Q9 | Is the gamma-process step 0.1 fine enough? | A tuned policy's cost rate moves by less than 0.5% when the step is 0.05 or 0.02, and the gap between DDQN and the rule stays below 1% | E21 |
| Q10 | What does a noisy inspection do to rules and agents? | (a) The rule on one reading loses more with more noise (below 1% at noise 5%, above 1% at 20%). (b) A rule on a smoothed reading recovers part of that loss. (c) DDQN with three readings is at parity with the smoothed rule for two components; for four components it may be at least 1% better, because a fixed-gain filter is not the best use of a history (the one hypothesis here in favour of RL) | E22 |
| Q11 | What does a replacement that takes time do? | It acts like a set-up cost per visit: the two-level rule stays within 1% of the optimum for two components at every length, and DDQN stays at parity. With a production calendar the rule with calendar thresholds stays at parity with DDQN | E23 |

**Amendments after the review by a teammate, 2026-12-10 (before E20–E23 were run):**

- **Decision rule, one reading:** mean gap over seeds of at least 1% in absolute value and the same sign in every seed (the code of `scripts/analyze_gap.py`). The wording of 2026-11-30 ("a gap of at least 1% with the same sign in every seed") is to be read this way. E19 was corrected accordingly (see there).
- **E21 (C) is reduced to re-scoring** the saved policies (tuned rule and the 5 DDQN-v2 seeds) on the finer paths (`scripts.eta_check`). The total degradation over an interval does not depend on the step; only the time of a failure within the interval does, so every policy is expected to shift by a similar 0.1–0.4%. Retuning, a new optimum and retraining (`results/jobs_e21_rules.txt`, `results/jobs_e21.txt`) are run only if the shift of the DDQN-minus-rule gap is at least 0.5 percentage points in any scenario.
- **E23 (F):** the stop is **per visit** (one stop of `repl_time` if at least one component is replaced, whatever the number), and **degradation pauses during the stop** (components that stay do not age; replaced ones restart at 0 when it ends). Without a calendar this is a set-up cost, which E11 covers; the calendar scenarios `gp_K2s_cal4_rt2` and `gp_K2s_cal4_rt4` are therefore the main case, and `gp_K2_rt*`, `gp_K4_rt*` are controls. The stop is costed with the downtime cost multiplier of the interval in which it happens (not resolved within the interval).
- **E22 (E):** the filtered rule (i) resets its estimate of a replaced component to 0, (ii) predicts the next estimate as the estimate after the last visit plus the model's mean degradation per interval (in units of the threshold), and (iii) corrects it with the new reading by a fixed gain. Readings from before a replacement are not used for that component afterwards. The simulator now resets the stored older readings of a replaced component to 0 as well, so that DDQN with three readings sees the same fact; the first version of the code did not (the history held the old component's readings), which favoured the rule. Not modelled: the dependence between components through the shared degradation, and a gain that changes with the time since the replacement.

**Amendment of 2026-12-10, 17:05 (before E22 was run; E20 unchanged):**

- **E22 uses `gp_K2s` instead of `gp_K4`.** In the saved test results the machine fails in about 67 of 100 inspection intervals in `gp_K4` (tuned rule: 66.6 system failures per episode), 31 in `gp_K2` and 2 in `gp_K2s`. A failed component is seen exactly. Where most replacements follow a failure the reading decides little, so `gp_K4` would show a small price of noise by construction. In `gp_K2s` almost every replacement is preventive and is decided by the reading, and the exact optimum is available as a floor. `gp_K2` stays as the failure-dominated contrast. Time was the second reason: the noisy rule tuning (raw rule plus four gains) would take more than five hours per four-component scenario, against about 2–3 hours for two components.
- **Hypotheses for the new pair:** (a) and (b) as before, for each scenario. (c) DDQN with three readings is at parity with the filtered rule in both scenarios. The hypothesis in favour of RL for four components is not tested. Added prediction: the price of the noise (rule on the raw reading against the rule without noise) is larger in `gp_K2s` than in `gp_K2` at every noise level.
- **Reproducibility fix in `cbm/env.py`.** The noise stream was reseeded at every reset, also when no seed was given. Training seeds only its first reset, so the noise of later training episodes changed from run to run with the same seed. The stream is now reseeded only when a seed is given (test `test_noise_is_reproducible_from_the_first_seed`). Test scores were not affected, because every test episode is seeded.
- Job files: `results/jobs_e22_rules.txt` and `results/jobs_e22.txt` name `gp_K2s_n*` instead of `gp_K4_n*`. Analysis: `python -m scripts.analyze_noisy --base gp_K2 gp_K2s --noise 5 10 20`.

Details that fix the experiments:

- **E19** uses only the saved `eval.csv` files: DDQN-v2 (5 seeds) against the optimum and against every tuned rule, including the rules given the calendar or the cap. Equivalence is tested on the seed means with two one-sided t-tests (margins ±0.5% and ±1%). With 5 seeds a margin below about 3 SD of the seed gaps cannot be shown, so the table also reports how wide the 90% interval is. Equivalence is claimed only at ±1% and only where both tests give p < 0.05. Tail gaps are DDQN (all seeds pooled) minus reference, per cent of the reference.
- **E20** scenarios `cpp_A`, `gp_K2`, `gp_K2s`, `gp_K4` at τ = 5 and 20 (τ = 10 exists); the horizon stays 1000, so 200 and 50 inspections. Degradation rates and costs per unit time are unchanged; every inspection costs 12. DP and rules per scenario, DDQN-v2 with 5 seeds and the usual 200k steps (which is 1000 episodes at τ = 5 and 4000 at τ = 20).
- **E21** the same policies are scored at step 0.05 and 0.02 without retraining (`scripts.eta_check`), plus tuned rules and the optimum at each step (`scripts.headroom`), plus DDQN-v2 retrained at 0.02 for `gp_K2` and `gp_K2s`.
- **E22** noise is added to the reading d/δ with SD 5%, 10% or 20% of the threshold; whether a component has failed is seen exactly. Compared on the same degradation paths. Policies: rule tuned without noise (the price of the noise is the gap to it), rule on the raw reading, rule on a smoothed reading (fixed-gain filter with the model's mean degradation as prediction; gain chosen from 0.85, 0.7, 0.5, 0.35 on validation episodes, thresholds retuned for each gain, simulations recorded), DDQN-v2 on one reading, DDQN-v2 on the last three readings. The exact optimum (K = 2) is scored on the noise-free machine as a floor and is not a rival: it knows more.
- **E23** a visit that replaces at least one component stops the machine for 1, 2 or 4 time units out of 10; the downtime cost is the usual one (with the calendar multiplier), components that stay do not degrade while it is stopped. The exact DP includes this (`cbm/dp.py`). Calendar case: `gp_K2s_cal4` with 2 and 4 time units.
- **Not blind**: E19 was run (once with the calendar-blind rule as the only rule reference, then with all rules) before this section was written, so Q7 is a confirmation of what the E13/E14 tables suggested, not a prediction. E20–E23 had not been run when this section was written; only 60-episode smoke runs to check that the code works, which are not reported.

### E19. Is parity equivalence? Tail risk of the trained agents (Dec 7)

`python -m scripts.equivalence --method ddqn-v2 --margins 0.5 1.0`. No new simulation: 18 scenarios with 5 DDQN-v2 seeds each (1000 test episodes per seed, paired with the reference on the same episodes), 43 comparisons against `dp-finite`, `rule-blind`, `rule-phase2/3` and `rule-advance`. Table: `results/equivalence.csv`. Gap = (DDQN − reference) / reference, mean over seeds; p = TOST p-value (small = equivalent within the margin).

| Scenario | Reference | Gap | Seeds (min, max) | p (±0.5%) | p (±1%) | Worst 5% (CVaR95) | System failures: DDQN / ref |
|---|---|---:|---|---:|---:|---:|---|
| `cpp_A` | optimum | +0.21% | +0.10, +0.36 | 0.002 | <0.001 | +0.48% | 20.5 / 20.6 |
| `gp_K2` | optimum | +0.05% | +0.02, +0.10 | <0.001 | <0.001 | +0.07% | 30.4 / 30.0 |
| `gp_K2s_cal4` | optimum | +0.45% | +0.21, +0.60 | 0.250 | 0.001 | +0.01% | 3.2 / 3.1 |
| `gp_K2s_cal4` | best rule (calendar, `phase2`) | −0.20% | −0.44, −0.05 | 0.006 | <0.001 | −1.43% | 3.2 / 3.4 |
| `gp_K2s_cal8` | optimum | +0.61% | +0.40, +0.86 | 0.886 | 0.003 | +1.23% | 4.5 / 4.3 |
| `gp_K2s_cal8` | best rule (`phase2`) | +0.04% | −0.17, +0.29 | 0.002 | <0.001 | +0.49% | 4.5 / 4.4 |
| `gp_K6s` | best rule (`blind`) | +0.51% | +0.19, +1.10 | 0.520 | 0.021 | +2.46% | 5.5 / 5.8 |
| `gp_K6s_cal2` | best rule (`phase2`) | +0.96% | +0.69, +1.20 | 0.997 | 0.329 | +1.21% | 5.8 / 5.4 |
| `gp_K6s_cal4` | best rule (`phase2`) | +1.22% | +0.64, +1.60 | 0.994 | 0.872 | +2.08% | 7.6 / 6.8 |
| `gp_K6s_cal8` | best rule (`phase2`) | +1.70% | +1.05, +2.45 | 0.995 | 0.973 | +1.95% | 10.9 / 9.6 |
| `gp_K6s_cap3` | best rule (`blind`, 5.5632) | +1.46% | +1.24, +1.76 | 1.000 | 0.995 | +1.80% | 6.6 / 6.3 |

"Best rule" = the tuned rule with the lowest cost rate in that scenario (as in `scripts/analyze_gap.py`). For `gp_K6s_cap3` that is the plain two-level rule (5.5632); the rule with advance is 5.5688, and DDQN is +1.36% above it.

- **The replication unit is the training seed.** The TOST is computed on the 5 per-seed gaps (each is the mean over 1000 test episodes, paired with the reference on the same episodes), not on the 1000 episodes of one network, which are repeated measurements of that network.
- **Decision rule as in the code.** "Different" means a mean gap over seeds of at least 1% in absolute value and the same sign in every seed (`scripts/analyze_gap.py`); `scripts/equivalence.py` uses the same rule. By it DDQN is different from the best rule in 3 of the 19 comparisons: `gp_K6s_cal4` (+1.22%), `gp_K6s_cal8` (+1.70%) and `gp_K6s_cap3` (+1.46%). A first version of the equivalence script required every single seed to be at least 1%, which called `cal4` parity; that was inconsistent with the project's rule and is corrected here.
- **Equivalence within ±1% holds in 14 of 18 scenarios** (p < 0.05 against the best rule, and against the optimum in all 10 scenarios that have one). Inside ±0.5% it holds for the paper scenarios and `gp_K4`, but not for the two-component calendar and cap cases against the optimum (p = 0.25–0.89): the gap to the optimum is 0.45–0.61% and the interval is wider than the margin.
- **Four six-component scenarios are not equivalent within ±1%:** `cal2` (+0.96%, p = 0.33, parity by the decision rule because the mean is below 1%), `cal4`, `cal8` and `cap3` (the last three "different"). `gp_K6s` is equivalent (p = 0.021) with one seed at +1.10%.
- **The calendar-blind rule is not a fair baseline.** Against it DDQN is 1.2% (`cal4`) and 2.3% (`cal8`) better in every seed for two components; against the rule that knows the calendar the gap is −0.2% and +0.04%. This is the finding of E13, here with the tests.
- **Tail** (95th percentile, 99th percentile and mean of the worst 5% of episodes of DDQN, all 5 seeds pooled, against the reference's own value; descriptive, no test). For two components the tail adds little: against the optimum it is at most +1.6% (largest: `gp_K2s_cal2` 99th percentile +1.63%, `cal8` 95th +1.41%), and within ±1.7% of the calendar rules (negative = DDQN's tail is lower). With six components the worst 5% is +2.5% above the rule in `gp_K6s`, and up to +2.7% above the calendar rule in `cal4` and `cal8`: the agent's bad episodes cost more than its mean gap. The reference tail comes from 1000 episodes of one run, so its 99th percentile rests on 10 episodes and its worst 5% on 50; differences under about 1% in the tail are within noise.
- **Failures.** In the calendar cases DDQN fails the system about as often as the calendar rule (3.2 vs 3.4 and 4.5 vs 4.4) and more often than the blind rule (3.2 vs 2.1, 4.5 vs 2.1): it accepts more failures at off-peak times. With six components and `cal8` it fails 10.9 times against 9.6 for the calendar rule.
- **Power.** With five seeds the TOST can show equivalence only if the seed gaps are small and consistent. The run shows what could be shown (p-values at both margins), not that smaller differences are absent. More seeds for the six-component cases would settle `gp_K6s` and `gp_K6s_cal4`.

### E21 (C). Is the gamma-process step 0.1 fine enough? (Dec 10)

`python -m scripts.eta_check --base gp_K2 gp_K2s gp_K4`. Re-scoring only, as amended on 2026-12-10: the tuned rule and the 5 DDQN-v2 seeds, trained and tuned at step 0.1, are played on the same scenario with step 0.05 and 0.02 (1000 test episodes). Nothing was retuned or retrained. Outputs: `results/eta_check.csv`.

| Base | Step | DDQN-v2 | Rule | DDQN − rule | Rule vs 0.1 | DDQN vs 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| `gp_K2` | 0.10 | 6.887 | 6.892 | −0.074% | – | – |
| | 0.05 | 6.909 | 6.915 | −0.082% | +0.335% | +0.327% |
| | 0.02 | 6.909 | 6.913 | −0.052% | +0.297% | +0.320% |
| `gp_K2s` | 0.10 | 2.871 | 2.876 | −0.169% | – | – |
| | 0.05 | 2.878 | 2.879 | −0.039% | +0.111% | +0.242% |
| | 0.02 | 2.864 | 2.870 | −0.214% | −0.180% | −0.225% |
| `gp_K4` | 0.10 | 11.456 | 11.451 | +0.042% | – | – |
| | 0.05 | 11.474 | 11.467 | +0.061% | +0.137% | +0.156% |
| | 0.02 | 11.481 | 11.477 | +0.035% | +0.230% | +0.223% |

- **Q9 holds for the policies tested.** The cost rate of either policy moves by at most 0.34% (the pre-registered limit is 0.5%), and the DDQN-minus-rule gap moves by at most 0.13 percentage points (`gp_K2s`, step 0.05; the other cases 0.01–0.05). The condition for retuning and retraining (a shift of at least 0.5 points) is not met, so `results/jobs_e21_rules.txt` and `results/jobs_e21.txt` were **not run**.
- Both policies shift in the same direction by about the same amount, so the comparison does not depend on the step. For `gp_K2` and `gp_K4` the cost rises slightly with a finer step (+0.15 to +0.34%); for `gp_K2s` the sign changes between 0.05 and 0.02, which means the shifts there are of the size of the simulation noise.
- **Limit of the check:** the policies were not adapted to the finer paths. It shows that the earlier results do not hinge on the step, not that the optimal policy is the same at step 0.02.

### E23 (F). Replacement takes time, with a production calendar (Dec 10)

Only the main case was run: `gp_K2s_cal4_rt2` and `gp_K2s_cal4_rt4` (2 rule tunings plus the optimum, 10 DDQN-v2 runs, 1000 test episodes each). `python -m scripts.analyze_gap --scenario gp_K2s_cal4_rt2 gp_K2s_cal4_rt4`. The controls without calendar (`gp_K2_rt*`, `gp_K4_rt*`, `results/jobs_e23*.txt` lines without `cal4`) were **not run** at first; they were run later the same day (entry "E23 controls").

| Scenario | Optimum | Stationary | `rule-blind` | `rule-phase2` | `rule-phase3` (best rule) | DDQN-v2 (5 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| `gp_K2s_cal4_rt2` | 3.9877 | +0.11% | +3.37% | +3.18% | **+1.58%** | 3.9987 ± 0.0086 (+0.28%; seeds +0.11 to +0.65) |
| `gp_K2s_cal4_rt4` | 4.8504 | +0.15% | +7.86% | +7.76% | **+3.21%** | 4.8562 ± 0.0029 (+0.12%; seeds +0.06 to +0.21) |

(Percentages against the optimum.) DDQN against the best rule: **−1.29%** (`rt2`, seeds −1.45 to −0.92) and **−3.00%** (`rt4`, seeds −3.06 to −2.91): different by the decision rule in both. Against the blind rule: −2.99% and −7.18%.

- **The second part of Q11 is not supported.** The pre-registration said that with a calendar the rule with calendar thresholds stays at parity with DDQN. It does not: it is 1.6% (`rt2`) and 3.2% (`rt4`) above the optimum, and DDQN is 0.3% and 0.1% above it.
- **The gap comes from the stop.** Without a stop (`gp_K2s_cal4`, E19) DDQN is at parity with the best calendar rule (−0.20%). With a stop of 2 the gap is −1.29%, with 4 it is −3.00%. Here the exact optimum shows that the best tuned rule leaves 1.6% and 3.2% unused.
- **The agent is not just lucky:** it sits within 0.7% of the optimum in every seed, and the best rule is 1.6–3.2% above it. So the loss is a limit of the rule family (thresholds per calendar phase, `rule-phase3`), not of the tuning.
- **Not tested:** why. A plausible reading is that the rules cannot trade the stop (which cuts the working time of the interval and is costed at that interval's calendar rate) against the calendar phase, but no experiment here separates that from other causes. Cheap next steps: a rule family with more phases or per-phase two-level thresholds; the no-calendar controls `gp_K2_rt*` to confirm that the stop alone is harmless (Q11, first part).
- The pre-registered part (stop acts like a set-up cost without calendar) was untested when this entry was written; the controls were run later the same day and support it (see "E23 controls" below).

### E20 (B). Does the inspection interval change how much a rule loses? (Dec 10, 17:06–17:59)

Run by Yeongchan. `python -m scripts.run_batch results/jobs_e20_rules.txt --workers 8 --prefix e20r --module scripts.headroom` (17:06–17:46) and `python -m scripts.run_batch results/jobs_e20.txt --workers 6 --prefix e20` (40 DDQN-v2 runs, 17:06–17:59, none failed), on 1000 test episodes each. τ = 10 is the existing scenario of each base. Rule = `rule-blind` (the better of the single and the two-level rule on validation episodes).

| Base | τ | Inspections | Optimum | Rule (vs optimum) | DDQN-v2 | DDQN − rule (seeds) |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_A` | 5 | 200 | 5.744 | 5.753 (+0.15%) | 5.753 | −0.00% (−0.04 to +0.04) |
| | 10 | 100 | 5.061 | 5.066 (+0.09%) | 5.072 | +0.12% (+0.02 to +0.27) |
| | 20 | 50 | 5.531 | 5.538 (+0.12%) | 5.538 | +0.01% (−0.01 to +0.03) |
| `gp_K2` | 5 | 200 | 7.358 | 7.365 (+0.10%) | 7.365 | −0.00% (−0.03 to +0.05) |
| | 10 | 100 | 6.884 | 6.892 (+0.12%) | 6.887 | −0.07% (−0.10 to −0.02) |
| | 20 | 50 | 7.850 | 7.851 (+0.00%) | 7.851 | +0.01% (−0.01 to +0.03) |
| `gp_K2s` | 5 | 200 | 3.913 | 3.932 (+0.49%) | 3.925 | −0.19% (−0.27 to +0.02) |
| | 10 | 100 | 2.863 | 2.876 (+0.45%) | 2.871 | −0.17% (−0.27 to −0.08) |
| | 20 | 50 | 2.552 | 2.562 (+0.39%) | 2.559 | −0.14% (−0.36 to −0.01) |
| `gp_K4` | 5 | 200 | – | 11.684 | 11.700 | +0.14% (+0.05 to +0.20) |
| | 10 | 100 | – | 11.451 | 11.456 | +0.04% (−0.04 to +0.13) |
| | 20 | 50 | – | 12.148 | 12.136 | −0.10% (−0.13 to −0.08) |

- **The first part of Q8 is not supported.** The rule's gap to the optimum does not grow with the interval: at τ = 20 it is +0.12%, +0.00% and +0.39%, and at no interval does it exceed 0.49%. The cost rate itself changes with τ (last point below), but the tuned rule follows the optimum at every interval.
- **The second part holds.** DDQN is at parity with the rule in all 12 cells (largest mean gap −0.19%; no cell is "different").
- **The tuned thresholds move in the expected direction.** For `gp_K2` the rule replaces later when inspections are frequent (two-level thresholds about 0.75–0.78 at τ = 5) and much earlier when they are rare (0.1–0.4 at τ = 20). For `cpp_A` at τ = 5 the single threshold was chosen over the two-level rule, as for `gp_K4` at τ = 5.
- **Best interval of the three:** the optimum is cheapest at τ = 10 for `cpp_A` (5.061) and `gp_K2` (6.884) and at τ = 20 for `gp_K2s` (2.552), which fails rarely, so fewer inspections pay. Three points do not locate the cost-minimising interval; that would need a finer sweep of τ.

### E22 (E). What does a noisy inspection do? (Dec 10, 17:06–18:05)

Run by Yeongchan, with the scenarios as amended on 2026-12-10 (`gp_K2s` instead of `gp_K4`). `python -m scripts.run_batch results/jobs_e22_rules.txt --workers 6 --prefix e22r --module scripts.noisy_inspection` (17:06–18:05), `python -m scripts.run_batch results/jobs_e22.txt --workers 7 --prefix e22` (50 DDQN-v2 runs, 17:06–18:01, none failed), then `python -m scripts.analyze_noisy --base gp_K2 gp_K2s --noise 5 10 20` (`results/noisy_gap_table.csv`). Same 1000 test episodes and degradation paths for every policy. Cost rates; in brackets the gap to the rule tuned without noise. DDQN: mean of 5 seeds.

| Base | Noise | Rule without noise | Rule on the reading | Smoothing rule | DDQN-v2, 1 reading | DDQN-v2, 3 readings |
|---|---:|---:|---:|---:|---:|---:|
| `gp_K2` | 5% | 6.892 | 6.926 (+0.50%) | 6.923 (+0.45%), gain 0.85 | 6.926 (+0.50%) | – |
|  | 10% | 6.892 | 7.031 (+2.01%) | 7.022 (+1.88%), gain 0.85 | 7.031 (+2.02%) | 7.020 (+1.86%) |
|  | 20% | 6.892 | 7.315 (+6.14%) | 7.231 (+4.91%), gain 0.5 | 7.314 (+6.12%) | 7.243 (+5.09%) |
| `gp_K2s` | 5% | 2.876 | 2.896 (+0.71%) | 2.905 (+1.01%), gain 0.85 | 2.896 (+0.71%) | – |
|  | 10% | 2.876 | 2.974 (+3.42%) | 2.957 (+2.85%), gain 0.7 | 2.966 (+3.15%) | 2.957 (+2.83%) |
|  | 20% | 2.876 | 3.176 (+10.44%) | 3.071 (+6.78%), gain 0.5 | 3.164 (+10.02%) | 3.093 (+7.55%) |

The optimum with exact readings (DP) is 6.884 (`gp_K2`) and 2.863 (`gp_K2s`); there is no exact optimum with noise.

- **(a) holds on both machines.** The rule on the raw reading loses 0.50%, 2.01% and 6.14% (`gp_K2`) and 0.71%, 3.42% and 10.44% (`gp_K2s`) at noise 5%, 10% and 20%: below 1% at 5%, above 1% at 20%.
- **(d) holds at every noise level.** The machine whose replacements are almost all preventive (`gp_K2s`) loses more than the failure-dominated one, as predicted when the scenario was changed.
- **(b) holds at 10% and 20%, not at 5%.** Smoothing lowers the cost of the rule on the raw reading by 0.12% and 1.16% on `gp_K2` and by 0.55% and 3.31% on `gp_K2s`, which removes about a fifth (`gp_K2`) and a third (`gp_K2s`) of the loss at 20%. At 5% it gains nothing on `gp_K2` (−0.05%) and is 0.30% worse on `gp_K2s`, which is within the tuning noise seen in E28 (up to 0.4%). The chosen gain falls with the noise (0.85 at 5%, 0.5 at 20%).
- **(c) holds.** DDQN with the last three readings is at parity with the smoothing rule: −0.02% and +0.17% on `gp_K2`, −0.02% and +0.72% on `gp_K2s` at noise 10% and 20%. At 20% every seed is behind the rule (+0.10 to +0.25% and +0.43 to +1.15%), so the rule keeps a small lead there, below the 1% of the decision rule.
- **DDQN with one reading is at parity with the rule on the same reading** (|gap| at most 0.37%; no cell "different").
- **A history helps the agent a little less than smoothing helps the rule.** At 20%, three readings against one: −0.98% (`gp_K2`) and −2.24% (`gp_K2s`, "different" by the decision rule); smoothing against the raw reading: −1.16% and −3.31%.
- **No RL advantage from this kind of partial observability.** The smoothing rule uses the model's mean degradation per interval, which DDQN has to learn from data; with it a fixed-gain filter does as well as the agent with three readings. (Interpretation.)
- **Value of exact readings:** at 20% noise the best policy is still 4.9% (`gp_K2`) and 6.8% (`gp_K2s`) above the rule without noise.
- **Not tested:** a longer history, a filter whose gain changes with the time since the replacement (Kalman), noise on a six-component machine.

### E20–E23: code and commands (the E21 retuning was not run; the E23 controls were run later, see "E23 controls")

Everything below was implemented and tested with the test suite (`python -m pytest -q tests`, which passed on 2026-12-07 and, with the 2026-12-10 changes, on 2026-12-10) and with short trial runs. E20, E21 (re-scoring), E22 and the calendar case of E23 are done (entries above); the E21 retuning was not run. The E23 controls without calendar were run at 18:49 (entry "E23 controls").

| Experiment | What was added | Commands (project root) |
|---|---|---|
| E20 inspection interval | scenarios `<base>_tau5`, `<base>_tau20` for `cpp_A`, `gp_K2`, `gp_K2s`, `gp_K4` | `python -m scripts.run_batch results/jobs_e20_rules.txt --workers 8 --prefix e20r --module scripts.headroom` and `python -m scripts.run_batch results/jobs_e20.txt --workers 14 --prefix e20`, then `python -m scripts.analyze_gap --scenario gp_K2_tau5 gp_K2_tau20 gp_K2s_tau5 gp_K2s_tau20 cpp_A_tau5 cpp_A_tau20 gp_K4_tau5 gp_K4_tau20` |
| E21 gamma step | scenarios `<base>_eta05`, `<base>_eta02`; `scripts/eta_check.py` | `python -m scripts.eta_check --base gp_K2 gp_K2s gp_K4` first; the retuning and retraining jobs (`results/jobs_e21_rules.txt`, then `results/jobs_e21.txt`, same `run_batch` form as the others) only on the condition under the amendments |
| E22 noisy inspection | `Scenario.noise_sd`, `Scenario.history`; scenarios `<base>_n5/n10/n20` and `_n10h3/_n20h3`; `policies/filtered.py`; `scripts/noisy_inspection.py`, `scripts/analyze_noisy.py` | `python -m scripts.run_batch results/jobs_e22_rules.txt --workers 6 --prefix e22r --module scripts.noisy_inspection` and `python -m scripts.run_batch results/jobs_e22.txt --workers 14 --prefix e22`, then `python -m scripts.analyze_noisy --base gp_K2 gp_K2s --noise 5 10 20` (scenarios as amended on 2026-12-10) |
| E23 replacement time | `Scenario.repl_time`; DP with a standstill interval (`cbm/dp.py`); scenarios `<base>_rt1/rt2/rt4`, `gp_K2s_cal4_rt2/rt4` | `python -m scripts.run_batch results/jobs_e23_rules.txt --workers 8 --prefix e23r --module scripts.headroom` and `python -m scripts.run_batch results/jobs_e23.txt --workers 14 --prefix e23`, then `python -m scripts.analyze_gap --scenario gp_K2_rt1 gp_K2_rt2 gp_K2_rt4 gp_K4_rt1 gp_K4_rt2 gp_K4_rt4 gp_K2s_cal4_rt2 gp_K2s_cal4_rt4` |

Job files: `results/jobs_e20.txt` (40 DDQN runs), `jobs_e21.txt` (10), `jobs_e22.txt` (50), `jobs_e23.txt` (40); rule jobs `jobs_e20_rules.txt` (8 scenarios), `jobs_e21_rules.txt` (6), `jobs_e22_rules.txt` (6), `jobs_e23_rules.txt` (8). Estimated time: one DDQN run 5–10 minutes, so 140 runs on 14 workers about 1.5 hours; one rule tuning 15–30 minutes for two components and 1 hour or more for four (the noisy script tunes four filter gains on top of the raw rule, so about five times that).

---

## 2026-12-10

### Plan for E24–E28, written before they were run

The evaluation criteria ask for an analysis of the causes of failure. The one place where RL loses is six components: refined DDQN is behind the tuned rule by 0.51% on `gp_K6s`, 1.70% on `gp_K6s_cal8` (against `rule-phase2`) and 1.46% on `gp_K6s_cap3` (against `rule-blind`). These experiments look for the cause and check that the comparison is fair. E19–E23 are reserved for the teammate's experiments A, B, C, E, F.

Facts known before the runs:

- In the saved `val_log.csv` files the validation cost of DDQN-v2 is still falling at 200k steps. In `gp_K6s_cap3` all five seeds dropped from about 5.72 at 150k steps to 5.60–5.65 at 200k, and the best checkpoint is at 180k–200k. `gp_K6s_cal8` looks similar in four of five seeds. On `gp_K6s` the curves are flatter, and 128 hidden units with 400k steps (`ddqn-v2L`) gave the same cost (E9).
- The rules for the six-component scenarios were tuned with about 51M simulated steps (`cal8`: 2118 + 3024 candidates × 100 episodes × 100 steps); one DDQN seed uses 0.41M.
- Discounting changes the optimum by at most 0.05% (E10), and not knowing the remaining time by at most 0.29% (E13, two components). Neither can explain a gap of 1.5%.

| | Question | Hypothesis | Design |
|---|---|---|---|
| E24 | Is DDQN short of training? | The gap to the rule shrinks to half or less with 800k or 2M steps | `gp_K6s_cal8`, `gp_K6s_cap3`; 64 hidden units as before; 800k and 2M steps; 5 seeds; 21 validation checks in the second half as before (every 20k and 50k steps) |
| E25 | Is the rule ahead because it used 100 times more simulation? | No hypothesis | The same tuning procedure with 5 and 20 episodes per candidate instead of 200 (grid search 5 and 10 instead of 100); cost against simulated steps for the rule and for DDQN (200k, 800k, 2M steps from E24). A hard cap of 0.41M steps was considered and dropped: the procedure would stop before it reaches the calendar thresholds |
| E26 | Which decisions cost DDQN the gap? | Losses concentrate in a few decision types | Exact decomposition of the gap into the rule's advantage at DDQN's decisions (performance difference lemma), by rollouts to the horizon with common random numbers; checked against DP for two components |
| E27 | Does the gap grow with the number of components? | No hypothesis | `gp_K4s` = components 1–4 of `gp_K6s`, with and without calendar and cap; gap against K = 2, 4, 6 |
| E28 | Is the single tuned rule a fair reference? | Rules tuned on two other sets of tuning episodes are within 0.3% of the saved rule | `rule-phase2` on `gp_K6s_cal8`, `rule-blind` on `gp_K6s_cap3`; tuning-episode seeds 1000 and 2000 |

Added at 13:25, after the first E26 results (seed 0) and before any run of it:

| | Question | Hypothesis | Design |
|---|---|---|---|
| E29 | Does DDQN lose on *when* to visit or on *which* components to replace? | E26 (seed 0) put most of the gap on which components are replaced at a visit. So: visiting when DDQN visits but replacing what the rule replaces recovers the rule's cost within 0.5%; visiting when the rule visits but letting DDQN choose the components keeps most of DDQN's gap | Two hybrid policies, all 5 seeds, `gp_K6s_cal8` (rule `rule-phase2`), `gp_K6s_cap3` (`rule-blind`), control `gp_K6s` (`rule-blind`); no training (`scripts/hybrid_policies.py`) |

Added at 13:37, after E29 and before any run of it:

| | Question | Hypothesis | Design |
|---|---|---|---|
| E30 | Does an agent that scores each component separately avoid DDQN's errors in choosing components? | The gap to the rule shrinks by at least half on `gp_K6s_cal8` and `gp_K6s_cap3`, and `gp_K6s` gets no more than 0.3% worse | DDQN-v2 with `FactoredQNet` (`agents/dqn.py`): Q(s, a) = V(s) + Σ_i A_i(s, a_i), 2K advantage outputs instead of 2^K; everything else as DDQN-v2 (200k steps, 5 seeds). Tag `v2f` |

Added at 14:07, after E30 and before any run of it:

| | Question | Hypothesis | Design |
|---|---|---|---|
| E31 | Does the per-component network fail because it cannot express the set-up cost? | With one extra term for "any replacement", the per-component network is at least as good as DDQN-v2 on all three scenarios. That would show E30 failed on the missing visit term; if it is still worse, the sum of per-component terms is the wrong structure for these policies | As E30 with `--visit-term`: Q(s, a) = V(s) + 1[a replaces anything]·B(s) + Σ_i A_i(s, a_i). The replacement cost of a visit is exactly 30 + Σ_i (c_R,i − 30) for the replaced components, which this form can express and the plain sum cannot. Tag `v2fv` |

- Decision rule unchanged: "different" means a mean gap over the five seeds of at least 1% with the same sign in every seed. As a secondary measure, the 90% t-interval over the seeds and an equivalence test at ±1% are reported, giving "equivalent", "different" or "inconclusive".
- Confounds in E24: the exploration schedule (30% of the steps) and the learning-rate decay (over all steps) stretch with the number of steps, and the replay buffer stays at 100k transitions. A change in E24 is therefore the effect of the longer run as a whole, not of the number of samples alone.

### E26. Which decisions cost DDQN the gap? (13:16–13:29)

`python -m scripts.decision_regret --scenario <name> --run ddqn-v2_<name>_s0 --ref <rule> --episodes 100 --reps 30`. DDQN-v2 seed 0 is run for 100 episodes (seeds 30000–30099). At every state where its action differs from the rule's, the rule's advantage A^rule_t(s, a_DDQN) is estimated by 30 pairs of rollouts to the end of the episode (one pair starts with DDQN's action, the other with the rule's, both follow the rule afterwards, same random numbers at every inspection). The sum over an episode estimates that episode's J(DDQN) − J(rule) (performance difference lemma, finite horizon, no discount).

Checks of the tool, both passed:

- **Against exact values.** On `gp_K2s_cal8` the rule was also evaluated exactly on the DP grid. Over 349 disagreements the rollout estimate minus the grid value is +0.09 ± 0.76 cost units, and 6.3% of the states are more than 2 standard errors apart (5% expected).
- **Closure.** In every run the sum of advantages agrees with the gap measured directly on the same episodes within 2 standard errors.

Disagreements are grouped by how DDQN's action differs: whether to visit at all ("when"), or which components to replace on a visit ("which": replaces fewer, more, or other components). Contributions are in percent of the rule's cost rate.

| Scenario (rule) | States where the actions differ | Gap, sum of advantages | Measured on the same episodes | "Which" | "When" |
|---|---:|---:|---:|---:|---:|
| `gp_K6s_cal8` (`rule-phase2`) | 18.9% | +1.37% ± 0.25 | +2.02% ± 0.51 | +1.40% | −0.02% |
| `gp_K6s_cap3` (`rule-blind`) | 21.7% | +1.36% ± 0.23 | +1.93% ± 0.46 | +1.21% | +0.15% |
| `gp_K6s` (`rule-blind`) | 15.5% | −0.11% ± 0.18 | −0.26% ± 0.40 | +0.19% | −0.31% |

The "when" column also contains the 5 and 2 states where DDQN left a failed component in place (+0.04% and +0.05%).

- **The loss is in the choice of components, not in the timing.** In both cases where DDQN loses, the "which" decisions account for the whole gap. On `gp_K6s_cal8` the largest part is "replaces fewer" (+0.77%): DDQN leaves out components the rule would replace on the same visit.
- **With the calendar the loss is in peak intervals:** 68.2 cost units per episode at peak, 1.1 off-peak.
- **DDQN's own Q-values cannot tell the subsets apart.** At the "which" disagreements DDQN believes its choice is better by a median of 7.2 (`cal8`) and 4.3 (`cap3`) cost units. In fact its choice is worse on average by 5.8 and 4.5 units, and worse in 59% and 57% of the states; the median size of the true difference is 13–17 units. At "when" disagreements DDQN is right about as often as wrong. The differences between subsets are about the size of the network's estimation error, against an episode cost of about 5,000 (inference: the small action-gap problem).
- **Two components against the optimum** (`--ref dp`, exact from the grid, 300 episodes): DDQN differs from the optimal action in 3.5% (`gp_K2s_cal8`) and 2.5% (`gp_K2s_cap1`) of the states. Its loss (+0.50% and +0.33%) comes mainly from visiting when the optimum waits (+0.26% and +0.25%). With two components there are only three non-empty subsets, so "which" errors are rare.
- Seed 0 only. The hybrids of E29 check the conclusion on all five seeds.

### E29. When to visit, or which components to replace? (13:28–13:40)

`python -m scripts.hybrid_policies --scenario <name> --ref <rule>`, all 5 seeds of DDQN-v2, 1000 test episodes. Two hybrids swap one half of the decision between DDQN and the rule:

- **DDQN's timing, the rule's components**: visit when DDQN would replace something; then replace what the rule replaces on a visit (failed components and every component at or above its lower threshold, within the cap). In all 15 runs the rule's set was never empty on a DDQN visit.
- **The rule's timing, DDQN's components**: visit when the rule would; then take DDQN's best action among those that replace something.

Percent above the rule, mean over seeds (range over seeds):

| Scenario | DDQN | DDQN's timing, rule's components | Rule's timing, DDQN's components |
|---|---:|---:|---:|
| `gp_K6s_cal8` | +1.70 (+1.05 to +2.45) | +0.11 (−0.01 to +0.18) | +1.62 (+1.21 to +2.31) |
| `gp_K6s_cap3` | +1.46 (+1.24 to +1.76) | +0.09 (+0.04 to +0.15) | +1.67 (+1.53 to +2.07) |
| `gp_K6s` | +0.51 (+0.19 to +1.10) | −0.12 (−0.27 to +0.08) | +0.67 (+0.32 to +0.98) |

- **Hypothesis confirmed in every seed.** Replacing DDQN's choice of components with the rule's removes the gap (within 0.18% in all 15 runs). Keeping DDQN's choice of components keeps the gap, even with the rule's timing.
- **DDQN's timing is as good as the rule's.** On `gp_K6s` the hybrid is 0.12% better than the rule on average (4 of 5 seeds below it). That is not "different" by the decision rule.
- **Cause, stated with its limits.** DDQN outputs one Q-value per subset (64 actions, or 42 under the cap) and has to rank subsets whose values differ by about 0.3% of an episode's cost (E26). The rule decides component by component with one threshold each. The weakness is the joint choice in a combinatorial action space, not the decision to act. Whether an agent that decides per component closes the gap has not been tested yet.

### E25. Does the rule's lead come from its larger simulation budget? (13:18–13:35)

`python -m scripts.headroom --scenario <name> --tune-episodes 5|20 --grid-episodes 5|10 --tag=-te5|-te20`. The same tuning procedure with fewer episodes per candidate. Steps are the simulated inspection intervals used for tuning; validation (2 × 300 episodes) is not included. One tuning per budget.

| Scenario | Rule, tuning steps → cost rate | DDQN-v2 (0.41M steps, incl. validation) |
|---|---|---:|
| `gp_K6s_cal8` (best of `rule-blind`, `rule-phase2`) | 0.89M → 5.403 · 3.68M → 5.228 · 51.4M → 5.077 | 5.163 ± 0.030 |
| `gp_K6s_cap3` (best of `rule-blind`, `rule-advance`) | 0.74M → 5.574 · 6.14M → 5.579 · 44.9M → 5.563 | 5.644 ± 0.012 |

- **With the calendar, the rule's lead exists only at a large budget.** At about twice DDQN's budget the calendar rule is 4.6% worse than DDQN, and at nine times it is still 1.2% worse. It overtakes DDQN only with about 125 times DDQN's budget. Its 24 thresholds need many evaluations to tune.
- **Under the cap the rule is ahead at any budget.** At 0.74M steps it is already 1.2% better than DDQN, and more tuning adds little. The lead comes from the rule's structure, not from extra simulation.
- Caveats: one tuning per budget, so each value carries tuning noise (E28 measures that noise for the full budget); the DDQN curve against budget follows in E24.

### E30. A network that scores each component separately (13:37–14:05)

`python -m scripts.run_batch results/jobs_e30.txt --workers 5 --prefix e30`. DDQN-v2 with `FactoredQNet`: Q(s, a) = V(s) + Σ_i A_i(s, a_i), 12 advantage outputs instead of 64 (42 under the cap). Everything else as DDQN-v2: 200k steps, 5 seeds.

| Scenario | Rule | DDQN-v2 | Per-component DDQN | Per-component − rule (range over seeds) |
|---|---:|---:|---:|---:|
| `gp_K6s_cal8` | 5.077 (`rule-phase2`) | 5.163 ± 0.030 | 5.391 ± 0.048 | +6.19% (+5.09 to +7.54), different |
| `gp_K6s_cap3` | 5.563 (`rule-blind`) | 5.644 ± 0.012 | 5.752 ± 0.016 | +3.39% (+3.03 to +3.79), different |
| `gp_K6s` | 5.252 (`rule-blind`) | 5.279 ± 0.020 | 5.397 ± 0.013 | +2.74% (+2.53 to +3.16), different |

- **Hypothesis rejected.** The per-component network is worse than DDQN-v2 in all three scenarios, by 2.2–4.4%, and in every seed.
- Failures and replacements per episode are about the same as DDQN-v2's (for example `gp_K6s`: 5.1 failures and 143 replacements against 5.5 and 145). The loss is in which components are replaced together, not in how often (inference from these totals).
- Explanation tested in E31: the replacement cost of a visit is 30 + Σ_i (c_R,i − 30) over the replaced components, so the value of replacing one component depends on whether anything else is replaced at the same visit. A sum of independent per-component terms cannot express that dependence.

### E31. The per-component network with a visit term (14:07–14:30)

`python -m scripts.run_batch results/jobs_e31.txt --workers 5 --prefix e31`. As E30 with `--visit-term`: Q(s, a) = V(s) + 1[a replaces anything]·B(s) + Σ_i A_i(s, a_i). 200k steps, 5 seeds.

| Scenario | Rule | DDQN-v2 | Per-component | Per-component + visit term | Last − rule (range over seeds) |
|---|---:|---:|---:|---:|---:|
| `gp_K6s_cal8` | 5.077 | 5.163 (+1.70%) | 5.391 (+6.19%) | 5.150 (+1.45%) | +1.45% (+0.87 to +2.03), different |
| `gp_K6s_cap3` | 5.563 | 5.644 (+1.46%) | 5.752 (+3.39%) | 5.628 (+1.16%) | +1.16% (+0.81 to +1.47), different |
| `gp_K6s` | 5.252 | 5.279 (+0.51%) | 5.397 (+2.74%) | 5.266 (+0.25%) | +0.25% (+0.08 to +0.50), parity |

- **Hypothesis confirmed.** With the visit term the per-component network is at least as good as DDQN-v2 on all three scenarios (0.25–0.29% below it). The missing visit term was what made E30 fail.
- **The gap to the rule is reduced, not closed.** It shrinks by 15–50% (cal8 1.70% → 1.45%, cap3 1.46% → 1.16%, base 0.51% → 0.25%) and stays "different" with the calendar and under the cap.
- Giving the network the structure of the cost (set-up + per component) helps, with 13 outputs instead of 64. The rule's remaining lead on the "which" decision is not explained by the network's output structure alone (inference).

### E24. Is DDQN short of training? (13:12–14:55)

`python -m scripts.run_batch results/jobs_e24.txt --workers 8 --prefix e24`. DDQN-v2 with 64 hidden units as before, 800k and 2M steps instead of 200k; 21 validation checks in the second half as before (every 20k and 50k steps); 5 seeds.

| Scenario (rule) | 200k steps | 800k steps | 2M steps | Rule |
|---|---:|---:|---:|---:|
| `gp_K6s_cal8` (`rule-phase2`) | 5.163 ± 0.030 (+1.70%, different) | 5.107 ± 0.006 (+0.60%, parity) | 5.099 ± 0.010 (+0.44%, parity) | 5.077 |
| `gp_K6s_cap3` (`rule-blind`) | 5.644 ± 0.012 (+1.46%, different) | 5.623 ± 0.004 (+1.08%, different) | 5.595 ± 0.009 (+0.56%, parity) | 5.563 |

Seed ranges of the gap: `cal8` +0.42 to +0.74 (800k) and +0.21 to +0.64 (2M); `cap3` +0.99 to +1.18 (800k) and +0.33 to +0.70 (2M).

- **Hypothesis confirmed.** The gap shrinks to half or less: with the calendar already at 800k steps (1.70% → 0.60%), under the cap at 2M (1.46% → 0.56%). Both are at parity with the rule at 2M steps.
- **The spread over seeds drops to a third or less** (SD 0.030 → 0.006–0.010 and 0.012 → 0.004–0.009).
- **Still improving at 2M.** In all ten 2M runs the best validation checkpoint lies in the last 15% of training (1.7M–2M steps).
- Together with E26 and E29: DDQN's weakness on "which" decisions is mainly a matter of samples. The value differences between subsets are small (E26), so the network needs many more transitions to rank them, and with ten times the training it ranks them as well as the rule within the decision threshold (inference for the mechanism; the effect is measured).
- **Budget comparison with E25.** At about 2.2M simulated steps (2M training + validation) DDQN reaches 5.099 with the calendar, while the rule tuned with 3.7M steps reaches 5.228 and needs 51M to reach 5.077. Under the cap the rule is ahead at every budget measured: 5.574 at 0.74M against DDQN's 5.595 at 2.2M.
- Confounds stated before the run apply: the exploration period and the learning-rate decay stretch with the training length.

### E27. Does the gap grow with the number of components? (13:18–14:19)

`gp_K4s` = components 1–4 of `gp_K6s` (and `gp_K2s` = components 1–2), each with the calendar of ratio 8 and with a cap of half the components (1, 2, 3 replacements per visit). New runs: `results/jobs_e27_rules.txt` (three rule tunings with `scripts.headroom`, `--families`, 200 tuning episodes per candidate) and `results/jobs_e27.txt` (DDQN-v2, 5 seeds, 200k steps, for `gp_K4s`, `gp_K4s_cal8`, `gp_K4s_cap2`). Then `scripts.analyze_gap` on the nine scenarios into `results/gap_table_e27.csv`. 1000 test episodes. No hypothesis.

DDQN-v2 − best tuned rule with the same information (%, mean over 5 seeds, range in brackets):

| Components (joint actions) | Base | Calendar ratio 8 | Cap of half the components |
|---|---:|---:|---:|
| 2 (4) | −0.17 (−0.27 to −0.08) | +0.04 (−0.17 to +0.29) | −0.07 (−0.22 to +0.04) |
| 4 (16) | −0.42 (−0.61 to −0.16) | +0.09 (−0.07 to +0.32) | +0.12 (−0.13 to +0.39) |
| 6 (64) | +0.51 (+0.19 to +1.10) | +1.70 (+1.05 to +2.45), different | +1.46 (+1.24 to +1.76), different |

Best rules for four components: two-level (base), `rule-phase2` (calendar), `rule-advance` (cap).

- **Up to four components DDQN is at parity in all three conditions**, and every 90% interval lies inside ±1% (equivalent).
- **The gap appears only at six components, and only with the calendar or the cap.** The base six-component machine stays at parity.
- This fits E26 and E29, where DDQN loses on which components to replace: the number of joint actions grows as 2^K (inference; the number of components and the number of joint actions change together and are not separated here).

### E28. Is the single tuned rule a fair reference? (13:12–14:47)

Two parts. (1) `python -m scripts.analyze_gap` on all 18 scenarios with the new secondary measures (90% t-interval over the five seeds, verdict at ±1%, tail of the episode costs). (2) `python -m scripts.run_batch results/jobs_e28.txt --workers 4 --prefix e28 --module scripts.headroom`: the full tuning procedure repeated on tuning episodes 1000–1199 and 2000–2199 (`--tune-seed`), validation and test episodes unchanged.

(1) Equivalence. 14 of 18 scenarios are "equivalent" (the 90% interval of DDQN-v2 − best rule lies inside ±1%). The other four all have six components and DDQN costs more:

| Scenario | DDQN − best rule | 90% interval | Verdict | Worst 5% of episodes |
|---|---:|---:|---|---:|
| `gp_K6s_cal2` | +0.96% | +0.77% to +1.15% | inconclusive | +1.20% |
| `gp_K6s_cal4` | +1.22% | +0.86% to +1.59% | inconclusive | +1.94% |
| `gp_K6s_cal8` | +1.70% | +1.14% to +2.26% | different | +1.81% |
| `gp_K6s_cap3` | +1.46% | +1.24% to +1.67% | different | +1.78% |

This agrees with the teammate's experiment A (E19). `gp_K6s_cal4` is "different" by the main decision rule (mean ≥ 1%, same sign in all seeds) but "inconclusive" by the interval.

(2) Repeated tuning, cost rate on the test episodes:

| Scenario (rule) | Tuning episodes 0–199 | 1000–1199 | 2000–2199 | DDQN-v2 |
|---|---:|---:|---:|---:|
| `gp_K6s_cal8` (`rule-phase2`) | 5.077 | 5.083 | 5.095 | 5.163 |
| `gp_K6s_cap3` (`rule-blind`) | 5.563 | 5.585 | 5.561 | 5.644 |

- **Hypothesis rejected, narrowly.** The repeats are up to 0.36% (calendar) and 0.39% (cap) away from the saved rule, against the predicted 0.3%. Tuning noise of this size is part of every rule value in this log.
- **The conclusion does not depend on which tuning is used.** Against each of the three tunings, DDQN-v2 is behind by 1.3–1.7% with the calendar and by 1.1–1.5% under the cap, "different" by the decision rule every time.
- In the repeat on episodes 2000–2199 under the cap, the priority by margin was chosen over the priority by level (both are tuned; E14), so the choice of priority is itself affected by tuning noise.
- A bug was found on the way: `scripts/analyze_gap.py` matched result folders with a glob, so for `gp_K4` and `gp_K6s` it could read a rule of a perturbed machine (`gp_K4_shared50` matches `gp_K4_s*`). Fixed by matching the folder name exactly; `scripts/eval_cross.py` got the same guard. The page, the README and earlier log entries use other code and were not affected.

### Plan for the E23 controls and E32, written before they were run (18:50)

- **E23 controls (Q11, first part), as planned on 2026-12-07:** `gp_K2_rt1`, `gp_K2_rt2`, `gp_K2_rt4` (with the optimum) and `gp_K4_rt1`, `gp_K4_rt2`, `gp_K4_rt4`, without a calendar. Prediction as registered: the stop acts like a set-up cost per visit, the two-level rule stays within 1% of the optimum for two components at every stop length, and DDQN-v2 (5 seeds) is at parity with the rule by the decision rule of this log. Jobs: the lines of `results/jobs_e23_rules.txt` and `results/jobs_e23.txt` without `cal4`, copied to `results/jobs_e23c_rules.txt` and `results/jobs_e23c.txt`. If a control fails, the stop alone is enough to defeat the rule and the calendar is not needed for the E23 result.
- **E32. Where does the best rule lose to the optimum in E23?** `scripts/decision_regret.py` with the rule as the policy under test (new option `--run rule:<method>`) and the exact optimum as reference (`--ref dp`). The gap of the rule is then the sum of A*(s, a_rule) over the states the rule visits, split by the type of disagreement and by calendar position. 200 episodes for `gp_K2s_cal4_rt2` and `gp_K2s_cal4_rt4` with `rule-phase3` (the best rule), and DDQN-v2 seed 0 as a contrast.
  - Sanity check: the sum of the advantages agrees with the measured gap within 2 SE, and the measured gap is near the +1.6% and +3.2% of E23.
  - Prediction: more than half of the rule's loss is at off-peak positions where the optimum replaces and the rule does not, or replaces more components than the rule: the optimum moves replacements ahead of the peak so that the stop falls in cheap time, which the one extra threshold of `rule-phase3` captures only in part.
  - Verdict: a type of disagreement or a group of calendar positions is named as the cause if it carries at least half of the summed advantage.

### E32. Where does the best rule lose to the optimum in E23? (19:00–19:10)

`python -m scripts.decision_regret --scenario gp_K2s_cal4_rt2 --ref dp --run rule:rule-phase3 --episodes 200`, the same for `rt4`, and both with `--run ddqn-v2_gp_K2s_cal4_rt<t>_s0`. 200 episodes (seeds 30000+), exact A* from the DP grid at every state where the action differs. Visits by calendar position on the same episodes: `results/e32_visits_by_position.json`. Contributions in % of the optimum's cost rate.

| | `rule-phase3`, stop 2 | `rule-phase3`, stop 4 | DDQN-v2 seed 0, stop 2 | DDQN-v2 seed 0, stop 4 |
|---|---:|---:|---:|---:|
| Gap measured on these episodes (%) | +1.40 ± 0.42 | +3.71 ± 0.52 | +0.53 ± 0.28 | +0.85 ± 0.39 |
| Sum of the advantages (%) | +1.61 ± 0.08 | +3.39 ± 0.12 | +0.35 ± 0.03 | +0.47 ± 0.03 |
| States where the action differs from the optimum | 1086 (5.4%) | 1406 (7.0%) | 503 (2.5%) | 477 (2.4%) |
| At peak positions 5–9 | +1.06 | +2.42 | +0.27 | +0.34 |
| of which: replaces at position 9, the optimum waits | +0.67 | +1.85 | +0.08 | +0.03 |
| At off-peak positions 0–4 | +0.55 | +0.97 | +0.08 | +0.13 |
| of which: does less than the optimum (no visit, or fewer components) | +0.48 | +0.43 | +0.05 | +0.12 |

Replacement visits per calendar cycle (stop 2 / stop 4):

| Position | 0 (first off-peak) | 4 (last off-peak) | 9 (last peak) |
|---|---:|---:|---:|
| Optimum | 0.25 / 0.35 | 0.64 / 0.87 | 0.14 / 0.14 |
| DDQN-v2 seed 0 | 0.27 / 0.38 | 0.67 / 0.84 | 0.13 / 0.12 |
| `rule-phase3` | 0.09 / 0.13 | 0.49 / 0.69 | 0.25 / 0.30 |

- **Sanity check passed.** In all four runs the sum of the advantages agrees with the measured gap within 2 SE. The rule's gap on these 200 episodes (+1.40% and +3.71%) is near the +1.58% and +3.21% of E23.
- **Prediction rejected.** Off-peak states where the rule does less than the optimum carry about 30% (stop 2) and 12% (stop 4) of the rule's loss, not more than half.
- **The loss is at the peak.** Peak positions carry two thirds (stop 2) and 71% (stop 4) of it. The largest single part is the last peak inspection: the rule replaces there and the optimum waits, 42% and 55% of the loss.
- **What the optimum does:** it moves replacements from the last peak inspection to the next one, the first off-peak inspection, where the stop costs a quarter (multiplier 0.4 against 1.6), and it replaces more at the last off-peak inspection. DDQN does the same (rows above); it disagrees with the optimum in a half (stop 2) to a third (stop 4) as many states as the rule, and its small loss is spread over positions.
- **Why the rule cannot (interpretation, tested in E33):** its thresholds depend on the phase only; position 9 shares the peak thresholds, so the rule has no way to wait one inspection for the cheap interval. DDQN sees the position in the cycle and learns a different action for position 9.

### E23 controls. Replacement takes time, no calendar (18:49–19:11)

`results/jobs_e23c_rules.txt` (6 rule tunings, `scripts.headroom`, plus the optimum for two components) and `results/jobs_e23c.txt` (30 DDQN-v2 runs, 5 seeds each), then `python -m scripts.analyze_gap --scenario gp_K2_rt1 gp_K2_rt2 gp_K2_rt4 gp_K4_rt1 gp_K4_rt2 gp_K4_rt4 --out results/gap_table_e23c.csv`. 1000 test episodes each.

| Scenario | Optimum | Tuned rule (vs optimum) | DDQN-v2 (vs optimum) | DDQN − rule (seeds) | 90% interval, ±1% |
|---|---:|---:|---:|---:|---|
| `gp_K2_rt1` | 7.5825 | 7.5915 (+0.12%) | 7.5887 ± 0.0064 (+0.08%) | −0.04% (−0.12 to +0.07) | −0.12 to +0.04, equivalent |
| `gp_K2_rt2` | 8.1338 | 8.1383 (+0.06%) | 8.1377 ± 0.0030 (+0.05%) | −0.01% (−0.06 to +0.04) | −0.04 to +0.03, equivalent |
| `gp_K2_rt4` | 8.9194 | 8.9418 (+0.25%) | 8.9326 ± 0.0032 (+0.15%) | −0.10% (−0.14 to −0.05) | −0.14 to −0.07, equivalent |
| `gp_K4_rt1` | – | 11.7310 | 11.7424 ± 0.0086 | +0.10% (−0.01 to +0.18) | +0.03 to +0.17, equivalent |
| `gp_K4_rt2` | – | 12.0345 | 12.0453 ± 0.0070 | +0.09% (−0.00 to +0.15) | +0.03 to +0.15, equivalent |
| `gp_K4_rt4` | – | 12.6726 | 12.6186 ± 0.0085 | −0.43% (−0.48 to −0.31) | −0.49 to −0.36, equivalent |

The tuned rule is the better of the single-threshold and the two-level rule on the validation episodes: two-level for two components, single thresholds per component for four (for example `single (0.75, 0.8, 0.75, 0.75)` at stop 4).

- **Q11, first part, supported.** Without a calendar the tuned rule stays within 0.25% of the optimum for two components at every stop length, and DDQN-v2 is at parity with the rule in all six scenarios (largest mean gap 0.43%, all 90% intervals inside ±1%).
- **So the E23 result needs the calendar.** A stop alone acts like a set-up cost per visit, which the rule handles. The rule loses only when the stop meets a downtime cost that changes over time (E23: 1.3% and 3.0% behind DDQN); E32 located that loss at the last peak inspection.
- **A small trend for four components:** at stop 4 DDQN is cheaper than the rule in all five seeds (−0.31% to −0.48%), within the parity band. Not followed up.

### Plan for E33, written after E32 and before E33 was run (19:05)

E32 (entry to follow) found that the best calendar rule loses most at the peak, and most of all at the last peak inspection (position 9), where it replaces and the optimum waits one inspection so that the stop falls in the cheap off-peak interval.

- **E33. Does a threshold for the last peak inspection close the gap?** `rule-phase4` = `rule-phase3` with a fourth group of thresholds for position 9. Tuned by `scripts/phase_rule.py` with the grid, tuning episodes (300, seed 0) and weights of `scripts/headroom.py`, starting from the tuned `rule-phase3` with the peak thresholds copied to the new group (this start reproduces `rule-phase3` exactly; checked on 50 episodes). Scored on the usual 1000 test episodes. `gp_K2s_cal4_rt2` and `gp_K2s_cal4_rt4`.
- Prediction: the gap of the rule to the optimum falls to at most 60% of that of `rule-phase3` (from +1.58% and +3.21%) at both stop lengths, because position 9 carries 42% and 55% of the summed advantage in E32. DDQN-v2 may then be at parity with the rule at `rt2`.
- Verdict: E32's reading (the rule lacks a threshold for the last peak inspection) is confirmed if the prediction holds at both stop lengths; if the gap falls by less than 20%, the rule family cannot express the deferral and the reading is wrong or incomplete.

### E33. A threshold group for the last peak inspection (18:54–19:30)

`python -m scripts.phase_rule --scenario gp_K2s_cal4_rt2` and the same for `rt4`, as planned above (300 tuning episodes, seed 0; 1000 test episodes). Groups of calendar positions: 0–3 off-peak, 4 last off-peak, 5–8 peak, 9 last peak. Outputs: `results/rule-phase4_<scenario>_s0/eval.csv`, `results/phase4_<scenario>.json`. Tuning took 27 and 35 minutes on one core.

| Stop | `rule-phase3` − optimum | `rule-phase4` − optimum | Share of the gap removed | DDQN-v2 − `rule-phase4` (5 seeds) |
|---|---:|---:|---:|---:|
| 2 | +1.58% | +0.60% ± 0.17 | 62% | −0.32% (−0.49 to +0.05), parity |
| 4 | +3.21% | +1.06% ± 0.19 | 67% | −0.93% (−0.99 to −0.84), parity |

Tuned thresholds (component 1, component 2; lower then upper):

| Stop | Peak (5–8), upper | Last peak (9), lower | Last peak (9), upper |
|---|---|---|---|
| 2 | 0.8, 0.725 | 0.5, 0.5 | 0.85, 0.85 |
| 4 | 0.75, 0.75 | 0.275, 0.85 | 0.9, 0.9 |

- **Prediction holds at both stop lengths; E32's reading is confirmed.** The new group removes 62% and 67% of the gap to the optimum (at least 40% was required). Measured directly on the same episodes, `rule-phase4` is 0.97% and 2.09% cheaper than `rule-phase3` (SE 0.17 and 0.20).
- **The tuned rule waits at the last peak inspection:** its upper thresholds there (0.85–0.9) are above the peak ones (0.725–0.8), so it replaces at position 9 only when a component is close to failure.
- **DDQN and the extended rule are at parity** by the decision rule at both stop lengths. At stop 4 DDQN is still cheaper in all five seeds (−0.84% to −0.99%), just under the 1% threshold; DDQN is 0.12% above the optimum there, the rule 1.06%.
- So the only condition in which DDQN clearly beat a tuned rule with the same information (E23) came from a missing parameter group in the rule, not from information the rule lacked. DDQN found the deferral without any change to its set-up; the rule needed the exact decomposition with DP (E32) to show what was missing.
- Caveat: the fourth group was designed after seeing E32 (the prediction and verdict were written before the run). It is checked on one two-component machine only. E34 checked it on four held-out conditions: it does not generalise.

---

### Plan for E34, written before it was run (Dec 10, 20:45)

E33 added a fourth threshold group (the last peak inspection) after seeing E32, and checked it on the machine it was designed on (`gp_K2s_cal4_rt2`, `rt4`). E34 checks it on conditions that played no part in the design.

- **Question:** does `rule-phase4` close most of the gap of `rule-phase3` to the optimum on held-out conditions, and is DDQN then at parity with it?
- **Held-out scenarios** (two components, so the exact optimum is known): `gp_K2s_cal8_rt2`, `gp_K2s_cal8_rt4` (same machine, peak/off-peak ratio 8 instead of 4) and `gp_K2_cal4_rt2`, `gp_K2_cal4_rt4` (the paper's two-component GP machine, ratio 4).
- **Runs, unchanged protocol:** `scripts.headroom` (optimum, `rule-blind`, `rule-phase2`, `rule-phase3`; 300 tuning episodes, seed 0), then `scripts.phase_rule` (`rule-phase4` from the tuned `rule-phase3`), DDQN-v2 with 5 seeds and the E23 flags, 1000 test episodes. `results/jobs_e34_rules.txt`, `results/jobs_e34.txt`.
- **Prediction:** in every scenario where `rule-phase3` is at least 1% above the optimum, `rule-phase4` removes at least 40% of that gap, and DDQN-v2 − `rule-phase4` is parity by the decision rule. A scenario where `rule-phase3` is within 1% of the optimum is reported but does not count.
- **Verdict:** confirmed if the prediction holds in every scenario that counts; partly confirmed if in some; the fourth group does not generalise if it removes less than 20% of the gap in any scenario that counts.
- **Sanity checks:** the optimum is not above any policy by more than 2 SE; `rule-phase4` is not worse than `rule-phase3` on the tuning episodes (it starts from it); DDQN-v2 is within 1% of the optimum, as in E23.
- **Deadline:** all runs end before Dec 12.

### Plan for E35, written before it was run (Dec 10, 21:48)

- **Question:** can the deferral at the last peak inspection be read off DDQN without the DP? E33 found what the rule was missing only through an exact decomposition against the optimum (E32), and the optimum exists for two components only.
- **Method** (`scripts/tree_deferral.py`): for each DDQN-v2 seed (0–4), roll the agent out on 300 episodes (seeds 20000+) and fit one decision tree per component on the features of E15 (own level, the other component, peak or not, inspections until the phase changes), depth 2, 3 and 4. For every calendar position read the tree's threshold: the lowest own level at which it replaces a working component while the other component is new. Agreement with DDQN on 100 further episodes; each tree policy scored on the usual 1000 test episodes.
- **Scenarios:** `gp_K2s_cal4_rt2`, `gp_K2s_cal4_rt4` (E23, main) and the four E34 scenarios (held out).
- **Control:** the same trees fitted to the optimal policy (`--source dp`) in the two E23 scenarios must show the higher threshold at position 9, since E32 found that the optimum waits there. If they do not, the probe cannot see the deferral and (a)–(c) are not tested.
- **Predictions (depth 4):**
  - (a) In both E23 scenarios the threshold at the last peak inspection (position 9) is higher than at every other peak position (5–8), for both components, in at least 4 of 5 seeds.
  - (b) In both E23 scenarios the tree policy removes at least half of the gap of `rule-phase3` to the optimum (tree − optimum ≤ 0.5 × (`rule-phase3` − optimum)) in at least 4 of 5 seeds.
  - (c) (a) holds in each of the four E34 scenarios.
- **Verdict:** if (a) holds, DDQN shows the deferral without the DP; if (b) holds too, the tree is a usable rule. If (a) fails, the deferral is in DDQN's actions but not recoverable by a shallow tree on these features, and the DP was needed.
- **Sanity check:** the depth-4 tree takes DDQN's action in at least 90% of the held-out states.
- Runs end before Dec 12, like E34.

### E35. Can a tree fitted to DDQN show the deferral without the DP? (21:52–21:54)

`python -m scripts.run_batch results/jobs_e35.txt --workers 10 --prefix e35 --module scripts.tree_deferral` (30 DDQN-v2 runs and 2 runs on the optimal policy), then `python -m scripts.tree_deferral --summary` (`results/e35_summary_depth4.csv`, `depth3.csv`). Depth 4 unless stated; thresholds are read with the other component new.

| Scenario | Agreement with the source | Tree policy − optimum | Source − optimum | Higher threshold at position 9, both components |
|---|---:|---:|---:|---:|
| Optimal policy, `gp_K2s_cal4_rt2` (control) | 0.917 | +8.42% | 0 | no (component 2 lower: 0.485 against 0.730) |
| Optimal policy, `gp_K2s_cal4_rt4` (control) | 0.933 | +7.70% | 0 | no (component 1 lower: 0.915 against never) |
| DDQN-v2, `gp_K2s_cal4_rt2` | 0.896–0.938 | +2.39 to +12.51% | +0.28% | 0 of 5 seeds |
| DDQN-v2, `gp_K2s_cal4_rt4` | 0.926–0.935 | +5.41 to +11.43% | +0.12% | 0 of 5 |
| DDQN-v2, `gp_K2s_cal8_rt2` | 0.894–0.913 | +6.41 to +13.52% | +0.42% | 2 of 5 |
| DDQN-v2, `gp_K2s_cal8_rt4` | 0.883–0.916 | +10.02 to +32.58% | +0.27% | 0 of 5 |
| DDQN-v2, `gp_K2_cal4_rt2` | 0.917–0.935 | +0.37 to +0.52% | +0.27% | 0 of 5 |
| DDQN-v2, `gp_K2_cal4_rt4` | 0.876–0.893 | +1.81 to +1.99% | +0.17% | 0 of 5 |

(Ranges over the five seeds. `rule-phase3` − optimum is +1.58% and +3.21% in the E23 scenarios.)

- **The control fails, so (a) and (c) are not tested.** Trees fitted to the optimal policy itself do not show a higher threshold at the last peak inspection, although E32 found that the optimum waits there. At depth 3 the control fails as well (one component higher in `rt4`, the other equal). The probe, a shallow tree on the features of E15, cannot see the deferral. DDQN's trees show it in 2 of 30 runs, which says nothing given the control.
- **(b) is rejected.** No tree policy removes half of `rule-phase3`'s gap; in the E23 scenarios every tree is 2.4–12.5% above the optimum, worse than `rule-phase3`. The trees of the optimal policy are 7.7–8.4% above it.
- **High agreement does not mean low cost.** The trees take the source's action in 88–94% of the states and still lie 0.4–33% above the optimum, while their sources lie within 0.7% of it. The errors fall on the rare states where a replacement is due, which a tree fitted for accuracy gives up first (interpretation; the failures per episode were not recorded). Only in `gp_K2_cal4_rt2` is a tree close to its source (+0.37 to +0.52% against +0.27%).
- **Sanity check partly failed:** agreement is at least 90% in 23 of 32 runs (not in `gp_K2_cal4_rt4` and in some `gp_K2s_cal8` seeds).
- **So the DP was needed in E32–E33.** Reading a rule off DDQN by imitation weighs every state equally; the decomposition of E32 weighs each disagreement by its cost (A*), which is what pointed at the last peak inspection. A DP-free route would weigh disagreements by an estimated advantage, for example rollouts with DDQN as the reference policy (the E26 tool with roles swapped); not run.

### E34. Does the threshold group for the last peak inspection hold on held-out conditions? (20:50–22:29)

As planned above: `python -m scripts.run_batch results/jobs_e34_rules.txt --workers 4 --prefix e34r --module scripts.headroom` (20:50–21:58), then `python -m scripts.phase_rule --scenario <name>` for the four scenarios in parallel (21:58–22:29, 17–31 minutes each), and `python -m scripts.run_batch results/jobs_e34.txt --workers 14 --prefix e34` (20 DDQN-v2 runs, 20:50–21:21, none failed). 1000 test episodes. The best rule without the fourth group is `rule-phase3` in all four.

| Scenario | Optimum | `rule-phase3` − optimum | `rule-phase4` − optimum | Share of the gap removed | DDQN-v2 − optimum | DDQN − `rule-phase3` | DDQN − `rule-phase4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gp_K2s_cal8_rt2` | 3.8906 | +2.32% | +1.19% | 49% | +0.42% | −1.86% (−1.96 to −1.60), different | −0.76% (−0.86 to −0.50), parity |
| `gp_K2s_cal8_rt4` | 4.6183 | +4.38% | +1.49% | 66% | +0.27% | −3.94% (−4.05 to −3.83), different | −1.20% (−1.32 to −1.09), different |
| `gp_K2_cal4_rt2` | 7.9688 | +0.34% | +0.43% | (does not count) | +0.27% | −0.08% (−0.16 to −0.03), parity | −0.17% (−0.25 to −0.11), parity |
| `gp_K2_cal4_rt4` | 8.7148 | +1.45% | +1.54% | −6% | +0.17% | −1.27% (−1.30 to −1.22), different | −1.36% (−1.39 to −1.31), different |

Tuned thresholds for the last peak inspection (upper, component 1 and 2) against the other peak inspections: `gp_K2s_cal8_rt2` 0.9, 0.825 against 0.75, 0.725; `gp_K2s_cal8_rt4` 0.925, 0.9 against 0.75, 0.75; `gp_K2_cal4_rt4` 0.85, 0.675 against 0.85, 0.65 (the tuning stayed at its start, the peak thresholds).

- **Sanity checks passed.** The optimum is below every policy. `rule-phase4` is not worse than `rule-phase3` on the tuning episodes (it starts there); on the test episodes it is 0.09% worse in both `gp_K2_cal4` scenarios, within tuning noise (E28). DDQN-v2 is within 0.7% of the optimum in every seed.
- **Verdict as registered: the fourth group does not generalise.** Three scenarios count (`rule-phase3` at least 1% above the optimum). On the machine it was designed for, at ratio 8 instead of 4, it removes 49% and 66% of the gap and waits at the last peak inspection as in E33, but at stop 4 DDQN is still 1.2% cheaper in every seed. On the paper's two-component machine at stop 4 it removes nothing (−6%): the tuning keeps the peak thresholds at position 9.
- **E23 replicates.** With a stop and a calendar DDQN beats the best rule with the same information by at least 1% in every seed in three of the four held-out conditions (−1.27% to −3.94%), and is at parity in the fourth, where the rule is within 0.34% of the optimum.
- **So E33's reading was right for one machine and incomplete in general.** Deferring to the cheap interval is what the optimum does on the slowly degrading machine, which fails about 5 times per episode. On `gp_K2_cal4`, which fails about 35 times per episode, waiting at the last peak inspection does not pay, and the 1.45% the rule loses lies elsewhere; where was not measured (an E32-style decomposition would show it).
- This weakens the conclusion of E33 ("the one condition in which DDQN clearly beat a tuned rule came from a missing parameter group"): with a stop and a calendar the rule family keeps missing decisions that DDQN finds, and each machine may need a different extension.

## Open issues

- **`cpp_B` does not match the paper.** "Replace failed" gives 8.00 against 7.24, and the best policies sit near 6.81 against the paper's DDQN 6.31. Five hypotheses about the shared-shock model were tested and rejected. E10 shows that 6.31 is below the optimum of our simulator (6.798), so the cause is a difference in the model, not in training.
- **`gp_K12` "replace failed"** gives 18.69 against 19.12.
- **No RL advantage over a well-tuned rule with the same information.** Both conditions proposed here on 2026-11-18 (a limit on replacements per visit, a downtime cost that changes over time) were tested in E13 and E14. Replacements that take time, combined with a production calendar, gave one (E23: DDQN is 1.3–3.0% below the best rule and within 0.3% of the optimum), until a threshold group for the last peak inspection brought the rule to parity (E33). That group does not generalise: on held-out conditions DDQN stays at least 1% ahead in two of three (E34). Without the calendar the stop alone gives none (E23 controls). A noisy inspection (E22) gives none: DDQN with three readings is at parity with a smoothing rule. Still open: partial repairs.
- **The optimum is known for two components only.** For four and six components rules and DDQN are compared with each other.
- **Rule tuning is noisy.** With 300 episodes per candidate one of 64 conditions in E11 was mistuned by 1.8 percentage points; conditions with rare, costly failures need more episodes.
- **Not yet run**: the condition sweep with four components and trained agents (`f4_*` scenarios).
- **Not yet run**: tabular agents with more training for fine tables (E18). Inspection interval (E20) and noisy inspection (E22) were run on 2026-12-10. The gamma step (E21) is checked by re-scoring; replacement time (E23) is run with the calendar and, as controls, without it (parity without it).
- **`r_bar`** (the average reward learned by centering) is saved in `config.json` only for runs made after 2026-11-17 20:23. Earlier v2 runs do not have it.

## Entry template

```markdown
### E<n>. <title> (<HH:MM–HH:MM>)

`<command>`. <scenario, seeds, steps, anything that differs from the conventions>

| ... | ... |

- <what the numbers show>
- <what to do next, or "(inference)" for an explanation that was not tested>
```
