"""E22: threshold rules under a noisy inspection, with and without the same information a deep agent gets.

Run from the project root, one noisy scenario per process (the noise-free scenario is derived from its name):
  python -m scripts.noisy_inspection --scenario gp_K2_n10

Policies, all scored on the same 1000 test episodes (same degradation paths; the noise has its own random stream):
  rule-exact      two-level rule tuned and scored WITHOUT noise (the scenario with noise_sd = 0): the price of the noise is
                  the gap to this
  rule-raw        two-level rule tuned and scored on the single noisy reading
  rule-filter     the same rule on an exponentially smoothed reading (policies.filtered.Filtered); the gain is chosen
                  from GAINS together with re-tuned thresholds, on validation episodes. This is the rule that
                  gets the information a history of readings carries
  dp-finite       (K = 2 only) optimum with exact information, scored on the noise-free scenario: a floor, not a rival

Results: results/<method>_<scenario>_s0/eval.csv and results/noisy_<scenario>.json (costs, parameters,
simulations used per rule, in units of 100 episodes). Trained agents are run separately (scripts.train_dqn
on the same scenario; names with h3 give the agent the last three readings).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.metrics import evaluate
from policies.filtered import Filtered
from policies.threshold import Opportunistic
from policies.tuning import GRID, descend, objective, tune_two_level

GAINS = (0.85, 0.7, 0.5, 0.35)
VAL_SEED, VAL_EPISODES = 5_000, 300


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--tune-episodes", type=int, default=300)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--paths", type=int, default=20_000)
    args = p.parse_args()

    sc = SCENARIOS[args.scenario]
    assert sc.noise_sd > 0, "pass a noisy scenario, e.g. gp_K2_n10"
    clean = SCENARIOS[re.sub(r"_n\d+(h\d+)?$", "", sc.name)]
    K, w = sc.K, (sc.c_D, 1.0, 0.0, 0.0)
    out, evals = {"scenario": sc.name, "noise_sd": sc.noise_sd, "policies": {}}, {}

    def record(method, scenario, policy, **extra):
        df = evaluate(scenario, policy, args.episodes)
        evals[method] = df
        d = Path("results") / f"{method}_{sc.name}_s0"
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "eval.csv", index=False)
        out["policies"][method] = {"cost_rate": float(df["cost_rate"].mean()),
                                   "se": float(df["cost_rate"].std(ddof=1) / np.sqrt(len(df))),
                                   "failures": float(df["n_system_failures"].mean()), **extra}
        print(f"  {method:12s} {df['cost_rate'].mean():.4f}", extra, flush=True)

    valid = lambda x: all(lo <= hi for lo, hi in zip(x[:K], x[K:]))
    two = lambda x: Opportunistic(x[:K], x[K:])
    x0 = [0.6] * K + [0.8] * K

    t0 = time.time()
    x_ex, _, n = tune_two_level(clean, w, args.tune_episodes, 0, x0)
    record("rule-exact", clean, two(x_ex), rule=[round(v, 3) for v in x_ex], simulations_100ep=n * args.tune_episodes // 100,
           seconds=round(time.time() - t0, 1))

    t0 = time.time()
    x_raw, _, n = tune_two_level(sc, w, args.tune_episodes, 0, x0)
    record("rule-raw", sc, two(x_raw), rule=[round(v, 3) for v in x_raw], simulations_100ep=n * args.tune_episodes // 100,
           seconds=round(time.time() - t0, 1))

    t0, n_sim, best = time.time(), 0, None
    for g in GAINS:
        score = lambda x, g=g: objective(sc, Filtered(two(x), g), w, args.tune_episodes, 0)
        x, _, n = descend(score, x_raw, [GRID] * (2 * K), valid, sweeps=3)
        n_sim += n * args.tune_episodes // 100
        val = objective(sc, Filtered(two(x), g), w, VAL_EPISODES, VAL_SEED)
        print(f"  gain {g}: validation {val:.2f}", flush=True)
        if best is None or val < best[0]:
            best = (val, g, x)
    _, g, x = best
    record("rule-filter", sc, Filtered(two(x), g), gain=g, rule=[round(v, 3) for v in x], simulations_100ep=n_sim,
           seconds=round(time.time() - t0, 1))

    if K <= 2:
        gm = GridModel(clean, n=args.grid, n_paths=args.paths)
        Wf, total = gm.solve_finite()
        record("dp-finite", clean, DPPolicy(gm, Wf), in_model_cost_rate=gm.cost_rate(total))

    ex = evals["rule-exact"]["cost_rate"]
    for m, df in evals.items():
        out["policies"][m]["gap_to_rule_exact_pct"] = float(100 * (df["cost_rate"] - ex).mean() / ex.mean())
    Path(f"results/noisy_{sc.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
