"""Tune per-component thresholds by coordinate descent, for a given objective weight.

Starts from the best shared-threshold rule in the saved grid (run tune_heuristics first).
Run from the project root:
  python -m scripts.tune_heuristics_cd --scenario gp_K4 [--fail-penalty 150]
Writes results/heuristic_cd_<family>_f<penalty>_<scenario>.{csv,json}.
"""
import argparse
import json
from pathlib import Path

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from policies.threshold import Opportunistic, SingleThreshold
from policies.tuning import best_weighted, coordinate_descent, load_grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="gp_K4", choices=SCENARIOS)
    p.add_argument("--fail-penalty", type=float, default=0.0)
    p.add_argument("--tune-episodes", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=1000)
    args = p.parse_args()

    sc, K = SCENARIOS[args.scenario], SCENARIOS[args.scenario].K
    w = (sc.c_D, 1.0, args.fail_penalty, 0.0)
    grid = load_grid(f"results/heuristic_grid_{sc.name}.csv")
    for family in ("single", "opportunistic"):
        start = best_weighted(grid[grid.family == family], w)["params"]
        if family == "single":
            x0 = list(start) if len(start) == K else [start[0]] * K
        else:
            x0 = [start[0]] * K + [start[1]] * K
        x, tuned, n_sim = coordinate_descent(sc, family, x0, w, n_episodes=args.tune_episodes)
        policy = SingleThreshold(x) if family == "single" else Opportunistic(x[:K], x[K:])
        df = evaluate(sc, policy, n_episodes=args.eval_episodes)
        m = df.mean()
        objective = m.cost_rate + args.fail_penalty * m.n_system_failures / sc.H
        stem = Path("results") / f"heuristic_cd_{family}_f{args.fail_penalty:g}_{sc.name}"
        df.to_csv(stem.with_suffix(".csv"), index=False)
        stem.with_suffix(".json").write_text(json.dumps(
            {"scenario": sc.name, "family": family, "fail_penalty": args.fail_penalty, "params": x,
             "n_simulations": n_sim, "test_cost_rate": m.cost_rate, "test_failures": m.n_system_failures,
             "test_objective": objective}, indent=1))
        print(f"{sc.name} f={args.fail_penalty:g} {family:13s} x={x}  sims={n_sim}  "
              f"test: cost rate {m.cost_rate:.3f}, failures {m.n_system_failures:.1f}, objective {objective:.3f}")


if __name__ == "__main__":
    main()
