"""E10: near-exact benchmark for two-component scenarios by dynamic programming.

Run from the project root, e.g.:
  python -m scripts.dp_benchmark --scenario cpp_A cpp_B gp_K2 --grid 20 40 60 --save-grid 40

For every scenario and grid size it solves three versions of the problem,
  finite      total cost over the episode (the reported metric), policy depends on the step
  discounted  gamma = 0.99, the problem the RL agents solve
  average     long-run cost per inspection
and scores the resulting policies in the simulator on the usual test episodes, next to
the reference threshold rule, "replace failed" and the saved refined-DDQN runs.

Writes results/dp_benchmark.csv (one row per scenario, grid and policy) and, for
--save-grid, results/dp-<objective>_<scenario>_s0/eval.csv and results/dp_policy_<scenario>.csv.
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.metrics import evaluate
from policies.fixed import ReplaceFailed
from policies.tuning import best_heuristic


def paired(a: pd.Series, b: pd.Series):
    """Mean and standard error of a - b over the same test episodes."""
    d = a.to_numpy() - b.to_numpy()
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", nargs="+", default=["cpp_A", "cpp_B", "gp_K2"], choices=SCENARIOS)
    p.add_argument("--grid", nargs="+", type=int, default=[20, 40, 60])
    p.add_argument("--paths", type=int, default=20_000)
    p.add_argument("--path-seed", type=int, default=123)
    p.add_argument("--save-grid", type=int, default=40, help="grid size whose per-episode results and policy are saved")
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    rows = []
    for name in args.scenario:
        sc = SCENARIOS[name]
        w = (sc.c_D, 1.0, 0.0, 0.0)
        heur_name, heur = best_heuristic(sc, w)
        ref = {"threshold rule": evaluate(sc, heur, args.episodes)["cost_rate"],
               "replace failed": evaluate(sc, ReplaceFailed(), args.episodes)["cost_rate"]}
        ddqn = [pd.read_csv(f)["cost_rate"] for f in sorted(glob.glob(f"results/ddqn-v2_{name}_s*/eval.csv"))]
        print(f"\n== {name} | reference rule: {heur_name}")
        for k, v in ref.items():
            rows.append({"scenario": name, "grid": 0, "paths": 0, "policy": k, "sim_cost_rate": v.mean(),
                         "sim_se": v.std(ddof=1) / np.sqrt(len(v)), "detail": heur_name if k == "threshold rule" else ""})
            print(f"  {k:16s} {v.mean():.4f}")
        if ddqn:
            seed_means = [x.mean() for x in ddqn]
            rows.append({"scenario": name, "grid": 0, "paths": 0, "policy": "refined DDQN (seed mean)",
                         "sim_cost_rate": float(np.mean(seed_means)), "sim_sd_seeds": float(np.std(seed_means, ddof=1)),
                         "detail": f"{len(ddqn)} seeds"})
            print(f"  refined DDQN     {np.mean(seed_means):.4f} (SD over {len(ddqn)} seeds {np.std(seed_means, ddof=1):.4f})")

        for n in args.grid:
            t0 = time.time()
            g = GridModel(sc, n=n, n_paths=args.paths, seed=args.path_seed)
            t_model = time.time() - t0
            Wf, total = g.solve_finite()
            Wd = g.solve_discounted(0.99)
            Wa, gain = g.solve_average()
            in_model = {"finite": g.cost_rate(total), "discounted": np.nan, "average": (sc.c_I + gain) / sc.tau}
            pols = {"finite": DPPolicy(g, Wf), "discounted": DPPolicy(g, Wd), "average": DPPolicy(g, Wa)}
            # how often do the stationary policies choose the same action at the grid nodes?
            act = {k: (g.repl_cost[None, :] + W[g.post]).argmin(axis=1) for k, W in (("discounted", Wd), ("average", Wa))}
            agree = float((act["discounted"] == act["average"]).mean())
            for obj, pol in pols.items():
                df = evaluate(sc, pol, args.episodes)
                c = df["cost_rate"]
                d_h, se_h = paired(c, ref["threshold rule"])
                row = {"scenario": name, "grid": n, "paths": args.paths, "policy": f"DP {obj}", "sim_cost_rate": c.mean(),
                       "sim_se": c.std(ddof=1) / np.sqrt(len(c)), "in_model_cost_rate": in_model[obj],
                       "minus_rule": d_h, "minus_rule_se": se_h, "minus_rule_pct": 100 * d_h / ref["threshold rule"].mean()}
                if ddqn:
                    row["minus_ddqn_mean"] = c.mean() - float(np.mean([x.mean() for x in ddqn]))
                rows.append(row)
                print(f"  DP {obj:10s} n={n:3d}: simulated {c.mean():.4f} | in-model {in_model[obj]:.4f} | "
                      f"minus rule {d_h:+.4f} ± {se_h:.4f} ({100 * d_h / ref['threshold rule'].mean():+.2f}%)")
                if n == args.save_grid:
                    out = Path("results") / f"dp-{obj}_{name}_s0"
                    out.mkdir(parents=True, exist_ok=True)
                    df.to_csv(out / "eval.csv", index=False)
            print(f"     model {t_model:.0f}s, total {time.time() - t0:.0f}s | discounted and average policies agree on "
                  f"{100 * agree:.1f}% of {g.S} states")
            if n == args.save_grid:  # action of the discounted policy at every grid node, for policy maps
                ok = ~g.down
                pd.DataFrame({**{f"ratio_{i + 1}": g.nodes[ok, i] / n for i in range(g.K)},
                              "action_discounted": act["discounted"][ok], "action_average": act["average"][ok],
                              "action_finite_first_step": (g.repl_cost[None, :] + Wf[0][g.post]).argmin(axis=1)[ok]}
                             ).to_csv(f"results/dp_policy_{name}.csv", index=False)

    out = Path("results/dp_benchmark.csv")
    new = pd.DataFrame(rows)
    if out.exists():  # keep rows of scenarios that were not rerun
        old = pd.read_csv(out)
        new = pd.concat([old[~old["scenario"].isin(args.scenario)], new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
