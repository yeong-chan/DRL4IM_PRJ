"""E16: how many simulated environment steps does each kind of policy cost to obtain?

Run from the project root:  python -m scripts.acquisition_cost
Uses only what earlier runs saved:
  rules   candidates in results/heuristic_grid_<scenario>.csv and n_simulations in
          results/heuristic_cd_*_f0_<scenario>.json, each simulation being 100 episodes
  DDQN    training steps plus validation episodes (results/ddqn-v2_<scenario>_s*/config.json, val_log.csv)
and, for the refined DDQN, the first validation check at which it was within 0.5% of the
reference rule on the same validation episodes (checks only exist for the second half of training).
Writes results/acquisition_cost.csv.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from policies.tuning import best_heuristic


def main():
    rows = []
    for name in ("cpp_A", "cpp_B", "gp_K2", "gp_K4", "gp_K6s"):
        sc = SCENARIOS[name]
        ep_steps = sc.n_steps
        grid = pd.read_csv(f"results/heuristic_grid_{name}.csv")
        cd = [json.loads(Path(f).read_text())["n_simulations"] for f in glob.glob(f"results/heuristic_cd_*_f0_{name}.json")]
        rule_steps = (len(grid) + sum(cd)) * 100 * ep_steps
        _, heur = best_heuristic(sc, (sc.c_D, 1.0, 0.0, 0.0))
        heur_val = evaluate(sc, heur, n_episodes=100, seed=5_000)["cost_rate"].mean()

        runs = sorted(glob.glob(f"results/ddqn-v2_{name}_s*"))
        train, val, reach = [], [], []
        for r in runs:
            cfg = json.loads((Path(r) / "config.json").read_text())["cfg"]
            log = pd.read_csv(Path(r) / "val_log.csv")
            train.append(cfg["total_steps"])
            val.append(len(log) * cfg["eval_episodes"] * ep_steps)
            ok = log[log["val_objective"] <= heur_val * 1.005]
            reach.append(int(ok["step"].iloc[0]) if len(ok) else np.nan)
        rows.append({
            "scenario": name, "K": sc.K, "actions": 2 ** sc.K,
            "rule_candidates": len(grid) + sum(cd), "rule_steps": rule_steps,
            "ddqn_train_steps": int(np.mean(train)), "ddqn_validation_steps": int(np.mean(val)),
            "ddqn_total_steps_one_seed": int(np.mean(train) + np.mean(val)), "ddqn_seeds": len(runs),
            "ddqn_first_check_within_0.5pct": np.nanmedian(reach) if not np.all(np.isnan(reach)) else np.nan,
            "ddqn_seeds_reaching": int(np.sum(~np.isnan(reach))),
            "rule_validation_cost_rate": heur_val,
        })
    df = pd.DataFrame(rows)
    df["ddqn_over_rule"] = df["ddqn_total_steps_one_seed"] / df["rule_steps"]
    df.to_csv("results/acquisition_cost.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:,.3f}" if abs(x) < 100 else f"{x:,.0f}"))


if __name__ == "__main__":
    main()
