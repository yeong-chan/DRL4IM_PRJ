"""E12: how much does a policy lose when the machine degrades differently from the model it was obtained on?

Run from the project root:  python -m scripts.eval_cross --base gp_K6s
Needs, for the base scenario and every <base>_<perturbation> of cbm/variants.py,
  python -m scripts.headroom --scenario <name> --tune-episodes 200
(the rule tuned on each scenario) and the refined DDQN runs of the base scenario.

Nothing is retrained or retuned here. On the test episodes of every perturbed scenario it scores
  rule (base)   the rule tuned on the base scenario
  ddqn-v2       each network trained on the base scenario
and compares them with the rule tuned on the perturbed scenario itself ("oracle rule").
Regret = cost rate of the transferred policy - cost rate of the oracle rule, paired on the test episodes.

Writes results/cross_<base>.csv (one row per perturbation and policy) and
results/cross-<method>_<perturbed scenario>_s<seed>/eval.csv.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from cbm.variants import PERTURBATIONS
from scripts.extract_rules import rule_from_record
from scripts.train_dqn import load_agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, choices=["gp_K4", "gp_K6s"])
    p.add_argument("--rl", default="ddqn-v2")
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    base = SCENARIOS[args.base]
    rec = json.loads(Path(f"results/headroom_{base.name}.json").read_text())["policies"]["rule-blind"]
    policies = {("rule", 0): rule_from_record(base, rec)}
    for run in sorted(glob.glob(f"results/{args.rl}_{base.name}_s*")):
        if not re.fullmatch(rf"{re.escape(args.rl)}_{re.escape(base.name)}_s\d+", Path(run).name):
            continue   # e.g. a run of gp_K4_shared50 when the base is gp_K4
        policies[(args.rl, int(run.rsplit("_s", 1)[1]))] = load_agent(run)
    print(f"base {base.name}: rule {rec['rule']}, {len(policies) - 1} {args.rl} runs")

    rows = []
    for pert in ["", *PERTURBATIONS]:
        sc = SCENARIOS[f"{base.name}_{pert}"] if pert else base
        oracle_path = Path(f"results/rule-blind_{sc.name}_s0/eval.csv")
        if not oracle_path.exists():
            print(f"{sc.name}: no tuned rule yet, skipped")
            continue
        oracle = pd.read_csv(oracle_path)["cost_rate"].to_numpy()
        for (method, seed), pol in policies.items():
            if pert:
                df = evaluate(sc, pol, args.episodes)
                d = Path("results") / f"cross-{method}_{sc.name}_s{seed}"
                d.mkdir(parents=True, exist_ok=True)
                df.to_csv(d / "eval.csv", index=False)
            else:   # on the base scenario itself the saved evaluations are used
                name = "rule-blind" if method == "rule" else method
                df = pd.read_csv(f"results/{name}_{sc.name}_s{seed}/eval.csv")
            c = df["cost_rate"].to_numpy()
            rows.append({"perturbation": pert or "none", "method": method, "seed": seed, "cost_rate": c.mean(),
                         "oracle_rule": oracle.mean(), "regret": (c - oracle).mean(),
                         "regret_se": (c - oracle).std(ddof=1) / np.sqrt(len(c)),
                         "regret_pct": 100 * (c - oracle).mean() / oracle.mean(),
                         "failures": df["n_system_failures"].mean(), "replacements": df["n_replacements"].mean()})
        sub = pd.DataFrame([r for r in rows if r["perturbation"] == (pert or "none")])
        rl = sub[sub["method"] == args.rl]["regret_pct"]
        print(f"{pert or 'none':10s} oracle {oracle.mean():7.4f} | rule (base) {sub[sub['method'] == 'rule']['regret_pct'].iloc[0]:+6.2f}% | "
              f"{args.rl} {rl.mean():+6.2f}% (seeds {rl.min():+.2f} to {rl.max():+.2f})", flush=True)
    pd.DataFrame(rows).to_csv(f"results/cross_{base.name}.csv", index=False)


if __name__ == "__main__":
    main()
