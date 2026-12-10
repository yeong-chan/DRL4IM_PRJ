"""E21: does the discretisation step of the gamma process (eta = 0.1) matter?

Run from the project root:  python -m scripts.eta_check --base gp_K2 gp_K2s gp_K4

No retraining and no retuning. The rule tuned on <base> (results/headroom_<base>.json, "rule-blind") and each refined DDQN
trained on <base> (results/ddqn-v2_<base>_s*) are scored on the same test episodes of <base>_eta05 (step 0.05) and
<base>_eta02 (step 0.02), and compared with their saved result at step 0.1. Two questions:
  1. Does the cost rate of the SAME policy move?  (the simulator's answer to "is 0.1 fine enough")
  2. Does the gap between DDQN and the rule move?  (the headline of the project)
Writes results/eta_check.csv and results/<method>-eta_<scenario>_s<seed>/eval.csv.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from scripts.extract_rules import rule_from_record
from scripts.train_dqn import load_agent

STEPS = {"": 0.1, "_eta05": 0.05, "_eta02": 0.02}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", nargs="+", default=["gp_K2", "gp_K2s", "gp_K4"])
    p.add_argument("--rl", default="ddqn-v2")
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    rows = []
    for b in args.base:
        base = SCENARIOS[b]
        rec = json.loads(Path(f"results/headroom_{b}.json").read_text())["policies"]["rule-blind"]
        pols = {("rule", 0): rule_from_record(base, rec)}
        for run in sorted(glob.glob(f"results/{args.rl}_{b}_s*")):
            pols[(args.rl, int(run.rsplit("_s", 1)[1]))] = load_agent(run)
        for suffix, eta in STEPS.items():
            sc = SCENARIOS[b + suffix]
            for (method, seed), pol in pols.items():
                if suffix:
                    df = evaluate(sc, pol, args.episodes)
                    d = Path("results") / f"{method}-eta_{sc.name}_s{seed}"
                    d.mkdir(parents=True, exist_ok=True)
                    df.to_csv(d / "eval.csv", index=False)
                else:
                    df = pd.read_csv(f"results/{'rule-blind' if method == 'rule' else method}_{b}_s{seed}/eval.csv")
                rows.append({"base": b, "eta": eta, "method": method, "seed": seed, "cost_rate": df["cost_rate"].mean(),
                             "failures": df["n_system_failures"].mean(), "replacements": df["n_replacements"].mean()})
            print(f"{b} eta {eta}: done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv("results/eta_check.csv", index=False)
    g = t.groupby(["base", "eta", "method"])["cost_rate"].mean().unstack("method")
    g["ddqn_minus_rule_%"] = 100 * (g[args.rl] - g["rule"]) / g["rule"]
    for m in ("rule", args.rl):
        first = g[m].groupby("base").transform(lambda c: c[c.index.get_level_values("eta") == 0.1].iloc[0])
        g[f"{m}_change_vs_0.1_%"] = 100 * (g[m] - first) / first
    pd.set_option("display.width", 200)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
