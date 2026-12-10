"""E33: does a threshold for the last peak interval close the gap of the calendar rule when a replacement takes time?

E32 found that most of what the best calendar rule (rule-phase3) loses to the optimum in gp_K2s_cal4_rt2/rt4 is at
the last peak inspection: the rule replaces there, the optimum waits one inspection so that the stop falls in the
cheap off-peak interval. rule-phase4 is rule-phase3 with a fourth group of thresholds for that position.

Tuning: coordinate descent on the same grid, tuning episodes and weights as scripts/headroom.py, starting from the
tuned rule-phase3 (its peak thresholds copied to the new group), then the same finer refinement.

Run from the project root (after scripts.headroom for the scenario):
  python -m scripts.phase_rule --scenario gp_K2s_cal4_rt2
Writes results/rule-phase4_<scenario>_s0/eval.csv and results/phase4_<scenario>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from policies.tuning import GRID, descend, objective, phased


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--tune-episodes", type=int, default=300)
    p.add_argument("--tune-seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    sc = SCENARIOS[args.scenario]
    K, L = sc.K, len(sc.c_D_profile)
    w = (sc.c_D, 1.0, 0.0, 0.0)                     # as in scripts/headroom.py
    old = json.loads(Path(f"results/headroom_{sc.name}.json").read_text())["policies"]
    p3 = old["rule-phase3"]
    groups3 = list(p3["groups"])
    x3 = np.array(json.loads(p3["rule"]), float).reshape(max(groups3) + 1, 2, K)
    peak = [int(m > 1.0) for m in sc.c_D_profile]
    last_peak = max(i for i in range(L) if peak[i])
    groups = [3 if i == last_peak else g for i, g in enumerate(groups3)]
    x0 = np.concatenate([x3, x3[1:2]]).ravel().tolist()      # the new group starts at the peak thresholds
    G = max(groups) + 1
    build = lambda x: phased(x, K, groups)

    def valid(x):
        t = np.asarray(x).reshape(G, 2, K)
        return bool((t[:, 0] <= t[:, 1]).all())

    t0 = time.time()
    score = lambda x: objective(sc, build(x), w, args.tune_episodes, args.tune_seed)
    start = score(x0)
    x, best, n = descend(score, x0, [GRID] * (2 * K * G), valid)
    fine = [[round(v + d, 3) for d in (-0.05, -0.025, 0.025, 0.05) if 0.05 <= v + d <= 1.0] for v in x]
    x, best, n2 = descend(score, x, fine, valid, sweeps=2)
    seconds = time.time() - t0

    df = evaluate(sc, build(x), args.episodes)
    d = Path("results") / f"rule-phase4_{sc.name}_s0"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "eval.csv", index=False)
    out = {"scenario": sc.name, "groups": groups, "rule": str([round(v, 3) for v in x]),
           "start_rule": str([round(v, 3) for v in x0]), "tuning_score_start": start, "tuning_score": best,
           "cost_rate": float(df["cost_rate"].mean()), "failures": float(df["n_system_failures"].mean()),
           "replacements": float(df["n_replacements"].mean()),
           "simulations_100ep": (n + n2) * args.tune_episodes // 100, "seconds": round(seconds, 1)}
    for ref in ("dp-finite", "rule-phase3"):
        r = pd.read_csv(f"results/{ref}_{sc.name}_s0/eval.csv")["cost_rate"].to_numpy()
        diff = df["cost_rate"].to_numpy() - r
        out[f"gap_vs_{ref}_pct"] = float(100 * diff.mean() / r.mean())
        out[f"gap_vs_{ref}_se_pct"] = float(100 * diff.std(ddof=1) / np.sqrt(len(diff)) / r.mean())
    Path(f"results/phase4_{sc.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
