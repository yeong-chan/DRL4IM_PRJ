"""E22: gaps between rules and agents under a noisy inspection, with the project's decision rule.

Run from the project root:  python -m scripts.analyze_noisy --base gp_K2 gp_K4 --noise 5 10 20
Reads results/<method>_<scenario>_s<seed>/eval.csv for scenario <base>_n<p> (rules and agents that see one reading) and
<base>_n<p>h3 (agents that see the last three readings; the rules are those of <base>_n<p>).
  price of the noise     rule-raw vs rule-exact        (what the noise costs a rule on a single reading)
  smoothing              rule-filter vs rule-raw       (what the same rule gains from a filtered reading)
  agent, one reading     ddqn-v2 vs rule-raw           (same information)
  agent, three readings  ddqn-v2 (h3) vs rule-filter   (the fair comparison: both use the history)
  history for the agent  ddqn-v2 (h3) vs ddqn-v2 (one reading)
"Different" = gap of at least 1% with the same sign in every training seed (the decision rule of the log), else parity.
Writes results/noisy_gap_table.csv.
"""
import argparse

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from scripts.analyze_gap import load, pct


def verdict(gaps):
    return bool(abs(np.mean(gaps)) >= 1.0 and (np.sign(gaps) == np.sign(gaps[0])).all())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", nargs="+", default=["gp_K2", "gp_K4"])
    p.add_argument("--noise", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--rl", default="ddqn-v2")
    args = p.parse_args()

    rows = []
    for b in args.base:
        for n in args.noise:
            sc, sc3 = f"{b}_n{n}", f"{b}_n{n}h3"
            rule = {m: load(m, sc).get(0) for m in ("rule-exact", "rule-raw", "rule-filter", "dp-finite")}
            if rule["rule-raw"] is None:
                print(f"{sc}: no tuned rules yet")
                continue
            r1, r3 = load(args.rl, sc), load(args.rl, sc3)
            row = {"scenario": sc, **{m: c.mean() for m, c in rule.items() if c is not None}}
            row["price_of_noise_pct"] = pct(rule["rule-raw"], rule["rule-exact"])
            if rule["rule-filter"] is not None:
                row["filter_vs_raw_pct"] = pct(rule["rule-filter"], rule["rule-raw"])
            for name, rl, ref in (("agent1_vs_raw", r1, rule["rule-raw"]), ("agent3_vs_filter", r3, rule["rule-filter"])):
                if rl and ref is not None:
                    g = np.array([pct(rl[s], ref) for s in sorted(rl)])
                    row.update({f"{name}_pct": g.mean(), f"{name}_min": g.min(), f"{name}_max": g.max(),
                                f"{name}_different": verdict(g), f"{name}_seeds": len(g)})
            if r1 and r3:
                seeds = sorted(set(r1) & set(r3))
                g = np.array([pct(r3[s], r1[s]) for s in seeds])   # same training seed number, same test episodes
                row.update({"agent3_vs_agent1_pct": g.mean(), "agent3_vs_agent1_different": verdict(g)})
            if rule["dp-finite"] is not None:
                row["exact_rule_vs_dp_pct"] = pct(rule["rule-exact"], rule["dp-finite"])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/noisy_gap_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
