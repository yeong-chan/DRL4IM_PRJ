"""Gaps between methods on the common test episodes, with the project's decision rule.

Run from the project root:  python -m scripts.analyze_gap --scenario gp_K2_cap1 gp_K2s_cal4 ...
Reads results/<method>_<scenario>_s<seed>/eval.csv. Methods:
  dp-finite                        exact optimum of the reported metric (two components only)
  dp-stationary                    best policy that ignores how much of the episode is left (two components only)
  rule-blind                       tuned threshold rule that uses only the degradation levels
  rule-advance, rule-phase2/3      rules given the same extra structure or information as the agent (scripts/headroom.py)
  ddqn-v2                          refined DDQN, one folder per training seed
Every policy was scored on the same 1000 test episodes, so differences are paired.
A learned policy is called different from a rule only if the gap is at least 1% and has
the same sign for every training seed. Writes results/gap_table.csv.
"""
import argparse
import glob
import re

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS

RULES = ["rule-blind", "rule-advance", "rule-phase2", "rule-phase3"]


def load(method, scenario):
    out = {}
    for f in glob.glob(f"results/{method}_{scenario}_s*/eval.csv"):
        seed = int(re.search(r"_s(\d+)[\\/]eval\.csv$", f).group(1))
        out[seed] = pd.read_csv(f)["cost_rate"].to_numpy()
    return out


def pct(a, b):
    return 100 * (a.mean() - b.mean()) / b.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", nargs="+", required=True, choices=SCENARIOS)
    p.add_argument("--rl", default="ddqn-v2")
    p.add_argument("--out", default="results/gap_table.csv")
    args = p.parse_args()

    rows = []
    for sc in args.scenario:
        opt, stat = load("dp-finite", sc).get(0), load("dp-stationary", sc).get(0)
        rules = {m: load(m, sc)[0] for m in RULES if load(m, sc)}
        rl = load(args.rl, sc)
        if not rules:
            print(f"{sc}: no tuned rule yet")
            continue
        best_rule = min(rules, key=lambda m: rules[m].mean())
        row = {"scenario": sc, "optimum": opt.mean() if opt is not None else np.nan,
               "stationary": stat.mean() if stat is not None else np.nan,
               "stationary_vs_opt_pct": pct(stat, opt) if stat is not None else np.nan}
        for m, c in rules.items():
            row[m] = c.mean()
            if opt is not None:
                row[f"{m}_vs_opt_pct"] = pct(c, opt)
        row["best_rule"] = best_rule
        if rl:
            seeds = sorted(rl)
            means = np.array([rl[s].mean() for s in seeds])
            gaps = np.array([pct(rl[s], rules[best_rule]) for s in seeds])        # per seed, against the best rule
            blind = np.array([pct(rl[s], rules["rule-blind"]) for s in seeds])
            row.update({
                "rl_seeds": len(seeds), "rl_mean": means.mean(), "rl_sd_seeds": means.std(ddof=1) if len(seeds) > 1 else np.nan,
                "rl_vs_best_rule_pct": gaps.mean(), "rl_vs_best_rule_min": gaps.min(), "rl_vs_best_rule_max": gaps.max(),
                "rl_vs_blind_rule_pct": blind.mean(), "rl_vs_blind_rule_min": blind.min(), "rl_vs_blind_rule_max": blind.max(),
                "rl_differs_from_best_rule": bool(abs(gaps.mean()) >= 1.0 and (np.sign(gaps) == np.sign(gaps[0])).all()),
                "rl_differs_from_blind_rule": bool(abs(blind.mean()) >= 1.0 and (np.sign(blind) == np.sign(blind[0])).all()),
            })
            if opt is not None:
                o = np.array([pct(rl[s], opt) for s in seeds])
                row.update({"rl_vs_opt_pct": o.mean(), "rl_vs_opt_min": o.min(), "rl_vs_opt_max": o.max()})
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    for _, r in df.iterrows():
        has_opt = not np.isnan(r["optimum"])
        print(f"\n== {r['scenario']}")
        if has_opt:
            print(f"   optimum (DP)        {r['optimum']:.4f}")
            print(f"   stationary optimum  {r['stationary']:.4f}  ({r['stationary_vs_opt_pct']:+.2f}% vs optimum)")
        for m in RULES:
            if m in r and not pd.isna(r[m]):
                extra = f"  ({r[m + '_vs_opt_pct']:+.2f}% vs optimum)" if has_opt else ""
                print(f"   {m:19s} {r[m]:.4f}{extra}")
        if "rl_mean" in r and not pd.isna(r["rl_mean"]):
            line = f"   {args.rl:19s} {r['rl_mean']:.4f} ± {r['rl_sd_seeds']:.4f} ({int(r['rl_seeds'])} seeds)"
            if has_opt:
                line += f"  ({r['rl_vs_opt_pct']:+.2f}% vs optimum, seeds {r['rl_vs_opt_min']:+.2f} to {r['rl_vs_opt_max']:+.2f})"
            print(line)
            verdict = lambda flag: "different" if flag else "parity"
            print(f"   RL vs blind rule: {r['rl_vs_blind_rule_pct']:+.2f}% (seeds {r['rl_vs_blind_rule_min']:+.2f} to "
                  f"{r['rl_vs_blind_rule_max']:+.2f}) -> {verdict(r['rl_differs_from_blind_rule'])}")
            if r["best_rule"] != "rule-blind":
                print(f"   RL vs best rule ({r['best_rule']}): {r['rl_vs_best_rule_pct']:+.2f}% (seeds {r['rl_vs_best_rule_min']:+.2f} "
                      f"to {r['rl_vs_best_rule_max']:+.2f}) -> {verdict(r['rl_differs_from_best_rule'])}")


if __name__ == "__main__":
    main()
