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
the same sign for every training seed (the project's decision rule, fixed before the runs).
Added on 2026-12-10 as secondary measures: the 90% t-interval of the gap over seeds with a verdict at
a margin of +-1% (equivalent / different / inconclusive), and the tail of the episode cost rates
(95th and 99th percentile, mean of the worst 5%). Writes results/gap_table.csv.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS

RULES = ["rule-blind", "rule-advance", "rule-phase2", "rule-phase3"]


def load(method, scenario):
    """Per-seed test cost rates of results/<method>_<scenario>_s<seed>/. The folder name must match exactly:
    the glob alone also picks up e.g. gp_K4_shared50 for gp_K4 (fixed 2026-12-10)."""
    out = {}
    for f in glob.glob(f"results/{method}_{scenario}_s*/eval.csv"):
        m = re.fullmatch(rf"{re.escape(method)}_{re.escape(scenario)}_s(\d+)", Path(f).parent.name)
        if m:
            out[int(m[1])] = pd.read_csv(f)["cost_rate"].to_numpy()
    return out


T90 = {2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}   # t quantile 0.95, by df
MARGIN = 1.0   # percent


def interval(gaps):
    """90% t-interval of the mean gap over training seeds, and the verdict it gives at a margin of +-1%:
    equivalent (interval inside +-1%, the two one-sided tests at 5%), different (interval entirely beyond +-1%),
    otherwise inconclusive. Secondary to the project's decision rule; see the module docstring."""
    m, n = gaps.mean(), len(gaps)
    if n < 3:
        return m, np.nan, np.nan, "too few seeds"
    h = T90[n - 1] * gaps.std(ddof=1) / np.sqrt(n)
    lo, hi = m - h, m + h
    verdict = "equivalent" if -MARGIN < lo and hi < MARGIN else ("different" if lo >= MARGIN or hi <= -MARGIN else "inconclusive")
    return m, lo, hi, verdict


def tail(c):
    """Tail of the episode cost rates: 95th and 99th percentile and the mean of the worst 5%."""
    q95 = np.quantile(c, 0.95)
    return np.quantile(c, 0.95), np.quantile(c, 0.99), c[c >= q95].mean()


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
            _, lo, hi, verdict = interval(gaps)
            row.update({"rl_vs_best_rule_ci90_lo": lo, "rl_vs_best_rule_ci90_hi": hi, "rl_vs_best_rule_equivalence": verdict})
            # tails: each seed's tail against the best rule's tail, then the mean over seeds
            rt = np.array(tail(rules[best_rule]))
            st = np.array([tail(rl[s]) for s in seeds])
            for i, name in enumerate(("p95", "p99", "worst5")):
                row[f"best_rule_{name}"] = rt[i]
                row[f"rl_{name}"] = st[:, i].mean()
                row[f"rl_vs_best_rule_{name}_pct"] = float(np.mean(100 * (st[:, i] - rt[i]) / rt[i]))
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
            print(f"   90% interval vs best rule: {r['rl_vs_best_rule_ci90_lo']:+.2f}% to {r['rl_vs_best_rule_ci90_hi']:+.2f}% "
                  f"-> {r['rl_vs_best_rule_equivalence']} at +-1%; tail vs best rule: p95 {r['rl_vs_best_rule_p95_pct']:+.2f}%, "
                  f"p99 {r['rl_vs_best_rule_p99_pct']:+.2f}%, worst 5% {r['rl_vs_best_rule_worst5_pct']:+.2f}%")
            print(f"   RL vs blind rule: {r['rl_vs_blind_rule_pct']:+.2f}% (seeds {r['rl_vs_blind_rule_min']:+.2f} to "
                  f"{r['rl_vs_blind_rule_max']:+.2f}) -> {verdict(r['rl_differs_from_blind_rule'])}")
            if r["best_rule"] != "rule-blind":
                print(f"   RL vs best rule ({r['best_rule']}): {r['rl_vs_best_rule_pct']:+.2f}% (seeds {r['rl_vs_best_rule_min']:+.2f} "
                      f"to {r['rl_vs_best_rule_max']:+.2f}) -> {verdict(r['rl_differs_from_best_rule'])}")


if __name__ == "__main__":
    main()
