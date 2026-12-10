"""E19: is "parity" really equivalence, and does it hold in the tail?  No new simulation.

Reads the per-episode test results (results/<method>_<scenario>_s<seed>/eval.csv). Every method was tested on the same
episodes (episode i uses seed 10000 + i), so DDQN and a reference can be compared episode by episode.

For every scenario that has trained agents (default method ddqn-v2, seeds 0-4) and a reference policy
(dp-finite, rule-blind, rule-phase2, rule-phase3, rule-advance; seed 0):

  gap_s     mean over episodes of (DDQN seed s - reference) / mean reference cost rate, in per cent, one number per seed
  TOST      two one-sided t-tests on the seed means against +-margin (replication unit = training seed, n = 5);
            equivalent if both p < 0.05, i.e. the 90% confidence interval of the mean gap lies inside +-margin
  decision  the rule of scripts/analyze_gap.py: "different" = mean gap >= 1% in absolute value and the same sign in every seed, else "parity"
            (best_rule marks the tuned rule with the lowest cost: the one the agent is judged against)
  tail      95th percentile, 99th percentile and mean of the worst 5% (CVaR 95) of the per-episode cost rate, DDQN
            (all seeds pooled) minus reference, in per cent of the reference value; also mean system failures per episode

With 5 seeds the TOST has little power: a margin below roughly 3 SD of the seed gaps cannot be shown. The script prints
the smallest margin that would have been shown (half-width of the 90% interval), so a failed TOST is read correctly.

Run from the project root:
  python -m scripts.equivalence --method ddqn-v2 --margins 0.5 1.0
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path("results")
REFS = ("dp-finite", "rule-blind", "rule-phase2", "rule-phase3", "rule-advance")   # rule-blind is the best calendar-blind rule (two-level or single)


def load(method, scenario):
    runs = {}
    for d in RESULTS.glob(f"{method}_{scenario}_s*"):
        m = re.fullmatch(rf"{re.escape(method)}_{re.escape(scenario)}_s(\d+)", d.name)
        if m and (d / "eval.csv").exists():
            runs[int(m.group(1))] = pd.read_csv(d / "eval.csv")
    return runs


def tost(gaps, margin, alpha=0.05):
    """Two one-sided t-tests that the mean of `gaps` lies inside (-margin, +margin). Returns (p, 90% half-width)."""
    g = np.asarray(gaps, float)
    n = len(g)
    se = g.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return (0.0 if abs(g.mean()) < margin else 1.0), 0.0
    p_lo = 1 - stats.t.cdf((g.mean() + margin) / se, n - 1)     # H0: mean <= -margin
    p_hi = stats.t.cdf((g.mean() - margin) / se, n - 1)         # H0: mean >= +margin
    return float(max(p_lo, p_hi)), float(stats.t.ppf(1 - alpha, n - 1) * se)


def cvar(x, q=0.95):
    x = np.sort(np.asarray(x))
    k = int(np.ceil(round((1 - q) * len(x), 9)))
    return x[-k:].mean()


def compare(scenario, method, ref, margins):
    runs = load(method, scenario)
    ref_runs = load(ref, scenario)
    if not runs or 0 not in ref_runs:
        return None
    r = ref_runs[0]
    ref_mean = r["cost_rate"].mean()
    gaps = []
    for s, df in sorted(runs.items()):
        n = min(len(df), len(r))
        gaps.append(100 * (df["cost_rate"].values[:n] - r["cost_rate"].values[:n]).mean() / ref_mean)
    gaps = np.array(gaps)
    pooled = pd.concat(runs.values())
    row = {"scenario": scenario, "reference": ref, "seeds": len(gaps), "gap_mean_%": gaps.mean(),
           "gap_sd_%": gaps.std(ddof=1) if len(gaps) > 1 else np.nan, "gap_min_%": gaps.min(), "gap_max_%": gaps.max(),
           # the rule of scripts/analyze_gap.py: mean gap of at least 1% and the same sign in every seed
           "different(mean>=1%, all seeds same sign)": bool(abs(gaps.mean()) >= 1.0 and (np.sign(gaps) == np.sign(gaps[0])).all()),
           "ref_cost_rate": ref_mean}
    for m in margins:
        p, half = tost(gaps, m) if len(gaps) > 1 else (np.nan, np.nan)
        row[f"TOST_p(+-{m:g}%)"] = p
    row["shown_margin_%"] = tost(gaps, margins[0])[1] + abs(gaps.mean()) if len(gaps) > 1 else np.nan
    for name, f in (("p95", lambda x: np.percentile(x, 95)), ("p99", lambda x: np.percentile(x, 99)), ("cvar95", cvar)):
        row[f"tail_{name}_%"] = 100 * (f(pooled["cost_rate"].values) - f(r["cost_rate"].values)) / f(r["cost_rate"].values)
    row["failures_ddqn"] = pooled["n_system_failures"].mean()
    row["failures_ref"] = r["n_system_failures"].mean()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ddqn-v2")
    p.add_argument("--margins", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--out", default="results/equivalence.csv")
    args = p.parse_args()

    scenarios = sorted({re.sub(rf"^{re.escape(args.method)}_(.*)_s\d+$", r"\1", d.name)
                        for d in RESULTS.glob(f"{args.method}_*_s*") if (d / "eval.csv").exists()})
    rows = [row for sc in scenarios for ref in REFS if (row := compare(sc, args.method, ref, args.margins))]
    df = pd.DataFrame(rows)
    best = df[df["reference"] != "dp-finite"].groupby("scenario")["ref_cost_rate"].transform("min")
    df["best_rule"] = (df["reference"] != "dp-finite") & (df["ref_cost_rate"] == best.reindex(df.index))
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
