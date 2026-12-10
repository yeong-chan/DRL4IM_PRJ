"""E35: can the deferral at the last peak inspection be read off DDQN without the DP?

E32 found, with the exact optimum, that the best calendar rule loses most at the last peak inspection, where the
optimum waits one inspection so that the stop falls in cheap time; E33 added a threshold group for it. Here trees
are fitted to the actions of a trained agent (features of E15, scripts/extract_rules.py) and the replacement
threshold the tree implies is read for every calendar position.

Run from the project root:
  python -m scripts.tree_deferral --scenario gp_K2s_cal4_rt4 --source ddqn-v2 --seed 0
  python -m scripts.tree_deferral --scenario gp_K2s_cal4_rt4 --source dp          (control: the optimal policy)
  python -m scripts.tree_deferral --summary                                       (table of all saved runs)
Writes results/e35_<source>_<scenario>_s<seed>.json and results/tree<d>-<source>_<scenario>_s<seed>/eval.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.env import action_to_vec
from cbm.metrics import evaluate
from scripts.extract_rules import FIT_EPISODES, FIT_SEED, HOLD_EPISODES, TreePolicy, agreement, features, rollout
from scripts.train_dqn import load_agent

LEVELS = np.round(np.arange(0.0, 1.0001, 0.005), 3)
NEVER = 1.01          # the tree does not replace a working component at any level


def thresholds(sc, fn, i, others=0.0):
    """Lowest own level at which component i is replaced, per calendar position, while the other components are
    working at level `others`."""
    K, L = sc.K, len(sc.c_D_profile)
    out = []
    for p in range(L):
        th = NEVER
        for own in LEVELS:
            ratio = np.full(K, others)
            ratio[i] = own
            obs = np.concatenate([np.ones(K), ratio, np.eye(L)[p]])
            if fn(list(features(sc, obs, i).values())):
                th = float(own)
                break
        out.append(th)
    return out


def run(args):
    sc = SCENARIOS[args.scenario]
    K = sc.K
    assert sc.c_D_profile and sc.show_calendar and sc.max_replacements is None
    dp = pd.read_csv(f"results/dp-finite_{sc.name}_s0/eval.csv")["cost_rate"].to_numpy()
    if args.source == "dp":
        g = GridModel(sc, n=args.grid, n_paths=args.paths)
        source, src = DPPolicy(g, g.solve_finite()[0]), dp
    else:
        d = Path("results") / f"{args.source}_{sc.name}_s{args.seed}"
        source, src = load_agent(d), pd.read_csv(d / "eval.csv")["cost_rate"].to_numpy()

    X, A = rollout(sc, source, FIT_SEED, FIT_EPISODES)
    Xh, Ah = rollout(sc, source, FIT_SEED + FIT_EPISODES, HOLD_EPISODES)
    F = [np.array([list(features(sc, x, i).values()) for x in X]) for i in range(K)]
    Y = np.array([action_to_vec(a, K) for a in A])
    work = X[:, :K] == 1                      # failed components are always replaced; the trees decide for working ones

    peak = [int(m > 1.0) for m in sc.c_D_profile]
    out = {"scenario": sc.name, "source": args.source, "seed": args.seed, "source_cost_rate": float(src.mean()),
           "source_vs_dp_pct": float(100 * (src - dp).mean() / dp.mean()), "peak": peak, "depths": {}}
    for depth in args.depth:
        trees = [DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(F[i][work[:, i]], Y[work[:, i], i])
                 for i in range(K)]
        pol = TreePolicy(sc, trees)
        c = evaluate(sc, pol, args.episodes)["cost_rate"].to_numpy()
        d = Path("results") / f"tree{depth}-{args.source}_{sc.name}_s{args.seed}"
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"cost_rate": c}).to_csv(d / "eval.csv", index=False)
        ref = dp[:len(c)]                     # the test episodes are seeded in order, so the first n are the same
        diff = c - ref
        out["depths"][depth] = {"agreement": agreement(sc, pol, Xh, Ah), "cost_rate": float(c.mean()),
                                "vs_dp_pct": float(100 * diff.mean() / ref.mean()),
                                "vs_dp_se_pct": float(100 * diff.std(ddof=1) / np.sqrt(len(diff)) / ref.mean()),
                                "thresholds": [thresholds(sc, fn, i) for i, fn in enumerate(pol.fns)]}
        th = out["depths"][depth]["thresholds"]
        print(f"depth {depth}: agreement {out['depths'][depth]['agreement']:.3f}, cost {c.mean():.4f} "
              f"({out['depths'][depth]['vs_dp_pct']:+.2f}% vs optimum); thresholds by position: " +
              " | ".join(" ".join(f"{v:.2f}" for v in t) for t in th))
    Path(f"results/e35_{args.source}_{sc.name}_s{args.seed}.json").write_text(json.dumps(out, indent=1))


def defers(th, peak):
    """Position-9 test of prediction (a): the last peak position has a higher threshold than every other peak one."""
    last = max(p for p in range(len(peak)) if peak[p])
    others = [th[p] for p in range(len(peak)) if peak[p] and p != last]
    return th[last] > max(others)


def summary(depth):
    rows = []
    for f in sorted(Path("results").glob("e35_*.json")):
        r = json.loads(f.read_text())
        d = r["depths"].get(str(depth))
        if d is None:
            continue
        sc = r["scenario"]
        h = Path(f"results/headroom_{sc}.json")
        p3 = json.loads(h.read_text())["policies"].get("rule-phase3") if h.exists() else None
        dp = pd.read_csv(f"results/dp-finite_{sc}_s0/eval.csv")["cost_rate"].mean()
        p3_gap = 100 * (p3["cost_rate"] - dp) / dp if p3 else np.nan
        th = d["thresholds"]
        last = max(p for p, k in enumerate(r["peak"]) if k)
        rows.append({"scenario": sc, "source": r["source"], "seed": r["seed"], "agreement": d["agreement"],
                     "tree_vs_dp_%": d["vs_dp_pct"], "source_vs_dp_%": r["source_vs_dp_pct"], "phase3_vs_dp_%": p3_gap,
                     "half_closed": d["vs_dp_pct"] <= 0.5 * p3_gap if p3 else None,
                     "defers_all": all(defers(t, r["peak"]) for t in th),
                     **{f"c{i + 1}_peak": max(t[p] for p, k in enumerate(r["peak"]) if k and p != last) for i, t in enumerate(th)},
                     **{f"c{i + 1}_last_peak": t[last] for i, t in enumerate(th)}})
    df = pd.DataFrame(rows)
    df.to_csv(f"results/e35_summary_depth{depth}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=SCENARIOS)
    p.add_argument("--source", default="ddqn-v2", help="'dp' or a method name in results/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--paths", type=int, default=20_000)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--summary-depth", type=int, default=4)
    args = p.parse_args()
    if args.summary:
        summary(args.summary_depth)
    else:
        run(args)


if __name__ == "__main__":
    main()
