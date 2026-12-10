"""Cost rate of a single shared threshold, swept from early to late replacement (figure of the trade-off).

Every threshold is scored on the same test episodes as cbm.metrics.evaluate (seeds 10000+i), and the cost
rate is split into inspection, replacement and downtime per unit time.

Run from the project root:
  python -m scripts.threshold_sweep --scenario cpp_A gp_K2 gp_K2s
Writes results/threshold_sweep_<scenario>.json.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from policies.threshold import SingleThreshold

THETAS = [round(x, 2) for x in np.arange(0.20, 1.0001, 0.05)]


def score(args):
    name, theta, n = args
    sc = SCENARIOS[name]
    df = evaluate(sc, SingleThreshold(theta), n_episodes=n)
    per_t = lambda c: float(df[c].mean() / sc.H)
    return {
        "theta": theta,
        "cost_rate": float(df["cost_rate"].mean()),
        "se": float(df["cost_rate"].std(ddof=1) / np.sqrt(n)),
        "inspection": per_t("tc_I"), "replacement": per_t("tc_R"), "downtime": per_t("tc_D"),
        "failures": float(df["n_system_failures"].mean()),
        "replacements": float(df["n_replacements"].mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", nargs="+", required=True, choices=SCENARIOS)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    for name in a.scenario:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(score, [(name, t, a.episodes) for t in THETAS]))
        out = {"scenario": name, "episodes": a.episodes, "rows": rows}
        path = Path("results") / f"threshold_sweep_{name}.json"
        path.write_text(json.dumps(out, indent=1))
        best = min(rows, key=lambda r: r["cost_rate"])
        print(name, "best theta", best["theta"], "cost", round(best["cost_rate"], 4), "->", path)


if __name__ == "__main__":
    main()
