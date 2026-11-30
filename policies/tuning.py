"""Grid search for threshold heuristics, recording every objective at every grid point.

The same table then answers both multi-objective questions:
  best_weighted(): which thresholds are best for a given weight vector w
  pareto_front():  which thresholds are not dominated on the chosen objectives
"""
from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import Scenario
from cbm.metrics import evaluate
from .threshold import Opportunistic, SingleThreshold

GRID = [round(0.10 + 0.05 * i, 2) for i in range(19)]  # 0.10 .. 1.00
# Episode totals that correspond to env OBJECTIVES, in the same order.
OBJECTIVE_COLS = ["downtime", "tc_R", "n_system_failures", "n_replacements"]


def candidates(K: int, per_component: bool):
    """Yield (family, params, policy). Per-component grids are only feasible for small K."""
    if per_component:
        for theta in itertools.product(GRID, repeat=K):
            yield "single", theta, SingleThreshold(theta)
    else:
        for theta in GRID:
            yield "single", (theta,), SingleThreshold(theta)
    for lo, hi in itertools.product(GRID, GRID):
        if lo < hi:  # lo == hi is the shared single threshold
            yield "opportunistic", (lo, hi), Opportunistic(lo, hi)


def grid_search(scenario: Scenario, n_episodes: int = 100, seed: int = 0,
                per_component: bool | None = None) -> pd.DataFrame:
    """Mean of every metric for every candidate. Tuning seeds differ from evaluation seeds."""
    if per_component is None:
        per_component = scenario.K <= 2
    rows = []
    for family, params, policy in candidates(scenario.K, per_component):
        m = evaluate(scenario, policy, n_episodes=n_episodes, seed=seed).mean()
        rows.append({"family": family, "params": params, **m})
    return pd.DataFrame(rows)


def coordinate_descent(scenario: Scenario, family: str, x0, w, n_episodes: int = 100, seed: int = 0,
                       sweeps: int = 4):
    """Per-component thresholds, tuned one coordinate at a time on the grid.

    family "single":        x = (theta_1..theta_K)
    family "opportunistic": x = (theta_L,1..theta_L,K, theta_U,1..theta_U,K), theta_L,i <= theta_U,i
    Exhaustive search needs 19^K (or more) simulations; this needs about 18 * len(x) per sweep.
    Returns (best x, its weighted cost on the tuning episodes, number of simulations).
    """
    K, w = scenario.K, np.asarray(w, dtype=float)

    def policy(x):
        return SingleThreshold(x) if family == "single" else Opportunistic(x[:K], x[K:])

    def score(x):
        m = evaluate(scenario, policy(x), n_episodes=n_episodes, seed=seed).mean()
        return float(m[OBJECTIVE_COLS].to_numpy() @ w)

    def valid(x):
        return family == "single" or all(lo <= hi for lo, hi in zip(x[:K], x[K:]))

    x, best, n_sim = list(x0), score(x0), 1
    for _ in range(sweeps):
        improved = False
        for i in range(len(x)):
            for v in GRID:
                cand = x[:i] + [v] + x[i + 1:]
                if v == x[i] or not valid(cand):
                    continue
                s = score(cand)
                n_sim += 1
                if s < best:
                    x, best, improved = cand, s, True
        if not improved:
            break
    return x, best, n_sim


def best_heuristic(scenario: Scenario, w, n_episodes: int = 100, seed: int = 0):
    """Best available threshold rule for weight vector w, chosen on the tuning episodes.

    Candidates: the grid winner of each family (shared thresholds for K > 2) and, when
    tune_heuristics_cd has been run for this weight, the per-component rules.
    Returns (description, policy).
    """
    K, w = scenario.K, np.asarray(w, dtype=float)
    grid = load_grid(f"results/heuristic_grid_{scenario.name}.csv")
    cands = []
    for family, sub in grid.groupby("family"):
        row = best_weighted(sub, w)
        cands.append((f"{family} {tuple(row['params'])}", make_policy(row)))
    for family in ("single", "opportunistic"):
        path = Path(f"results/heuristic_cd_{family}_f{w[2]:g}_{scenario.name}.json")
        if path.exists():
            x = json.loads(path.read_text())["params"]
            policy = SingleThreshold(x) if family == "single" else Opportunistic(x[:K], x[K:])
            cands.append((f"{family}, per component {tuple(x)}", policy))

    def score(policy):
        return float(evaluate(scenario, policy, n_episodes=n_episodes, seed=seed).mean()[OBJECTIVE_COLS].to_numpy() @ w)

    return min(cands, key=lambda c: score(c[1]))


def weighted_cost(df: pd.DataFrame, w) -> pd.Series:
    """Scalarised objective w . (downtime, replacement cost, failures, replacements)."""
    return df[OBJECTIVE_COLS] @ np.asarray(w, dtype=float)


def best_weighted(df: pd.DataFrame, w) -> pd.Series:
    return df.loc[weighted_cost(df, w).idxmin()]


def pareto_front(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Rows not dominated on `cols` (all minimised)."""
    x = df[cols].to_numpy()
    keep = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        dominated = (x <= x[i]).all(axis=1) & (x < x[i]).any(axis=1)
        keep[i] = not dominated.any()
    return df[keep].sort_values(cols[0])


def make_policy(row):
    if row["family"] == "single":
        return SingleThreshold(row["params"])
    return Opportunistic(*row["params"])


def load_grid(path) -> pd.DataFrame:
    """Read a saved grid_search table, restoring the threshold tuples."""
    return pd.read_csv(path, converters={"params": ast.literal_eval})
