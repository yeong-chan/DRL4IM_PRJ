"""Exact optimum (K = 2) for the simulator: solved once with cbm/dp.py, kept on disk, reloaded in milliseconds.

Solving builds the grid's transition model by simulation, which takes 60-90 s. The cache keeps only the
finite-horizon cost-to-go W (float64, so no near-tie changes an action) and rebuilds the rest of the model
without simulating. Settings are those of scripts/headroom.py, so the policies equal the saved dp-* runs.
The cache lives outside OneDrive: env DRL4IM_SIM_CACHE, default ~/.cache/drl4im-sim.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np

from cbm.config import Scenario
from cbm.dp import DPPolicy, GridModel

GRID, PATHS = 40, 20_000


class DPCacheCold(Exception):
    """The exact optimum of this scenario has not been solved yet."""

    def __init__(self, scenario: str):
        super().__init__(f"no cached DP solution for {scenario}")
        self.scenario = scenario


def cache_dir() -> Path:
    d = Path(os.environ.get("DRL4IM_SIM_CACHE") or Path.home() / ".cache" / "drl4im-sim")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(name: str) -> Path:
    return cache_dir() / f"dp_{name}_n{GRID}_p{PATHS}.npz"


def is_cached(name: str) -> bool:
    return cache_path(name).exists()


def solve(sc: Scenario) -> Path:
    """Solve the finite-horizon problem and store W. Returns the cache file."""
    g = GridModel(sc, n=GRID, n_paths=PATHS)
    Wf, total = g.solve_finite()
    path = cache_path(sc.name)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, Wf=Wf.astype(np.float64), total=total)
    os.replace(tmp, path)
    return path


def shell_model(sc: Scenario, n: int = GRID) -> GridModel:
    """The parts of GridModel a DPPolicy needs (grid layout and actions), without the simulation."""
    g = GridModel.__new__(GridModel)
    assert sc.K <= 3, "the grid has (n + 2)^K states; meant for K = 2"
    g.sc, g.n, g.K = sc, n, sc.K
    g.two = sc.repl_time > 0           # E23: W has one row for intervals with a replacement stop, one without
    g.m = n + 2
    g.S = g.m ** g.K
    g.base = g.m ** np.arange(g.K)
    g.nodes = np.array(list(itertools.product(range(g.m), repeat=g.K)))[:, ::-1]
    g.failed = g.nodes == n + 1
    g.down = g.failed.any(axis=1)
    g._actions()
    return g


def dp_policy(sc: Scenario, kind: str) -> DPPolicy:
    """'finite': optimal for the reported metric. 'stationary': the best policy without a clock."""
    assert sc.K == 2, "the exact optimum is computed for two components only"
    if not is_cached(sc.name):
        raise DPCacheCold(sc.name)
    with np.load(cache_path(sc.name)) as f:
        Wf = f["Wf"]
    g = shell_model(sc)
    if kind == "finite":
        return DPPolicy(g, Wf)
    if kind == "stationary":
        return DPPolicy(g, g.mid_cycle(Wf), periodic=True)
    raise ValueError(f"unknown DP kind {kind!r}")
