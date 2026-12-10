"""Prepare everything the simulator would otherwise compute while you wait. Run once before a demo:

    python -m simulator.warm              # both steps (about 15 minutes on 20 cores)
    python -m simulator.warm --dp         # exact optimum of every two-component scenario a preset uses
    python -m simulator.warm --tabular    # Q tables of the tabular runs (never saved by train_tabular)

The tabular runs are retrained with their original settings, and the retrained policy is checked against
the run's saved eval.csv. Only results/<tabular run>/q_table.npz is written into results/.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

TAB = re.compile(r"^(mc|sarsa|qlearning)_b(\d+)_(.+)_s(\d+)$")


def _init_worker():
    import torch
    torch.set_num_threads(1)


def tabular_folders(results: Path) -> list[str]:
    return sorted(d.name for d in Path(results).iterdir() if d.is_dir() and TAB.fullmatch(d.name)
                  and (d / "eval.csv").exists())


def tabular_job(results: str, folder: str) -> dict:
    from agents.tabular import TabularAgent, TabularConfig
    from cbm.config import SCENARIOS
    from cbm.metrics import evaluate
    t0 = time.time()
    algo, bins, sc_name, seed = TAB.fullmatch(folder).groups()
    sc = SCENARIOS[sc_name]
    agent = TabularAgent(sc, TabularConfig(algo=algo, n_bins=int(bins), episodes=5000, seed=int(seed)))
    agent.train()
    saved = pd.read_csv(Path(results) / folder / "eval.csv")["cost_rate"].to_numpy()
    got = evaluate(sc, agent, n_episodes=len(saved))["cost_rate"].to_numpy()
    diff = float(np.abs(got - saved).max())
    if diff < 1e-9:
        agent.save(Path(results) / folder / "q_table.npz")
    return {"job": folder, "ok": diff < 1e-9, "detail": f"max |diff| {diff:.2e}", "seconds": time.time() - t0}


def dp_job(name: str) -> dict:
    from cbm.config import SCENARIOS
    from simulator.dpcache import is_cached, solve
    t0 = time.time()
    if not is_cached(name):
        solve(SCENARIOS[name])
    return {"job": f"dp {name}", "ok": True, "detail": "cached", "seconds": time.time() - t0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dp", action="store_true")
    p.add_argument("--tabular", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--results", default="results")
    args = p.parse_args(argv)
    do_dp, do_tab = (args.dp, args.tabular) if (args.dp or args.tabular) else (True, True)

    jobs = []
    if do_dp:
        try:
            from simulator.presets import dp_scenarios
            from simulator.dpcache import is_cached
            jobs += [(dp_job, (n,)) for n in dp_scenarios() if not is_cached(n)]
        except ImportError:
            print("presets are not available yet; skipping the DP step", flush=True)
    if do_tab:
        done = [f for f in tabular_folders(args.results) if (Path(args.results) / f / "q_table.npz").exists()]
        jobs += [(tabular_job, (args.results, f)) for f in tabular_folders(args.results) if f not in done]
    if not jobs:
        print("nothing to do: everything is prepared")
        return 0

    workers = args.workers or max(1, (os.cpu_count() or 2) - 4)
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    failed = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = [ex.submit(fn, *a) for fn, a in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            print(f"[{i:>3}/{len(jobs)}] {'ok ' if r['ok'] else 'FAIL'} {r['job']:<28} {r['detail']}  ({r['seconds']:.0f} s)",
                  flush=True)
            if not r["ok"]:
                failed.append(r["job"])
    if failed:
        print(f"{len(failed)} jobs did not reproduce: {', '.join(failed)}")
        return 1
    print("all reproduced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
