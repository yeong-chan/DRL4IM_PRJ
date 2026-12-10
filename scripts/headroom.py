"""How far are tuned threshold rules from the optimum? (two-component scenarios; E10, E13, E14)

Run from the project root, one scenario per process:
  python -m scripts.headroom --scenario gp_K2_cap1

For the scenario it
  1. solves the finite-horizon problem by dynamic programming (cbm/dp.py): the optimum of the reported metric
     (dp-finite), and the best policy that ignores how much of the episode is left (dp-stationary);
  2. tunes the single-threshold and the two-level rule per component (grid search, then coordinate descent
     with more episodes and a finer grid) and picks the better on validation episodes; under a replacement
     cap the priority among components (margin over the threshold, or level) is chosen the same way;
  3. with a replacement cap, also tunes the two-level rule with an advance (policies.threshold.Advance);
     with a production calendar, rules with separate thresholds for peak and off-peak intervals;
  4. scores everything on the usual test episodes and writes
       results/<method>_<scenario>_s0/eval.csv   method = dp-finite, dp-stationary, rule-blind, rule-advance, rule-phase2, rule-phase3
                                                 (--families adds rule-single and rule-two)
       results/headroom_<scenario>.json          costs, paired gaps to the optimum, parameters, simulations used
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.metrics import evaluate
from policies.threshold import Opportunistic, SingleThreshold
from policies.tuning import (GRID, best_weighted, descend, grid_search, objective, tune_advance, tune_phased,
                             tune_two_level)

VAL_SEED, VAL_EPISODES = 5_000, 300   # for choosing among tuned candidates; never the test episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--paths", type=int, default=20_000)
    p.add_argument("--tune-episodes", type=int, default=300)
    p.add_argument("--grid-episodes", type=int, default=100, help="episodes per candidate in the first grid search")
    p.add_argument("--tag", default="", help="suffix for the output names (for trial runs)")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--dp-only", action="store_true", help="reuse the rules of an earlier run of this scenario")
    p.add_argument("--tune-seed", type=int, default=0,
                   help="first seed of the tuning episodes (to repeat the tuning on other episodes; validation and test stay)")
    p.add_argument("--families", action="store_true", help="also score the single-threshold and the two-level rule separately")
    args = p.parse_args()

    sc = SCENARIOS[args.scenario]
    K, w = sc.K, (sc.c_D, 1.0, 0.0, 0.0)   # the exact benchmark (step 1) is only run for two components
    out = {"scenario": sc.name, "grid": args.grid, "paths": args.paths, "policies": {}}
    evals = {}

    def record(method, policy, **extra):
        df = evaluate(sc, policy, args.episodes)
        evals[method] = df
        d = Path("results") / f"{method}{args.tag}_{sc.name}_s0"
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "eval.csv", index=False)
        out["policies"][method] = {"cost_rate": float(df["cost_rate"].mean()),
                                   "se": float(df["cost_rate"].std(ddof=1) / np.sqrt(len(df))),
                                   "failures": float(df["n_system_failures"].mean()),
                                   "replacements": float(df["n_replacements"].mean()), **extra}
        print(f"  {method:12s} {df['cost_rate'].mean():.4f}", extra, flush=True)

    # 1. optimum
    if K <= 2:
        t0 = time.time()
        g = GridModel(sc, n=args.grid, n_paths=args.paths)
        Wf, total = g.solve_finite()
        record("dp-finite", DPPolicy(g, Wf), in_model_cost_rate=g.cost_rate(total), seconds=round(time.time() - t0, 1))
        # the best policy that ignores how much of the episode is left (what a rule or an agent without a clock can do)
        Wm = g.mid_cycle(Wf)
        record("dp-stationary", DPPolicy(g, Wm, periodic=True))
        # its action at every grid node, for every position of the calendar cycle
        ok = ~g.down
        np.savez_compressed(f"results/dp_map{args.tag}_{sc.name}.npz", ratios=g.nodes[ok] / args.grid,
                            actions=np.array([g.action_ids[(g.repl_cost[None, :] + W[g.post]).argmin(axis=1)][ok] for W in Wm]))

    if args.dp_only:   # keep the rules of an earlier run, redo only the dynamic programme
        old = json.loads(Path(f"results/headroom{args.tag}_{sc.name}.json").read_text())["policies"]
        for method, rec in old.items():
            if method.startswith("rule"):
                out["policies"][method] = rec
                evals[method] = pd.read_csv(f"results/{method}{args.tag}_{sc.name}_s0/eval.csv")
    else:
        # 2. rules that do not know the calendar (under a cap they choose by priority)
        t0 = time.time()
        table = grid_search(sc, n_episodes=args.grid_episodes, seed=args.tune_seed)
        n_sim = len(table) * args.grid_episodes // 100
        cands = {}
        best = {family: list(best_weighted(sub, w)["params"]) for family, sub in table.groupby("family")}
        # one threshold per component. Under a cap it is tuned twice, with either priority (largest margin over the
        # threshold, or highest level); the priority that is better on the validation episodes is used from here on
        x0 = best["single"] * K if len(best["single"]) == 1 else best["single"]   # shared level -> one per component
        singles = {}
        for lv in ([False, True] if sc.max_replacements is not None else [False]):
            score = lambda x, lv=lv: objective(sc, SingleThreshold(x, lv), w, args.tune_episodes, args.tune_seed)
            x, _, n = descend(score, x0, [GRID] * K)
            n_sim += n * args.tune_episodes // 100
            singles[lv] = (x, objective(sc, SingleThreshold(x, lv), w, VAL_EPISODES, VAL_SEED))
        lv = min(singles, key=lambda k: singles[k][1])
        x = singles[lv][0]
        cands[f"single {tuple(x)}"] = (SingleThreshold(x, lv), x)
        # two-level rule per component
        x = best["opportunistic"]
        x, _, n = tune_two_level(sc, w, args.tune_episodes, args.tune_seed, [x[0]] * K + [x[1]] * K if len(x) == 2 else x, lv)
        n_sim += n * args.tune_episodes // 100
        cands[f"two-level {tuple(x)}"] = (Opportunistic(x[:K], x[K:], lv), x)
        val = {name: objective(sc, pol, w, VAL_EPISODES, VAL_SEED) for name, (pol, _) in cands.items()}
        name = min(val, key=val.get)
        blind_x = cands[name][1]
        record("rule-blind", cands[name][0], rule=name, by_level=lv, simulations_100ep=n_sim, seconds=round(time.time() - t0, 1))
        if args.families:   # each family on its own, to see what the second threshold level is worth
            for cname, (pol, x) in cands.items():
                record("rule-single" if cname.startswith("single") else "rule-two", pol, rule=cname, by_level=lv)

        base = list(blind_x) if len(blind_x) == 2 * K else list(blind_x) * 2   # as a two-level rule

        # 3a. under a replacement cap: the rule with an advance (found by rule extraction, E15)
        if sc.max_replacements is not None:
            t0 = time.time()
            x, _, n, build = tune_advance(sc, w, base, args.tune_episodes, args.tune_seed, lv)
            record("rule-advance", build(x), rule=str([round(v, 3) for v in x]), by_level=lv,
                   simulations_100ep=n * args.tune_episodes // 100, seconds=round(time.time() - t0, 1))

        # 3b. rules that know the position in the calendar
        if sc.c_D_profile and sc.show_calendar:
            L = len(sc.c_D_profile)
            peak = [int(m > 1.0) for m in sc.c_D_profile]
            last_off = max(i for i in range(L) if not peak[i])
            groups = {"rule-phase2": peak}                                           # off-peak / peak
            if K <= 2:   # a third group for the last off-peak interval: does a finer calendar add anything?
                groups["rule-phase3"] = [2 if i == last_off else peak[i] for i in range(L)]
            for method, grp in groups.items():
                t0 = time.time()
                x, _, n, build = tune_phased(sc, w, base, grp, args.tune_episodes, args.tune_seed)
                record(method, build(x), rule=str([round(v, 3) for v in x]), groups=grp,
                       simulations_100ep=n * args.tune_episodes // 100, seconds=round(time.time() - t0, 1))

    # 4. paired gaps to the optimum (to the calendar-blind rule when there is no exact optimum)
    ref = "dp-finite" if "dp-finite" in evals else "rule-blind"
    out["reference"] = ref
    opt = evals[ref]["cost_rate"].to_numpy()
    for method, df in evals.items():
        d = df["cost_rate"].to_numpy() - opt
        out["policies"][method].update(gap=float(d.mean()), gap_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                       gap_pct=float(100 * d.mean() / opt.mean()))
    Path(f"results/headroom{args.tag}_{sc.name}.json").write_text(json.dumps(out, indent=1))
    print(f"== {sc.name}: reference {ref} {opt.mean():.4f}")
    for method, r in out["policies"].items():
        print(f"   {method:12s} {r['cost_rate']:.4f}  gap {r['gap']:+.4f} ± {r['gap_se']:.4f} ({r['gap_pct']:+.2f}%)")


if __name__ == "__main__":
    main()
