"""E26: which decisions cost a learned policy its gap to a reference policy?

Performance difference lemma (finite horizon, no discount): for a learned policy pi and a reference mu,
    J(pi) - J(mu) = E over episodes of pi [ sum_t A^mu_t(s_t, pi(s_t)) ],
    A^mu_t(s, a)  = Q^mu_t(s, a) - Q^mu_t(s, mu(s)),
where J is the expected total cost of an episode and Q^mu_t the cost of taking a at inspection t
and following mu afterwards. A^mu is 0 wherever the two policies choose the same action, so the
gap is the sum of what pi's own decisions cost against mu, at the states pi actually visits.

At every state on pi's episodes where the actions differ, A^mu_t is estimated by two rollouts to the
end of the episode, one starting with pi's action and one with mu's, both following mu afterwards.
The two branches use the same random numbers at every inspection (the environment's generator is
reseeded from (episode, t0, repetition, t) before each step), so most of the noise cancels; once
both branches are in the same state their remaining costs are identical and the rollout stops.

Reference policies:
  a rule in results/headroom_<scenario>.json, e.g. rule-phase2 (any number of components), or
  dp: the finite-horizon optimum of cbm/dp.py (two components). Then A* comes from the grid exactly.
--check-grid (two components, rule reference): also evaluates the rule exactly on the DP grid and
compares that A^mu with the rollout estimate at every disagreement, to validate the rollouts.

The policy under test can also be a rule (E32): --run rule:<method>, e.g. where the best rule loses to the optimum.

Run from the project root:
  python -m scripts.decision_regret --scenario gp_K6s_cal8 --ref rule-phase2 --run ddqn-v2_gp_K6s_cal8_s0
  python -m scripts.decision_regret --scenario gp_K2s_cal4_rt2 --ref dp --run rule:rule-phase3 --episodes 200
Writes results/regret_<run>_vs_<ref>.csv (one row per disagreement) and .json (decomposition by type);
for a rule <run> is <method>_<scenario>.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cbm.config import SCENARIOS
from cbm.env import CBMEnv, action_to_vec
from cbm.metrics import evaluate
from scripts.extract_rules import rule_from_record
from scripts.train_dqn import load_agent

EP_SEED = 30_000   # episodes of the learned policy; disjoint from tuning (0+), validation (5000+), test (10000+)


# ---------------------------------------------------------------- reference policies
def load_rule(sc, name):
    rec = json.loads(Path(f"results/headroom_{sc.name}.json").read_text())["policies"][name]
    rule = rule_from_record(sc, rec)
    rule.bind(sc)                      # without it a rule reads K from len(obs) // 2, wrong with a calendar
    return rule


def grid_rule_values(g, sc, rule):
    """Exact time-dependent post-decision values of `rule` on the DP grid (policy evaluation)."""
    K, L = sc.K, len(sc.c_D_profile)
    ratio = np.minimum(g.nodes / g.n, 1.0 - 1e-9)
    ratio = np.where(g.failed, 1.0, ratio)
    index = {int(a): i for i, a in enumerate(g.action_ids)}
    V, Ws = np.zeros(g.S), np.zeros((sc.n_steps, g.S))
    cache = {}
    for t in range(sc.n_steps - 1, -1, -1):
        p = t % L if L else 0
        if p not in cache:            # the rule depends on t only through the calendar position
            pos = np.zeros((g.S, L if sc.show_calendar else 0), np.float32)
            if L and sc.show_calendar:
                pos[:, p] = 1
            obs = np.concatenate([(~g.failed).astype(np.float32), ratio.astype(np.float32), pos], axis=1)
            cache[p] = np.array([index[rule.act(o)] for o in obs])
        Ws[t] = g._W(V, mult=sc.cd_multiplier(t))
        a = cache[p]
        V = g.repl_cost[a] + Ws[t][g.post[np.arange(g.S), a]]
    return Ws


# ---------------------------------------------------------------- rollouts
def step_at(env, a, key, t):
    env.np_random = np.random.default_rng([*key, t])
    obs, r, _, trunc, _ = env.step(a)
    return obs, -r, trunc


def advantage(sc, envs, d, t, a_pi, a_mu, mu, ep, reps):
    """Rollout estimate of A^mu_t(s, a_pi) with common random numbers; returns (mean, sd, mean steps)."""
    eA, eB = envs
    out, steps = [], []
    for rep in range(reps):
        key = (ep, t, rep)
        eA.d, eB.d = d.copy(), d.copy()
        eA.j = eB.j = t
        oA, cA, trunc = step_at(eA, a_pi, key, t)
        oB, cB, _ = step_at(eB, a_mu, key, t)
        k = t + 1
        while not trunc and not np.array_equal(eA.d, eB.d):
            oA, c, trunc = step_at(eA, mu.act(oA), key, k)
            cA += c
            oB, c, _ = step_at(eB, mu.act(oB), key, k)
            cB += c
            k += 1
        out.append(cA - cB)
        steps.append(k - t)
    return float(np.mean(out)), float(np.std(out, ddof=1)) if reps > 1 else 0.0, float(np.mean(steps))


# ---------------------------------------------------------------- classification
def decision_type(failed, a, b):
    """How the learned action a differs from the reference action b (bit vectors)."""
    if (failed & ~a.astype(bool)).any():
        return "leaves a failed component"
    if not a.any():
        return "no visit (reference visits)"
    if not b.any():
        return "visit (reference does not)"
    if (a >= b).all():
        return "replaces more"
    if (a <= b).all():
        return "replaces fewer"
    return "replaces other components"


@torch.no_grad()
def believed_gap(agent, obs, a, b):
    """How much better the network thinks its own action is than the reference action, in cost units."""
    q = agent._scalarize(agent.q(torch.as_tensor(obs).unsqueeze(0)))[0].numpy()
    ia, ib = int(np.flatnonzero(agent.actions == a)[0]), int(np.flatnonzero(agent.actions == b)[0])
    return float((q[ia] - q[ib]) * agent.reward_scale)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--run", required=True, help="folder in results/ of the learned policy, or rule:<method> for a tuned rule")
    p.add_argument("--ref", required=True, help="rule method in headroom_<scenario>.json, or 'dp' (two components)")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--check-grid", action="store_true")
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--paths", type=int, default=20_000)
    args = p.parse_args()

    torch.set_num_threads(1)
    sc = SCENARIOS[args.scenario]
    K, L = sc.K, len(sc.c_D_profile)
    is_rule = args.run.startswith("rule:")
    agent = load_rule(sc, args.run[5:]) if is_rule else load_agent(Path("results") / args.run)
    label = f"{args.run[5:]}_{sc.name}" if is_rule else args.run
    grid = None
    if args.ref == "dp" or args.check_grid:
        from cbm.dp import DPPolicy, GridModel
        assert K <= 2, "the grid is for two components"
        g = GridModel(sc, n=args.grid, n_paths=args.paths)
        Wf, _ = g.solve_finite()
        if args.ref == "dp":
            mu = DPPolicy(g, Wf)
            grid = DPPolicy(g, Wf)        # exact A* from the optimal values
        else:
            mu = load_rule(sc, args.ref)
            grid = DPPolicy(g, grid_rule_values(g, sc, mu))   # exact A^mu from the rule's own values
    else:
        mu = load_rule(sc, args.ref)

    env, envs = CBMEnv(sc), (CBMEnv(sc), CBMEnv(sc))
    for e in envs:
        e.reset(seed=0)
    rows, ep_cost, ep_adv = [], [], []
    t0 = time.time()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=EP_SEED + ep)
        if hasattr(mu, "reset"):
            mu.reset()
        if is_rule and hasattr(agent, "reset"):
            agent.reset()
        total, adv_sum, done = 0.0, 0.0, False
        while not done:
            t = env.j
            a, b = agent.act(obs), mu.act(obs) if args.ref != "dp" else None
            if args.ref == "dp":
                mu.t = t
                b = mu.act(obs)
            if a != b:
                av, bv = action_to_vec(a, K).astype(bool), action_to_vec(b, K).astype(bool)
                failed = obs[:K] == 0
                row = {"episode": ep, "t": t, "position": t % L if L else -1,
                       "peak": int(sc.cd_multiplier(t) > 1.0) if L else -1,
                       **{f"r{i + 1}": float(env.d[i] / sc.delta[i]) for i in range(K)},
                       "n_failed": int(failed.sum()), "a_learned": a, "a_ref": b,
                       "n_learned": int(av.sum()), "n_ref": int(bv.sum()),
                       "type": decision_type(failed, av, bv),
                       "believed": float("nan") if is_rule else believed_gap(agent, obs, a, b)}
                if grid is not None:
                    grid.t = t
                    q = grid.q_values(obs)
                    ia = int(np.flatnonzero(grid.g.action_ids == a)[0])
                    ib = int(np.flatnonzero(grid.g.action_ids == b)[0])
                    row["adv_grid"] = float(q[ia] - q[ib])
                if args.ref != "dp":
                    m, s, n = advantage(sc, envs, env.d, t, a, b, mu, ep, args.reps)
                    row.update(adv=m, adv_sd=s, rollout_steps=n)
                else:
                    row["adv"] = row["adv_grid"]
                adv_sum += row["adv"]
                rows.append(row)
            obs, r, _, trunc, _ = env.step(a)
            total -= r
            done = trunc
        ep_cost.append(total)
        ep_adv.append(adv_sum)
        if (ep + 1) % 10 == 0:
            print(f"  {ep + 1} episodes, {len(rows)} disagreements, {time.time() - t0:.0f} s", flush=True)

    # direct gap on the same episodes: the reference run on the same seeds (environment noise is shared)
    ref_cost = (evaluate(sc, mu, args.episodes, seed=EP_SEED)["cost_rate"].to_numpy() - sc.c_I * sc.n_steps / sc.H) * sc.H
    direct = np.array(ep_cost) - ref_cost
    adv = np.array(ep_adv)
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))
    df = pd.DataFrame(rows)
    out = Path("results") / f"regret_{label}_vs_{args.ref}"
    df.to_csv(f"{out}.csv", index=False)
    ref_rate = float(ref_cost.mean() / sc.H + sc.c_I * sc.n_steps / sc.H)
    pct = lambda total: 100 * total / args.episodes / sc.H / ref_rate      # a total over all episodes -> % of the reference cost rate
    summary = {
        "scenario": sc.name, "run": label, "ref": args.ref, "episodes": args.episodes, "reps": args.reps,
        "states": int(sc.n_steps * args.episodes), "disagreements": len(df),
        "ref_cost_rate": ref_rate,
        "gap_direct_pct": 100 * float(direct.mean()) / sc.H / ref_rate, "gap_direct_se_pct": 100 * se(direct) / sc.H / ref_rate,
        "gap_lemma_pct": 100 * float(adv.mean()) / sc.H / ref_rate, "gap_lemma_se_pct": 100 * se(adv) / sc.H / ref_rate,
        "by_type": {}, "seconds": round(time.time() - t0, 1),
    }
    summary["closure_ok"] = bool(abs(summary["gap_direct_pct"] - summary["gap_lemma_pct"])
                                 <= 2 * np.hypot(summary["gap_direct_se_pct"], summary["gap_lemma_se_pct"]))
    if len(df):
        for typ, gdf in df.groupby("type"):
            summary["by_type"][typ] = {"count": len(gdf), "share_of_states": len(gdf) / summary["states"],
                                       "contribution_pct": pct(gdf["adv"].sum()),
                                       "loss_pct": pct(gdf["adv"].clip(lower=0).sum()),
                                       "gain_pct": pct(gdf["adv"].clip(upper=0).sum()),
                                       "mean_adv": float(gdf["adv"].mean()),
                                       # rollout noise only (the choice of states adds more; see gap_lemma_se_pct)
                                       "contribution_se_pct": pct(float(np.sqrt((gdf["adv_sd"] ** 2).sum() / args.reps)))
                                       if "adv_sd" in gdf else 0.0}
        if L:
            summary["by_peak"] = {str(k): pct(v["adv"].sum()) for k, v in df.groupby("peak")}
            summary["by_position"] = {str(k): pct(v["adv"].sum()) for k, v in df.groupby("position")}
        summary["learned_better_pct"] = pct(df["adv"].clip(upper=0).sum())
        summary["learned_worse_pct"] = pct(df["adv"].clip(lower=0).sum())
        if "adv_grid" in df and args.ref != "dp":   # rollouts against the exact grid values: unbiased if z is near 0
            diff = df["adv"] - df["adv_grid"]
            z = diff / (df["adv_sd"] / np.sqrt(args.reps)).clip(lower=1e-9)
            summary["grid_check"] = {"mean_diff": float(diff.mean()), "mean_diff_se": se(diff.to_numpy()),
                                     "share_abs_z_above_2": float((z.abs() > 2).mean())}
    Path(f"{out}.json").write_text(json.dumps(summary, indent=1))
    print(f"== {label} vs {args.ref}: {len(df)} disagreements in {summary['states']} states")
    print(f"   gap measured {summary['gap_direct_pct']:+.2f}% ± {summary['gap_direct_se_pct']:.2f} | "
          f"sum of advantages {summary['gap_lemma_pct']:+.2f}% ± {summary['gap_lemma_se_pct']:.2f} | closure {'ok' if summary['closure_ok'] else 'FAILED'}")
    for typ, v in sorted(summary["by_type"].items(), key=lambda kv: -kv[1]["contribution_pct"]):
        print(f"   {typ:32s} {v['count']:6d} states  {v['contribution_pct']:+.2f}% ± {v['contribution_se_pct']:.2f}  (loss {v['loss_pct']:+.2f}, gain {v['gain_pct']:+.2f})")
    if "grid_check" in summary:
        print("   grid check:", summary["grid_check"])


if __name__ == "__main__":
    main()
