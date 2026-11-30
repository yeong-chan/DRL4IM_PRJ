"""E15: what rule does a trained (or optimal) policy amount to?

Run from the project root:
  python -m scripts.extract_rules --scenario gp_K2s_cap1 --source ddqn-v2 --seed 0
  python -m scripts.extract_rules --scenario gp_K2s_cap1 --source dp

1. Rolls the source policy out on 300 episodes (seeds 20000-20299) and records every
   observation and action.
2. For every component fits a decision tree of each depth in --depth for the question
   "replace this working component?", on features a maintenance engineer would use: its own
   level, the other components, the position in the production calendar. Failed components
   are not part of the fit: the tree policy always replaces them. Under a replacement cap the
   trees say which components are due, and the places go to failed components first, then
   to the highest levels.
3. Reports how often the trees choose the source's action on 100 further episodes
   (seeds 20300-20399; the states are the ones the source visits), next to the tuned rules
   of scripts/headroom.py.
4. Runs every tree policy on the usual test episodes.

Writes results/tree<depth>-<source>_<scenario>_s<seed>/eval.csv and
results/rules_<source>_<scenario>_s<seed>.json; prints the trees.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.env import CBMEnv, action_to_vec, vec_to_action
from cbm.metrics import evaluate
from policies.threshold import Advance, Opportunistic, Rule, SingleThreshold
from policies.tuning import phased
from scripts.train_dqn import load_agent

FIT_SEED, FIT_EPISODES, HOLD_EPISODES = 20_000, 300, 100


def features(sc, obs, i):
    """What component i's decision may depend on, as a dict (insertion order = column order)."""
    K = sc.K
    failed = obs[:K] == 0
    ratio = np.where(failed, 1.0, obs[K:2 * K])
    others = np.delete(ratio, i)
    f = {"own": ratio[i], "own_failed": float(failed[i]),
         "others_max": others.max(), "others_failed": float(np.delete(failed, i).sum()),
         "others_higher": float((others > ratio[i]).sum())}   # how many components are worse off than this one
    if K > 2:
        f["others_mean"] = others.mean()
    if sc.c_D_profile and sc.show_calendar:
        L = len(sc.c_D_profile)
        p = int(np.argmax(obs[2 * K:]))
        peak = [m > 1.0 for m in sc.c_D_profile]
        k = 1
        while k < L and peak[(p + k) % L] == peak[p]:
            k += 1
        f.update(peak=float(peak[p]), to_switch=float(k))      # intervals until peak/off-peak changes (1 = last one)
    return f


def rollout(sc, policy, seed, n):
    """Observations and actions of `policy` over n episodes."""
    env, X, A = CBMEnv(sc), [], []
    for e in range(n):
        obs, _ = env.reset(seed=seed + e)
        if hasattr(policy, "reset"):
            policy.reset()
        if hasattr(policy, "bind"):
            policy.bind(sc)
        done = False
        while not done:
            a = policy.act(obs)
            X.append(np.array(obs, float))
            A.append(a)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    return np.array(X), np.array(A)


def compile_tree(t):
    """sklearn tree -> plain function of one feature vector (much faster than predict on single rows)."""
    tr = t.tree_
    feat, thr, left, right = tr.feature, tr.threshold, tr.children_left, tr.children_right
    leaf = t.classes_[tr.value[:, 0, :].argmax(axis=1)]

    def f(x):
        n = 0
        while left[n] != -1:
            n = left[n] if x[feat[n]] <= thr[n] else right[n]
        return bool(leaf[n])
    return f


def conditions(t, names):
    """The tree as a list of "replace when" conditions: one dict {feature: [low, high]} (low < value <= high) per
    region where the tree says replace, with neighbouring leaves of the same answer merged."""
    tr = t.tree_
    leaf_class = t.classes_[tr.value[:, 0, :].argmax(axis=1)]

    def answer(n):   # the common answer of a subtree, or None if its leaves disagree
        if tr.children_left[n] == -1:
            return bool(leaf_class[n])
        a, b = answer(tr.children_left[n]), answer(tr.children_right[n])
        return a if a == b else None

    out = []

    def walk(n, box):
        a = answer(n)
        if a is not None:
            if a:
                out.append({names[f]: [lo, hi] for f, (lo, hi) in sorted(box.items())})
            return
        f, thr = int(tr.feature[n]), float(tr.threshold[n])
        lo, hi = box.get(f, (None, None))
        walk(tr.children_left[n], {**box, f: (lo, thr)})
        walk(tr.children_right[n], {**box, f: (thr, hi)})

    walk(0, {})
    return out


class TreePolicy(Rule):
    """One tree per component decides for a working component. Failed components are always replaced, as in
    the threshold rules; under a replacement cap they come first, then the highest level."""

    def __init__(self, sc, trees):
        self.sc, self.fns = sc, [compile_tree(t) for t in trees]
        self.bind(sc)

    def act(self, obs):
        failed, ratio = self.split(obs)
        rep = np.array([fn(list(features(self.sc, obs, i).values())) for i, fn in enumerate(self.fns)])
        return vec_to_action(self.limit(rep | failed, failed, ratio, ratio))


def rule_from_record(sc, rec):
    """Rebuild a tuned rule from its entry in results/headroom_<scenario>.json."""
    K = sc.K
    x = [float(v) for v in re.findall(r"-?\d+\.?\d*", rec["rule"].replace("np.float64", "").replace("two-level", ""))]
    lv = rec.get("by_level", False)
    if rec["rule"].startswith("single"):
        return SingleThreshold(x, lv)
    if rec["rule"].startswith("two-level"):
        return Opportunistic(x[:K], x[K:], lv)
    if "groups" in rec:
        return phased(x, K, rec["groups"])
    return Advance(x[:K], x[K:2 * K], x[2 * K:3 * K], x[3 * K:], lv)


def agreement(sc, policy, X, A):
    if hasattr(policy, "bind"):
        policy.bind(sc)
    return float(np.mean([policy.act(x) == a for x, a in zip(X, A)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--source", default="ddqn-v2", help="'dp' or a method name in results/")
    p.add_argument("--seed", type=int, default=0, help="training seed of the source run")
    p.add_argument("--depth", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--show", type=int, default=0, help="depth of the trees to print (default: the deepest)")
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--paths", type=int, default=20_000)
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    sc = SCENARIOS[args.scenario]
    K = sc.K
    if args.source == "dp":
        g = GridModel(sc, n=args.grid, n_paths=args.paths)
        source, src_dir = DPPolicy(g, g.solve_finite()[0]), f"dp-finite_{sc.name}_s0"
    else:
        src_dir = f"{args.source}_{sc.name}_s{args.seed}"
        source = load_agent(Path("results") / src_dir)
    src_eval = pd.read_csv(Path("results") / src_dir / "eval.csv")["cost_rate"].to_numpy()

    X, A = rollout(sc, source, FIT_SEED, FIT_EPISODES)
    Xh, Ah = rollout(sc, source, FIT_SEED + FIT_EPISODES, HOLD_EPISODES)
    names = list(features(sc, X[0], 0))
    F = [np.array([list(features(sc, x, i).values()) for x in X]) for i in range(K)]
    Y = np.array([action_to_vec(a, K) for a in A])          # (N, K) replace flags
    Yh = np.array([action_to_vec(a, K) for a in Ah])
    # A tree answers "is this working component due for replacement?". Under a cap a component that was not
    # replaced while the cap was used up tells nothing about that (it may have lost on priority), so those
    # rows are left out; who gets the scarce places is decided by priority in TreePolicy.
    cap = K if sc.max_replacements is None else sc.max_replacements

    def usable(X, Y):
        return (X[:, :K] == 1) & ((Y == 1) | (Y.sum(axis=1, keepdims=True) < cap))

    work, work_h = usable(X, Y), usable(Xh, Yh)

    out = {"scenario": sc.name, "source": src_dir, "features": names, "fit_states": len(X), "holdout_states": len(Xh),
           "source_cost_rate": float(src_eval.mean()), "replace_share": Y.mean(axis=0).tolist(), "trees": {}, "rules": {}}
    print(f"== {sc.name}, source {src_dir} ({src_eval.mean():.4f}); {len(X)} states; replace share {np.round(Y.mean(axis=0), 3)}")

    # tuned rules, for comparison
    hp = Path(f"results/headroom_{sc.name}.json")
    rule_eval = {}
    if hp.exists():
        for method, rec in json.loads(hp.read_text())["policies"].items():
            if method.startswith("rule"):
                agree = agreement(sc, rule_from_record(sc, rec), Xh, Ah)
                rule_eval[method] = pd.read_csv(f"results/{method}_{sc.name}_s0/eval.csv")["cost_rate"].to_numpy()
                out["rules"][method] = {"agreement": agree, "cost_rate": rec["cost_rate"],
                                        "vs_source_pct": float(100 * (rule_eval[method].mean() - src_eval.mean()) / src_eval.mean())}
                print(f"   {method:12s} same action as the source in {100 * agree:5.1f}% of its states | cost {rec['cost_rate']:.4f} "
                      f"({out['rules'][method]['vs_source_pct']:+.2f}% vs source)")

    for depth in args.depth:
        trees = [DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(F[i][work[:, i]], Y[work[:, i], i])
                 for i in range(K)]
        pol = TreePolicy(sc, trees)
        per_comp = [float(np.mean([fn(list(features(sc, x, i).values())) == y
                                   for x, y in zip(Xh[work_h[:, i]], Yh[work_h[:, i], i])])) for i, fn in enumerate(pol.fns)]
        agree = agreement(sc, pol, Xh, Ah)
        df = evaluate(sc, pol, args.episodes)
        method = f"tree{depth}-{args.source}"
        d = Path("results") / f"{method}_{sc.name}_s{args.seed}"
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "eval.csv", index=False)
        c = df["cost_rate"].to_numpy()
        diff = c - src_eval
        text = [export_text(t, feature_names=names, decimals=3) for t in trees]
        out["trees"][depth] = {"agreement": agree, "agreement_per_component": per_comp, "cost_rate": float(c.mean()),
                               "vs_source": float(diff.mean()), "vs_source_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                               "vs_source_pct": float(100 * diff.mean() / src_eval.mean()),
                               "leaves": [int(t.get_n_leaves()) for t in trees], "text": text,
                               "replace_when": [conditions(t, names) for t in trees]}
        print(f"\n-- depth {depth}: same action in {100 * agree:.1f}% of states (per component {np.round(per_comp, 3)}); "
              f"cost {c.mean():.4f}, {diff.mean():+.4f} ± {diff.std(ddof=1) / np.sqrt(len(diff)):.4f} "
              f"({100 * diff.mean() / src_eval.mean():+.2f}%) vs source")
        if depth == (args.show or max(args.depth)):
            for i, t in enumerate(text):
                print(f"   component {i + 1}:\n" + "\n".join("      " + ln for ln in t.splitlines()))

    Path(f"results/rules_{args.source}_{sc.name}_s{args.seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
