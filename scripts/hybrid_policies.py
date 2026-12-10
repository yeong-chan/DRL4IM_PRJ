"""E29: is the learned policy's weakness *when* to visit or *which* components to replace?

Every maintenance decision splits into two parts: whether to visit at all (replace anything), and, on a
visit, which components to replace. Two hybrids swap one part between the learned policy and the rule:

  when=learned, which=rule   visit when the learned policy would replace something; then replace what the
                             rule replaces on a visit (failed components and every component at or above
                             its lower threshold, within the cap). If that set is empty, the learned set is used.
  when=rule, which=learned   visit when the rule would; then take the learned policy's best action among
                             those that replace something.

With the learned policy and the rule this is a 2 x 2 design. If the hybrid with the rule's "which"
recovers the rule's cost, the learned policy loses on the choice of components.

Run from the project root:
  python -m scripts.hybrid_policies --scenario gp_K6s_cal8 --ref rule-phase2 --rl ddqn-v2
Writes results/hybrid_<scenario>.csv (one row per seed and policy) and results/hybrid-*/eval.csv.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cbm.config import SCENARIOS
from cbm.env import vec_to_action
from cbm.metrics import evaluate
from policies.threshold import Opportunistic, Phased, SingleThreshold
from scripts.extract_rules import rule_from_record
from scripts.train_dqn import load_agent


def rule_visit_set(rule, obs):
    """Components the rule replaces once there is a visit (ignoring its own trigger)."""
    failed, ratio = rule.split(obs)
    if isinstance(rule, Phased):
        g = rule.group_of[int(np.argmax(obs[2 * len(ratio):]))]
        lo = rule.theta_L[g]
    elif isinstance(rule, Opportunistic):
        lo = rule.theta_L
    elif isinstance(rule, SingleThreshold):
        lo = rule.theta
    else:   # Advance: its lower thresholds
        lo = rule.theta_L
    return rule.limit(failed | (ratio >= lo), failed, ratio - lo, ratio)


class WhenLearnedWhichRule:
    def __init__(self, agent, rule):
        self.agent, self.rule, self.fallbacks = agent, rule, 0

    def act(self, obs):
        if self.agent.act(obs) == 0:
            return 0
        rep = rule_visit_set(self.rule, obs)
        if not rep.any():
            self.fallbacks += 1
            return self.agent.act(obs)
        return vec_to_action(rep)


class WhenRuleWhichLearned:
    def __init__(self, agent, rule):
        self.agent, self.rule = agent, rule
        self.nonzero = np.flatnonzero(agent.actions != 0)

    @torch.no_grad()
    def act(self, obs):
        if self.rule.act(obs) == 0:
            return 0
        q = self.agent._scalarize(self.agent.q(torch.as_tensor(obs).unsqueeze(0)))[0].numpy()
        return int(self.agent.actions[self.nonzero[np.argmax(q[self.nonzero])]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--ref", required=True, help="rule method in results/headroom_<scenario>.json")
    p.add_argument("--rl", default="ddqn-v2")
    p.add_argument("--episodes", type=int, default=1000)
    args = p.parse_args()

    torch.set_num_threads(1)
    sc = SCENARIOS[args.scenario]
    rec = json.loads(Path(f"results/headroom_{sc.name}.json").read_text())["policies"][args.ref]
    rule = rule_from_record(sc, rec)
    rule.bind(sc)
    rule_cost = pd.read_csv(f"results/{args.ref}_{sc.name}_s0/eval.csv")["cost_rate"].to_numpy()
    rows = []
    for run in sorted(glob.glob(f"results/{args.rl}_{sc.name}_s*")):
        m = re.fullmatch(rf"{re.escape(args.rl)}_{re.escape(sc.name)}_s(\d+)", Path(run).name)
        if not m:
            continue
        seed, agent = int(m[1]), load_agent(run)
        learned = pd.read_csv(f"{run}/eval.csv")["cost_rate"].to_numpy()
        h1, h2 = WhenLearnedWhichRule(agent, rule), WhenRuleWhichLearned(agent, rule)
        for name, pol in (("when-learned-which-rule", h1), ("when-rule-which-learned", h2)):
            df = evaluate(sc, pol, args.episodes)
            out = Path("results") / f"hybrid-{name}-{args.rl}_{sc.name}_s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            df.to_csv(out / "eval.csv", index=False)
            c = df["cost_rate"].to_numpy()
            rows.append({"seed": seed, "policy": name, "cost_rate": c.mean(),
                         "vs_rule_pct": 100 * (c.mean() - rule_cost.mean()) / rule_cost.mean(),
                         "vs_learned_pct": 100 * (c.mean() - learned.mean()) / learned.mean(),
                         "fallbacks": h1.fallbacks if pol is h1 else np.nan})
        rows.append({"seed": seed, "policy": "learned", "cost_rate": learned.mean(),
                     "vs_rule_pct": 100 * (learned.mean() - rule_cost.mean()) / rule_cost.mean(), "vs_learned_pct": 0.0})
        print(f"  seed {seed}: " + ", ".join(f"{r['policy']} {r['vs_rule_pct']:+.2f}%" for r in rows if r["seed"] == seed), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/hybrid_{sc.name}.csv", index=False)
    print(f"== {sc.name}, rule {args.ref} {rule_cost.mean():.4f}; mean over seeds, % above the rule:")
    print(df.groupby("policy")["vs_rule_pct"].agg(["mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
