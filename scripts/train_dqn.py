"""Train DQN, DDQN or multi-critic DDQN on a scenario and evaluate the greedy policy.

Run from the project root, e.g.:
  python -m scripts.train_dqn --scenario cpp_A --double --seed 0
  python -m scripts.train_dqn --scenario gp_K4_fr --double --multicritic --fail-penalty 150 \
      --dueling --center --lr-end 0.05 --eval-every 5000 --tag v2
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from agents.dqn import DQNAgent, DQNConfig
from agents.multicritic import MultiCriticAgent
from cbm.config import SCENARIOS
from cbm.metrics import evaluate, summarize


def build_agent(sc, cfg: DQNConfig, multicritic: bool, w=None):
    return MultiCriticAgent(sc, cfg, w) if multicritic else DQNAgent(sc, cfg)


def load_agent(run_dir):
    """Rebuild a trained agent from a results/<run> folder written by this script."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text())
    agent = build_agent(SCENARIOS[meta["scenario"]], DQNConfig(**meta["cfg"]), meta["multicritic"], meta["w"])
    agent.load(run_dir / "q.pt")
    return agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="cpp_A", choices=SCENARIOS)
    p.add_argument("--double", action="store_true", help="Double DQN (default: plain DQN)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eval-episodes", type=int, default=1000)
    p.add_argument("--multicritic", action="store_true", help="one critic per objective")
    p.add_argument("--fail-penalty", type=float, default=0.0, help="multi-critic: extra cost per system failure")
    p.add_argument("--repl-penalty", type=float, default=0.0, help="multi-critic: extra cost per replacement")
    p.add_argument("--dueling", action="store_true")
    p.add_argument("--factored", action="store_true", help="one advantage per component instead of per subset (E30)")
    p.add_argument("--visit-term", action="store_true", help="with --factored: add a term for any replacement (E31)")
    p.add_argument("--center", action="store_true", help="reward centering")
    p.add_argument("--lr-end", type=float, default=1.0, help="final learning rate as a fraction of --lr")
    p.add_argument("--eval-every", type=int, default=0, help="validate every N steps and keep the best weights")
    p.add_argument("--tag", default="", help="suffix for the method name in results/")
    args = p.parse_args()

    torch.set_num_threads(1)  # small MLP: one thread is fastest and lets seeds run in parallel
    sc = SCENARIOS[args.scenario]
    cfg = DQNConfig(double=args.double, seed=args.seed, total_steps=args.steps, hidden=args.hidden,
                    batch_size=args.batch, lr=args.lr, gamma=args.gamma, dueling=args.dueling,
                    center=args.center, lr_end_frac=args.lr_end, eval_every=args.eval_every,
                    factored=args.factored, visit_term=args.visit_term)
    name = "ddqn" if args.double else "dqn"
    w = None
    if args.multicritic:
        w = (sc.c_D, 1.0, args.fail_penalty, args.repl_penalty)
        name = f"mc{name}-f{args.fail_penalty:g}-r{args.repl_penalty:g}"
    if args.tag:
        name += f"-{args.tag}"
    agent = build_agent(sc, cfg, args.multicritic, w)
    log = agent.train()

    tag = f"{name}_{sc.name}_s{args.seed}"
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame(agent.val_log).to_csv(out / "val_log.csv", index=False)
    agent.save(out / "q.pt")
    (out / "config.json").write_text(json.dumps(
        {"scenario": sc.name, "multicritic": args.multicritic, "w": w, "cfg": asdict(cfg),
         "r_bar": agent.r_bar.tolist()}, indent=1))  # average reward learned by centering (not needed to act)

    df = evaluate(sc, agent, n_episodes=args.eval_episodes)
    df.to_csv(out / "eval.csv", index=False)
    print(f"\n{tag}: greedy policy over {args.eval_episodes} episodes")
    print(summarize(df).to_string(float_format=lambda x: f"{x:.2f}"))
    if agent.val_log:
        print(f"best validation objective: {min(v['val_objective'] for v in agent.val_log):.3f}")


if __name__ == "__main__":
    main()
