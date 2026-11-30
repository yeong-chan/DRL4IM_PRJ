"""Do DQN's Q-values overshoot more than DDQN's? Uses the saved base runs only, no new training.

Run from the project root:  python -m scripts.q_overestimation

For every scenario that has base `dqn` and `ddqn` runs it compares, per training seed,
  logged    mean Q(s, a) of the replay batches over the last 10% of training (train_log.csv, in cost units)
  realised  what the final greedy policy really earns: its mean reward per step on the test episodes,
            divided by (1 - gamma). The agents always bootstrap at the horizon, so their Q-values
            are those of the endless problem, and averaged over the states the policy visits that
            value is (mean reward per step) / (1 - gamma).
Bias = (logged - realised) / |realised|; positive means the network expects less cost than it gets.

The comparison is rough: the batches also hold exploratory actions and older policies, which pushes
the logged value down. It is meant for the difference between DQN and DDQN, not for the absolute bias.
Runs with reward centering (the *-v2 runs) learn differential values and are not comparable.
Writes results/q_overestimation.csv.
"""
import glob
import re

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS

GAMMA = 0.99   # the value used for every base run


def main():
    rows = []
    for method in ("dqn", "ddqn"):
        for d in sorted(glob.glob(f"results/{method}_*_s*")):
            m = re.fullmatch(rf"results[\\/]{method}_(.+)_s(\d+)", d)
            if not m or m[1] not in SCENARIOS:
                continue
            sc = SCENARIOS[m[1]]
            log = pd.read_csv(f"{d}/train_log.csv")
            ev = pd.read_csv(f"{d}/eval.csv")
            logged = log[log["step"] >= 0.9 * log["step"].max()]["q_mean"].mean()
            reward_per_step = -(ev["tc_D"] + ev["tc_R"]).mean() / sc.n_steps     # the reward leaves out the inspection cost
            realised = reward_per_step / (1 - GAMMA)
            rows.append({"scenario": sc.name, "method": method, "seed": int(m[2]), "logged_q": logged, "realised": realised,
                         "bias_pct": 100 * (logged - realised) / abs(realised), "cost_rate": ev["cost_rate"].mean()})
    df = pd.DataFrame(rows)
    df.to_csv("results/q_overestimation.csv", index=False)
    both = [s for s, g in df.groupby("scenario") if set(g["method"]) == {"dqn", "ddqn"}]
    print("scenario      method  seeds   logged Q   realised   bias % (mean ± SD over seeds)   cost rate")
    for s in both:
        for method in ("dqn", "ddqn"):
            g = df[(df["scenario"] == s) & (df["method"] == method)]
            print(f"{s:12s}  {method:5s}  {len(g):5d}  {g['logged_q'].mean():9.1f}  {g['realised'].mean():9.1f}   "
                  f"{g['bias_pct'].mean():+7.2f} ± {g['bias_pct'].std(ddof=1):.2f}                 {g['cost_rate'].mean():.3f}")
        a = df[(df["scenario"] == s) & (df["method"] == "dqn")].sort_values("seed")
        b = df[(df["scenario"] == s) & (df["method"] == "ddqn")].sort_values("seed")
        diff = a["bias_pct"].mean() - b["bias_pct"].mean()
        se = np.sqrt(a["bias_pct"].var(ddof=1) / len(a) + b["bias_pct"].var(ddof=1) / len(b))
        print(f"{'':12s}  DQN - DDQN bias: {diff:+.2f} percentage points (standard error {se:.2f})")


if __name__ == "__main__":
    main()
