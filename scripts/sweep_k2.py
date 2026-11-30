"""E11: under which machine conditions do threshold rules stop being near-optimal?

Analysis of the two-component 2^6 factorial of cbm/variants.py. Each cell must have been run with
  python -m scripts.headroom --scenario f2_<bits> --families
Run from the project root:  python -m scripts.sweep_k2

Response: gap of a tuned rule in percent, on the same test episodes, for
  single   one threshold per component
  two      two-level rule (visit trigger and opportunistic level per component)
  best     whichever of the two was better on the validation episodes
The reference is the best policy that ignores how much of the episode is left (dp-stationary), because
the rules ignore it too; the gap to the finite-horizon optimum is kept in the columns gapF_*.
Effects are "mean response at the high level minus mean response at the low level" for the six
factors and their 15 two-factor interactions. Their standard error is estimated from the 42
higher-order interaction contrasts (assumed to be noise, the usual analysis of an unreplicated factorial).

Writes results/sweep_k2.csv (one row per cell) and results/sweep_k2_effects.csv.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.variants import CELLS, FACTORS, LEVELS

RESP = {"single": "rule-single", "two": "rule-two", "best": "rule-blind"}


def main():
    rows = []
    for bits in CELLS:
        path = Path(f"results/headroom_f2_{bits}.json")
        if not path.exists():
            continue
        pol = json.loads(path.read_text())["policies"]
        stat = pol["dp-stationary"]["cost_rate"]
        row = {"cell": bits, **{f: LEVELS[f][int(b)] for f, b in zip(FACTORS, bits)},
               "optimum": pol["dp-finite"]["cost_rate"], "stationary": stat,
               "end_effect": pol["dp-stationary"]["gap_pct"],   # what knowing the end of the episode is worth
               "failures": pol["dp-stationary"]["failures"], "replacements": pol["dp-stationary"]["replacements"]}
        for name, method in RESP.items():
            row[f"gap_{name}"] = 100 * (pol[method]["cost_rate"] - stat) / stat
            row[f"gapF_{name}"] = pol[method]["gap_pct"]
            row[f"gap_{name}_se"] = 100 * pol[method]["gap_se"] / pol["dp-finite"]["cost_rate"]
            row[f"rule_{name}"] = pol[method]["rule"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/sweep_k2.csv", index=False)
    print(f"{len(df)} of {len(CELLS)} cells")
    pd.set_option("display.width", 250)
    for name in RESP:
        g = df[f"gap_{name}"]
        print(f"gap of the {name:6s} rule to the stationary optimum: median {g.median():.2f}%, mean {g.mean():.2f}%, "
              f"max {g.max():.2f}% (cell {df.loc[g.idxmax(), 'cell']}), cells at 1% or more: {(g >= 1).sum()}")
    print(f"typical standard error of one gap: {df['gap_best_se'].median():.3f} percentage points; "
          f"end-of-episode effect: median {df['end_effect'].median():.2f}%, max {df['end_effect'].max():.2f}%")
    print("\nlargest gaps of the best rule:")
    print(df.sort_values("gap_best", ascending=False).head(8)[["cell", *FACTORS, "optimum", "failures", "gap_single", "gap_two", "gap_best"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if len(df) < len(CELLS):
        return

    # contrasts of the full factorial
    code = np.array([[1 if b == "1" else -1 for b in bits] for bits in df["cell"]])       # (64, 6)
    terms = [c for r in range(1, len(FACTORS) + 1) for c in itertools.combinations(range(len(FACTORS)), r)]
    out = []
    for name in RESP:
        y = df[f"gap_{name}"].to_numpy()
        eff = {c: 2 * (code[:, list(c)].prod(axis=1) * y).mean() for c in terms}
        se = float(np.sqrt(np.mean([e ** 2 for c, e in eff.items() if len(c) >= 3])))
        for c, e in eff.items():
            if len(c) <= 2:
                out.append({"response": f"gap_{name}", "term": " x ".join(FACTORS[i] for i in c), "order": len(c),
                            "effect": e, "se": se, "ratio": e / se})
    eff = pd.DataFrame(out)
    eff.to_csv("results/sweep_k2_effects.csv", index=False)
    for name in RESP:
        sub = eff[eff["response"] == f"gap_{name}"]
        print(f"\neffects on the gap of the {name} rule (percentage points; standard error {sub['se'].iloc[0]:.3f}):")
        show = sub[(sub["order"] == 1) | (sub["ratio"].abs() >= 2)].sort_values("effect", key=np.abs, ascending=False)
        print(show[["term", "effect", "ratio"]].to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


if __name__ == "__main__":
    main()
