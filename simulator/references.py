"""Numbers to check a run against: the saved evaluation of exactly that policy, and the value in the report.

saved   mean cost rate of the policy's saved eval.csv (the same 1000 test episodes the Batch mode runs)
report  the value quoted in README.md (for DDQN the mean over 5 training seeds) or, for the paper's fixed
        rules, the value printed in the paper
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cbm.config import Scenario

from .registry import parse_run_name, saved_mean

# README.md, "Cost rate by scenario" (1000 test episodes; DDQN: mean and SD over 5 training seeds).
README_TABLE = {
    "cpp_A": {"dp:finite": 5.061, "rule:blind": 5.066, "ddqn": (5.217, 0.174), "ddqn-v2": (5.072, 0.005)},
    "cpp_B": {"dp:finite": 6.798, "rule:blind": 6.802, "ddqn": (7.013, 0.216), "ddqn-v2": (6.807, 0.004)},
    "gp_K2": {"dp:finite": 6.884, "rule:blind": 6.892, "ddqn": (7.022, 0.102), "ddqn-v2": (6.887, 0.002)},
    "gp_K4": {"rule:blind": 11.451, "ddqn": (12.560, 0.596), "ddqn-v2": (11.456, 0.008)},
    "gp_K6s": {"rule:blind": 5.252, "ddqn-base": (6.970, 1.738), "ddqn-v2": (5.279, 0.020)},
}
SEEDS_NOTE = "README · mean ± SD over 5 training seeds"
PAPER_NOTE = "Paper value; for a–d the validation subtracts the first replacement round"


def _paper_values(results: Path) -> dict:
    p = Path(results) / "e0_validation.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    return {(r.scenario, r.baseline[0]): float(r.paper) for r in d.itertuples()}


def _saved_folder(key: str, sc: Scenario) -> str | None:
    kind, _, arg = key.partition(":")
    if kind == "dp":
        return f"dp-{arg}_{sc.name}_s0"
    if kind == "rule":
        name, _, base = arg.partition("@")
        if name.startswith("cd-f"):
            return None
        if base:
            return f"cross-rule_{sc.name}_s0" if name == "blind" else None
        return f"rule-{name}_{sc.name}_s0"
    if kind == "tree":
        depth, _, source = arg.partition(":")
        return f"tree{depth}-{source}"
    if kind == "run":
        parsed = parse_run_name(arg)
        if parsed is None:
            return None
        method, train_sc, seed = parsed
        return arg if train_sc == sc.name else f"cross-{method}_{sc.name}_s{seed}"
    return None


def reference_values(results: Path, sc: Scenario, keys: list[str]) -> dict[str, dict]:
    results = Path(results)
    table = README_TABLE.get(sc.name, {})
    paper = None
    out = {}
    for key in keys:
        r = {"saved": None, "saved_from": None, "report": None, "report_note": None}
        folder = _saved_folder(key, sc)
        if folder and (results / folder / "eval.csv").exists():
            r["saved"], r["saved_from"] = saved_mean(str(results / folder / "eval.csv")), folder
        if key.startswith("rule:cd-f"):
            p = results / f"heuristic_cd_opportunistic_f{key[9:]}_{sc.name}.json"
            if p.exists():
                r["saved"], r["saved_from"] = json.loads(p.read_text()).get("test_cost_rate"), p.name
        if key in table:
            r["report"], r["report_note"] = table[key], "README"
        elif key.startswith("run:"):
            method, train_sc, _ = parse_run_name(key[4:]) or (None, None, None)
            if train_sc == sc.name and method in table:
                r["report"], r["report_note"] = table[method][0], SEEDS_NOTE
        elif key.startswith("paper:"):
            paper = paper if paper is not None else _paper_values(results)
            if (sc.name, key[6]) in paper:
                r["report"], r["report_note"] = paper[(sc.name, key[6])], PAPER_NOTE
        out[key] = r
    return out
