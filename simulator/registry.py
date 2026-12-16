"""What the simulator can run: trained runs found in results/, and method keys turned into policies.

A run folder is results/<method>_<scenario>_s<seed>, as written by scripts/train_dqn.py and
scripts/train_tabular.py. Runs made before config.json existed (the base dqn / ddqn / mcddqn runs)
get their configuration from the folder name and the defaults they were trained with.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

import cbm  # noqa: F401  (registers the variant scenarios)
from agents.dqn import DQNAgent, DQNConfig
from agents.multicritic import MultiCriticAgent
from agents.tabular import TabularAgent, TabularConfig
from cbm.config import SCENARIOS, Scenario
from cbm.env import action_to_vec
from policies.fixed import Constant, paper_baselines
from policies.threshold import Opportunistic
from scripts.extract_rules import rule_from_record

from .adapters import ConditionTree, Method, blind_view
from .dpcache import dp_policy, is_cached
from .labels import scenario_label

RESULTS = Path("results")

_DQN = re.compile(r"^(dqn|ddqn)(-(?P<tag>.+))?$")
_MC = re.compile(r"^mc(?P<base>dqn|ddqn)-f(?P<f>[\d.]+)-r(?P<r>[\d.]+)(-(?P<tag>.+))?$")
_TAB = re.compile(r"^(?P<algo>mc|sarsa|qlearning)_b(?P<bins>\d+)$")
_TAB_NAMES = {"mc": "MC control", "sarsa": "SARSA", "qlearning": "Q-learning"}


@dataclass(frozen=True)
class RunInfo:
    folder: str
    method: str
    scenario: str
    seed: int
    family: str      # "dqn" | "multicritic" | "tabular"
    algo: str        # display name of the algorithm
    tag: str         # "base", "v2", "ab-ctr", ...
    has_config: bool


def parse_run_name(folder: str) -> tuple[str, str, int] | None:
    """'<method>_<scenario>_s<seed>' -> (method, scenario, seed); the scenario is the longest known suffix."""
    m = re.fullmatch(r"(.+)_s(\d+)", folder)
    if not m:
        return None
    stem, seed = m[1], int(m[2])
    parts = stem.split("_")
    for i in range(1, len(parts)):
        sc = "_".join(parts[i:])
        if sc in SCENARIOS:
            return "_".join(parts[:i]), sc, seed
    return None


def classify(method: str) -> tuple[str, str, str] | None:
    """Method name -> (family, algo, tag), or None if it is not a learned method."""
    if m := _DQN.fullmatch(method):
        return "dqn", m[1].upper(), m["tag"] or "base"
    if m := _MC.fullmatch(method):
        return "multicritic", f"Multi-Critic {m['base'].upper()}", m["tag"] or "base"
    if m := _TAB.fullmatch(method):
        return "tabular", _TAB_NAMES[m["algo"]], f"{m['bins']} bins"
    return None


def scan_runs(results: Path = RESULTS) -> list[RunInfo]:
    """Every learned run with saved weights (q.pt) or a saved table (q_table.npz)."""
    out = []
    for d in sorted(Path(results).iterdir()):
        if not d.is_dir():
            continue
        parsed = parse_run_name(d.name)
        if parsed is None:
            continue
        method, sc, seed = parsed
        kind = classify(method)
        if kind is None:
            continue
        family, algo, tag = kind
        if not (d / ("q_table.npz" if family == "tabular" else "q.pt")).exists():
            continue
        out.append(RunInfo(d.name, method, sc, seed, family, algo, tag, (d / "config.json").exists()))
    return out


def run_meta(results: Path, folder: str) -> dict:
    """config.json of a run, or the configuration inferred from its name for the early base runs."""
    path = Path(results) / folder / "config.json"
    if path.exists():
        return json.loads(path.read_text())
    parsed = parse_run_name(folder)
    if parsed is None:
        raise ValueError(f"{folder}: not a run folder")
    method, sc_name, seed = parsed
    sc = SCENARIOS[sc_name]
    if m := _DQN.fullmatch(method):
        if m["tag"]:
            raise ValueError(f"{folder}: no config.json and a tagged method; cannot infer its settings")
        cfg = DQNConfig(double=m[1] == "ddqn", seed=seed)
        return {"scenario": sc_name, "multicritic": False, "w": None, "cfg": asdict(cfg)}
    if m := _MC.fullmatch(method):
        if m["tag"]:
            raise ValueError(f"{folder}: no config.json and a tagged method; cannot infer its settings")
        cfg = DQNConfig(double=m["base"] == "ddqn", seed=seed)
        w = [float(sc.c_D), 1.0, float(m["f"]), float(m["r"])]
        return {"scenario": sc_name, "multicritic": True, "w": w, "cfg": asdict(cfg)}
    if m := _TAB.fullmatch(method):
        return {"scenario": sc_name, "tabular": True,
                "cfg": asdict(TabularConfig(algo=m["algo"], n_bins=int(m["bins"]), seed=seed))}
    raise ValueError(f"{folder}: no config.json and the method name is not one with known defaults")


def load_learned(results: Path, folder: str):
    """A trained agent ready to act: DQNAgent, MultiCriticAgent or TabularAgent."""
    meta = run_meta(results, folder)
    sc = SCENARIOS[meta["scenario"]]
    d = Path(results) / folder
    if meta.get("tabular"):
        agent = TabularAgent(sc, TabularConfig(**meta["cfg"]))
        agent.load(d / "q_table.npz")
        return agent
    cfg = DQNConfig(**meta["cfg"])
    agent = MultiCriticAgent(sc, cfg, meta["w"]) if meta["multicritic"] else DQNAgent(sc, cfg)
    agent.load(d / "q.pt")
    return agent


# ---------------------------------------------------------------------------------------------------------
# Method keys: what a line of the simulator runs (see docs/superpowers/plans/2026-12-10-interactive-simulator.md)
#   dp:finite | dp:stationary            exact optimum (K = 2)
#   paper:a .. paper:e                   the paper's fixed rules
#   rule:<name>[@<base>]                 tuned rule from results/headroom_<scenario or base>.json
#   rule:cd-f<f>                         rule tuned with failure penalty f (results/heuristic_cd_opportunistic_*)
#   tree:<depth>:<source>                tree read off a policy (results/rules_<source>.json)
#   run:<folder>                         learned run in results/
#   upload:<id>                          uploaded model (<upload_dir>/<id>/q.pt + config.json)
# ---------------------------------------------------------------------------------------------------------
PAPER_LABELS = {"a": "do nothing", "b": "replace C1", "c": "replace C2", "d": "replace all", "e": "replace failed"}
RULE_LABELS = {"single": "single threshold", "two": "two-level", "phase2": "peak/off-peak",
               "phase3": "3 calendar groups", "advance": "with advance"}


def over_cap(policy, sc: Scenario) -> bool:
    """A constant rule that replaces more components than sc's cap allows (paper d on a capped machine)."""
    return (isinstance(policy, Constant) and sc.max_replacements is not None
            and int(action_to_vec(policy.action, sc.K).sum()) > sc.max_replacements)


def compatibility(train_sc: Scenario, sc: Scenario, tabular: bool = False) -> tuple[bool, str | None, bool]:
    """Can a model trained on train_sc act on sc? -> (ok, reason, needs the calendar-blind view)."""
    if tabular and (sc.max_replacements is not None or sc.c_D_profile):
        return False, "tabular_plain_only", False
    if train_sc.K != sc.K:
        return False, "obs_dim", False
    blind = (not train_sc.show_calendar and sc.show_calendar and bool(sc.c_D_profile)
             and train_sc.c_D_profile == sc.c_D_profile and train_sc.obs_dim == 2 * sc.K)
    if train_sc.obs_dim != sc.obs_dim and not blind:
        return False, "obs_dim", False
    if tuple(train_sc.actions) != tuple(sc.actions):
        return False, "actions", False
    return True, None, blind


def run_label(info: RunInfo) -> str:
    if info.family == "tabular":
        return f"{info.algo} · {info.tag} · s{info.seed}"
    name = info.algo + (f"-{info.tag}" if info.tag != "base" else "")
    if info.family == "multicritic":
        m = _MC.fullmatch(info.method)
        extra = f" · f{m['f']}" + (f" · r{m['r']}" if float(m["r"]) else "")
        return f"{name}{extra} · s{info.seed}"
    return f"{name} · s{info.seed}"


@functools.lru_cache(maxsize=None)
def _scanned(results: str) -> dict[str, RunInfo]:
    return {r.folder: r for r in scan_runs(Path(results))}


@functools.lru_cache(maxsize=4096)
def saved_mean(path: str) -> float | None:
    p = Path(path)
    return float(pd.read_csv(p)["cost_rate"].mean()) if p.exists() else None


def _headroom(results: Path, name: str) -> dict:
    p = Path(results) / f"headroom_{name}.json"
    return json.loads(p.read_text())["policies"] if p.exists() else {}


def _perturbation_base(name: str) -> str | None:
    from cbm.variants import PERTURBATIONS
    for base in ("gp_K4", "gp_K6s"):
        if name.startswith(base + "_") and name[len(base) + 1:] in PERTURBATIONS:
            return base
    return None


def _rule_label(name: str, sc: Scenario, base: str | None = None) -> str:
    if base:
        return f"Tuned rule · tuned on {scenario_label(base)}"
    if name == "blind":
        return "Tuned rule" + (" · calendar-blind" if sc.c_D_profile else "")
    return f"Tuned rule · {RULE_LABELS.get(name, name)}"


def _tree_label(depth: str, source: str) -> str:
    parsed = parse_run_name(source)
    method, _, seed = parsed if parsed else (source, "", 0)
    if method == "dp":
        return f"Tree depth {depth} ← optimum"
    info = classify(method)
    src = (info[1] + (f"-{info[2]}" if info[2] != "base" else "")) if info else method
    return f"Tree depth {depth} ← {src} s{seed}"


def upload_label(meta: dict, uid: str) -> str:
    """Label of an uploaded model, e.g. "Uploaded DDQN · GP-4A · 3f2a9c01"."""
    algo = "DDQN" if meta["cfg"].get("double", True) else "DQN"
    return f"Uploaded {'Multi-Critic ' if meta.get('multicritic') else ''}{algo} · {scenario_label(meta['scenario'])} · {uid}"


def build_method(key: str, sc: Scenario, results: Path = RESULTS, upload_dir: Path | None = None) -> Method:
    """The policy behind a method key, ready for sc. KeyError: unknown or missing; ValueError: incompatible."""
    results = Path(results)
    kind, _, arg = key.partition(":")
    if kind == "dp":
        if sc.K != 2 or arg not in ("finite", "stationary"):
            raise KeyError(key)
        label = "Optimum (DP)" if arg == "finite" else "Optimum, stationary (DP)"
        return Method(key, label, "dp", dp_policy(sc, arg), sc)
    if kind == "paper":
        found = [p for name, p in paper_baselines(sc.K).items() if name.startswith(f"{arg}:")]
        if not found:
            raise KeyError(key)
        if over_cap(found[0], sc):
            raise ValueError(f"{key} replaces more components than the cap of {sc.max_replacements} allows")
        return Method(key, f"Paper {arg} · {PAPER_LABELS[arg]}", "paper", found[0], sc)
    if kind == "rule":
        if arg.startswith("cd-f"):
            p = results / f"heuristic_cd_opportunistic_f{arg[4:]}_{sc.name}.json"
            if not p.exists():
                raise KeyError(key)
            x = json.loads(p.read_text())["params"]
            K = sc.K
            return Method(key, f"Tuned rule · failure penalty {arg[4:]}", "rule", Opportunistic(x[:K], x[K:]), sc)
        name, _, base = arg.partition("@")
        rec = _headroom(results, base or sc.name).get(f"rule-{name}")
        if rec is None:
            raise KeyError(key)
        rule = rule_from_record(SCENARIOS[base] if base else sc, rec)
        return Method(key, _rule_label(name, sc, base or None), "rule", rule, sc)
    if kind == "tree":
        depth, _, source = arg.partition(":")
        p = results / f"rules_{source}.json"
        if not p.exists():
            raise KeyError(key)
        rec = json.loads(p.read_text())
        if rec["scenario"] != sc.name or depth not in rec["trees"]:
            raise KeyError(key)
        return Method(key, _tree_label(depth, source), "tree", ConditionTree(sc, rec["trees"][depth]["replace_when"]), sc)
    if kind in ("run", "upload"):
        root = results if kind == "run" else upload_dir
        if root is None or not (Path(root) / arg).is_dir():
            raise KeyError(key)
        meta = run_meta(root, arg)
        train_sc = SCENARIOS[meta["scenario"]]
        tabular = bool(meta.get("tabular"))
        ok, reason, needs_blind = compatibility(train_sc, sc, tabular)
        if not ok:
            raise ValueError(f"{key} cannot run on {sc.name}: {reason}")
        agent = load_learned(root, arg)
        family = "tabular" if tabular else ("multicritic" if meta["multicritic"] else "dqn")
        if kind == "run":
            info = _scanned(str(results)).get(arg)
            if info is None:
                raise KeyError(key)
            label = run_label(info)
        else:
            label = upload_label(meta, arg)
        return Method(key, label, family, agent, sc, view=blind_view(sc.K) if needs_blind else None,
                      trained_on=train_sc.name if train_sc.name != sc.name else None)
    raise KeyError(key)


def resolve_key(key: str, sc: Scenario, results: Path = RESULTS) -> bool:
    """True if the key's source exists and fits sc (the exact optimum is not solved for this check)."""
    if key.startswith("dp:"):
        return sc.K == 2 and key in ("dp:finite", "dp:stationary")
    try:
        build_method(key, sc, results)
        return True
    except (KeyError, ValueError, FileNotFoundError):
        return False


def method_catalog(sc: Scenario, results: Path = RESULTS, uploads: dict[str, dict] | None = None) -> list[dict]:
    """Everything that can be put on a line for sc, grouped for the Methods drawer."""
    results = Path(results)
    out = []

    def add(key, label, group, kind, compatible=True, reason=None, trained_on=None, seed=None, saved=None,
            algo=None, tag=None, **extra):
        out.append({"key": key, "label": label, "group": group, "kind": kind, "compatible": compatible,
                    "reason": reason, "trained_on": trained_on, "seed": seed, "saved_cost": saved,
                    "algo": algo, "tag": tag, **extra})

    if sc.K == 2:
        for kind_ in ("finite", "stationary"):
            add(f"dp:{kind_}", "Optimum (DP)" if kind_ == "finite" else "Optimum, stationary (DP)", "optimal", "dp",
                saved=saved_mean(str(results / f"dp-{kind_}_{sc.name}_s0" / "eval.csv")), cached=is_cached(sc.name))
    for name, policy in paper_baselines(sc.K).items():
        letter = name[0]
        capped = over_cap(policy, sc)
        add(f"paper:{letter}", f"Paper {letter} · {PAPER_LABELS[letter]}", "paper", "paper",
            compatible=not capped, reason="cap" if capped else None)
    head = _headroom(results, sc.name)
    for rname, rec in head.items():
        if rname.startswith("rule-"):
            n = rname[5:]
            add(f"rule:{n}", _rule_label(n, sc), "rules", "rule", saved=rec.get("cost_rate"))
    if not head:   # rules tuned with a failure penalty, only where no retuned rules exist (gp_K4_fr)
        for p in sorted(results.glob(f"heuristic_cd_opportunistic_f*_{sc.name}.json"),
                        key=lambda q: float(q.name.split("_f")[1].split("_")[0])):
            f = p.name[len("heuristic_cd_opportunistic_f"):-len(f"_{sc.name}.json")]
            add(f"rule:cd-f{f}", f"Tuned rule · failure penalty {f}", "rules", "rule",
                saved=json.loads(p.read_text()).get("test_cost_rate"))
    base = _perturbation_base(sc.name)
    if base and "rule-blind" in _headroom(results, base):
        add(f"rule:blind@{base}", _rule_label("blind", sc, base), "rules", "rule", trained_on=base,
            saved=saved_mean(str(results / f"cross-rule_{sc.name}_s0" / "eval.csv")))
    for p in sorted(results.glob("rules_*.json")):
        rec = json.loads(p.read_text())
        if rec.get("scenario") != sc.name:
            continue
        source = p.stem[len("rules_"):]
        for depth in sorted(rec["trees"], key=int):
            add(f"tree:{depth}:{source}", _tree_label(depth, source), "trees", "tree",
                saved=rec["trees"][depth].get("cost_rate"))
    for info in _scanned(str(results)).values():
        train_sc = SCENARIOS[info.scenario]
        ok, reason, _ = compatibility(train_sc, sc, info.family == "tabular")
        saved = saved_mean(str(results / info.folder / "eval.csv")) if info.scenario == sc.name else None
        add(f"run:{info.folder}", run_label(info), "learned", info.family, ok, reason,
            info.scenario if info.scenario != sc.name else None, info.seed, saved, info.algo, info.tag)
    for uid, u in (uploads or {}).items():
        ok, reason, _ = compatibility(SCENARIOS[u["scenario"]], sc)
        add(f"upload:{uid}", u["label"], "uploaded", u.get("family", "dqn"), ok, reason,
            u["scenario"] if u["scenario"] != sc.name else None)
    return out
