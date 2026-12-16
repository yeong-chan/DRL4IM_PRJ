"""One preset per experiment of the project, plus the three demo scenes.

A preset fixes the scenarios to choose from, the methods put on the lines, and a few view options.
Method templates: {sc} = the current scenario, {base} = the scenario an E12 machine was perturbed from;
"a|b" takes the first alternative that exists. Keys that do not resolve for a scenario are dropped.
"""
from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

from cbm.config import SCENARIOS
from cbm.variants import CELLS, FACTORS, LEVELS, PERTURBATIONS

from .registry import RESULTS, _perturbation_base, resolve_key

MAIN = ["cpp_A", "cpp_B", "gp_K2", "gp_K4", "gp_K6s"]
PAPER_K2 = ["cpp_A", "cpp_B", "gp_K2"]
CALENDAR = ["gp_K2s_cal4", "gp_K2s_cal2", "gp_K2s_cal8", "gp_K6s_cal2", "gp_K6s_cal4", "gp_K6s_cal8"]
CAP = ["gp_K2s_cap1", "cpp_B_cap1", "gp_K2_cap1", "gp_K6s_cap1", "gp_K6s_cap2", "gp_K6s_cap3"]
E12 = ["gp_K4_rate130"] + [f"{b}_{p}" for b in ("gp_K4", "gp_K6s") for p in PERTURBATIONS if f"{b}_{p}" != "gp_K4_rate130"]
E19 = ["cpp_A", "cpp_B", "gp_K2", "gp_K4", "gp_K6s", "cpp_B_cap1", "gp_K2_cap1", "gp_K2s", "gp_K2s_cap1",
       "gp_K2s_cal2", "gp_K2s_cal4", "gp_K2s_cal8", "gp_K6s_cal2", "gp_K6s_cal4", "gp_K6s_cal8",
       "gp_K6s_cap1", "gp_K6s_cap2", "gp_K6s_cap3"]
# E23, E34: a replacement stops the machine for 2 or 4 of the 10 time units, with and without a calendar
STOP_CAL = ["gp_K2s_cal4_rt4", "gp_K2s_cal4_rt2", "gp_K2s_cal8_rt2", "gp_K2s_cal8_rt4", "gp_K2_cal4_rt2",
            "gp_K2_cal4_rt4", "gp_K2_rt2", "gp_K2_rt4"]


def _e11_default(results: Path = RESULTS) -> str:
    """The sweep cell where a single threshold per component is furthest from the optimum."""
    p = Path(results) / "sweep_k2.csv"
    if not p.exists():
        return "f2_000000"
    d = pd.read_csv(p, dtype={"cell": str})
    return f"f2_{d.loc[d['gap_single'].idxmax(), 'cell']}"


def _p(pid, title, question, scenarios, methods, *, group="experiment", hotkey=None, scenario=None, panels=(),
       **options):
    opts = {"explain": False, "pause_on_decision": False, "focus": None, "mode": "live", "factor_pills": False,
            "seed": None}   # seed: the live episode the preset opens on (None: 10000, the first test episode)
    opts.update(options)
    return {"id": pid, "group": group, "hotkey": hotkey, "title": title, "question": question,
            "scenarios": list(scenarios), "scenario": scenario if scenario is not None else scenarios[0], "methods": list(methods),
            "options": opts, "panels": list(panels)}


# Scenes 2 and 3: the condition of E23 where DDQN beats the best rule with the same information (3 calendar groups)
_SCENE2 = ["dp:finite", "rule:phase2", "rule:phase3", "run:ddqn-v2_{sc}_s0"]

PRESETS = [
    _p("scene1", {"en": "Same shocks, side by side", "ko": "같은 충격, 나란히"},
       {"en": "Every line meets exactly the same shocks. How far apart do the methods end up?",
        "ko": "모든 라인이 똑같은 충격을 받는다. 방법들의 비용은 얼마나 벌어지는가?"},
       ["cpp_A"], ["dp:finite", "rule:blind", "run:ddqn-v2_{sc}_s0", "run:ddqn_{sc}_s0", "paper:e"],
       group="scene", hotkey="1"),
    _p("scene2", {"en": "Where RL wins: a stop on a calendar", "ko": "RL이 앞서는 조건: calendar 위의 교체 정지"},
       {"en": "A replacement stops the machine for 4 of the 10 hours, and downtime costs 4 times more at peak. "
              "The best rule with the same information falls behind.",
        "ko": "교체하면 설비가 10시간 중 4시간 멈추고, peak 구간의 다운타임 비용은 4배다. "
              "같은 정보를 가진 최선의 규칙도 뒤처진다."},
       ["gp_K2s_cal4_rt4"], _SCENE2, group="scene", hotkey="2", seed=10025),
    _p("scene3", {"en": "Why did it replace?", "ko": "왜 교체했나?"},
       {"en": "At every replacement, see what each method expected each action to cost.",
        "ko": "교체가 일어날 때마다, 각 방법이 행동별로 예상한 비용을 본다."},
       ["gp_K2s_cal4_rt4"], _SCENE2, group="scene", hotkey="3", explain=True, pause_on_decision=True,
       focus="run:ddqn-v2_{sc}_s0", seed=10010),
    _p("e0", {"en": "E0 · Paper baselines", "ko": "E0 · 논문 고정 규칙"},
       {"en": "Does the simulator reproduce the paper's fixed rules?",
        "ko": "시뮬레이터가 논문의 고정 규칙 결과를 재현하는가?"},
       PAPER_K2, ["paper:a", "paper:b", "paper:c", "paper:d", "paper:e"]),
    _p("e1", {"en": "E1–E2 · Tuned threshold rules", "ko": "E1–E2 · 튜닝된 임계값 규칙"},
       {"en": "What does a second threshold level add to a tuned rule?",
        "ko": "튜닝된 규칙에 두 번째 임계값 단계를 더하면 무엇이 달라지는가?"},
       MAIN, ["rule:single", "rule:two", "paper:e"]),
    _p("e3", {"en": "E3, E18 · Tabular agents", "ko": "E3, E18 · Tabular 에이전트"},
       {"en": "How do MC control, SARSA and Q-learning do with 5, 10 and 20 bins per component?",
        "ko": "MC control, SARSA, Q-learning은 부품당 bin 5·10·20개에서 어떤가?"},
       ["cpp_A"], ["dp:finite", "run:qlearning_b5_{sc}_s1", "run:sarsa_b5_{sc}_s1", "run:mc_b5_{sc}_s1",
                   "run:qlearning_b10_{sc}_s1", "run:qlearning_b20_{sc}_s1"]),
    _p("e4", {"en": "E4 · DQN vs DDQN", "ko": "E4 · DQN vs DDQN"},
       {"en": "Base DQN against base DDQN, two training seeds each.",
        "ko": "Base DQN과 base DDQN, 학습 seed 2개씩."},
       PAPER_K2, ["run:dqn_{sc}_s0", "run:ddqn_{sc}_s0", "run:dqn_{sc}_s1", "run:ddqn_{sc}_s1"]),
    _p("e5", {"en": "E5, E8 · Cost vs failures", "ko": "E5, E8 · 비용 vs 고장"},
       {"en": "With a penalty per system failure, does Multi-Critic DDQN follow the rules' cost–failure trade-off?",
        "ko": "시스템 고장마다 penalty를 주면 Multi-Critic DDQN은 규칙의 비용–고장 trade-off를 따라가는가?"},
       ["gp_K4_fr"], ["run:mcddqn-f0-r0-v2_{sc}_s0", "run:mcddqn-f150-r0-v2_{sc}_s0", "run:mcddqn-f1000-r0-v2_{sc}_s0",
                      "rule:cd-f0", "rule:cd-f150", "rule:cd-f1000"], panels=["pareto"]),
    _p("e6", {"en": "E6 · Training refinements", "ko": "E6 · 학습 기법"},
       {"en": "Which refinement closes the gap to the rule: reward centering, dueling, learning-rate decay?",
        "ko": "규칙과의 격차를 줄이는 기법은 무엇인가: reward centering, dueling, learning-rate decay?"},
       ["cpp_A", "gp_K4"], ["rule:blind", "run:ddqn-ab-base_{sc}_s0", "run:ddqn-ab-ctr_{sc}_s0",
                            "run:ddqn-ab-duel_{sc}_s0", "run:ddqn-ab-lr_{sc}_s0", "run:ddqn-ab-all_{sc}_s0"]),
    _p("e7", {"en": "E7 · Main comparison", "ko": "E7 · 주요 비교"},
       {"en": "Optimum, tuned rule, base and refined DDQN on every main scenario.",
        "ko": "주요 시나리오별 최적해, 튜닝된 규칙, base·refined DDQN."},
       MAIN, ["dp:finite", "rule:blind", "run:ddqn_{sc}_s0|run:ddqn-base_{sc}_s0", "run:ddqn-v2_{sc}_s0"]),
    _p("e9", {"en": "E9 · Six components", "ko": "E9 · 6부품"},
       {"en": "Six heterogeneous components with a set-up cost per maintenance visit.",
        "ko": "정비 방문마다 셋업 비용이 드는 이질적인 6개 부품."},
       ["gp_K6s"], ["rule:blind", "rule:single", "run:ddqn-base_{sc}_s0", "run:ddqn-v2_{sc}_s0",
                    "run:ddqn-v2L_{sc}_s0"]),
    _p("e10", {"en": "E10 · Exact optimum", "ko": "E10 · 정확한 최적해"},
       {"en": "How far are the tuned rule and DDQN from the exact optimum?",
        "ko": "튜닝된 규칙과 DDQN은 정확한 최적해에서 얼마나 떨어져 있는가?"},
       PAPER_K2, ["dp:finite", "dp:stationary", "rule:blind", "run:ddqn-v2_{sc}_s0"]),
    _p("e11", {"en": "E11 · Condition sweep", "ko": "E11 · 조건 sweep"},
       {"en": "Which machine conditions push a single threshold away from the optimum?",
        "ko": "어떤 설비 조건에서 단일 임계값 규칙이 최적해에서 멀어지는가?"},
       [f"f2_{b}" for b in CELLS], ["dp:finite", "rule:single", "rule:two"], scenario=_e11_default(),
       factor_pills=[{"name": f, "low": LEVELS[f][0], "high": LEVELS[f][1]} for f in FACTORS]),
    _p("e12", {"en": "E12 · Wrong degradation model", "ko": "E12 · 틀린 열화 모델"},
       {"en": "The machine degrades differently from the model the policies were obtained on. What do they lose?",
        "ko": "설비가 정책을 얻은 모델과 다르게 열화된다. 정책은 얼마나 손해를 보는가?"},
       E12, ["rule:blind@{base}", "run:ddqn-v2_{base}_s0", "rule:blind"]),
    _p("e13", {"en": "E13 · Production calendar", "ko": "E13 · Production calendar"},
       {"en": "Downtime costs more in peak intervals. What does knowing the calendar add?",
        "ko": "peak 구간의 다운타임 비용이 더 크다. calendar를 알면 무엇이 달라지는가?"},
       CALENDAR, ["dp:finite", "rule:blind", "rule:phase2", "run:ddqn-v2_{sc}_s0", "run:ddqn-v2_{sc}_blind_s0"]),
    _p("e14", {"en": "E14 · Replacement cap", "ko": "E14 · 교체 상한"},
       {"en": "At most m components can be replaced at one inspection.",
        "ko": "한 번의 점검에서 교체할 수 있는 부품은 최대 m개다."},
       CAP, ["dp:finite", "rule:blind", "rule:advance", "run:ddqn-v2_{sc}_s0"]),
    _p("e15", {"en": "E15 · Rules read off policies", "ko": "E15 · 정책에서 읽은 규칙"},
       {"en": "What rule does a learned or optimal policy amount to? Shallow trees against their source.",
        "ko": "학습된 정책이나 최적 정책은 어떤 규칙으로 요약되는가? 얕은 tree와 원래 정책 비교."},
       ["gp_K2s_cap1", "cpp_A", "gp_K2_cap1", "gp_K2s_cal4", "gp_K6s", "gp_K6s_cap2", "gp_K6s_cal4"],
       ["run:ddqn-v2_{sc}_s0", "tree:1:ddqn-v2_{sc}_s0", "tree:3:ddqn-v2_{sc}_s0", "dp:finite", "tree:3:dp_{sc}_s0"]),
    _p("e16", {"en": "E16 · Cost of obtaining a policy", "ko": "E16 · 정책을 얻는 비용"},
       {"en": "How many simulated steps did tuning a rule and training DDQN take?",
        "ko": "규칙 튜닝과 DDQN 학습에 시뮬레이션 스텝이 얼마나 들었는가?"},
       [], [], group="info", scenario="", panels=["acquisition"]),
    _p("e17", {"en": "E17 · Q overestimation", "ko": "E17 · Q 과대추정"},
       {"en": "Do DQN's Q-values promise less cost than its policy earns, more than DDQN's do?",
        "ko": "DQN의 Q값은 실제보다 적은 비용을 약속하는가? DDQN보다 더 그런가?"},
       PAPER_K2, ["run:dqn_{sc}_s0", "run:ddqn_{sc}_s0", "run:dqn_{sc}_s1", "run:ddqn_{sc}_s1"],
       panels=["qbias"], mode="batch"),
    _p("e19", {"en": "E19 · Parity and tail", "ko": "E19 · 동등성과 꼬리"},
       {"en": "Is refined DDQN equivalent to the best reference within ±1%, also in the worst episodes?",
        "ko": "refined DDQN은 최선의 기준과 ±1% 안에서 동등한가? 최악의 에피소드에서도?"},
       E19, ["dp:finite", "rule:blind", "run:ddqn-v2_{sc}_s0"], panels=["tail"], mode="batch"),
    _p("e23", {"en": "E23, E34 · Stop and calendar", "ko": "E23, E34 · 교체 정지와 calendar"},
       {"en": "A replacement stops the machine, and downtime costs more at peak. Can a rule with the same "
              "information keep up with DDQN?",
        "ko": "교체하면 설비가 멈추고, peak 구간의 다운타임 비용이 더 크다. 같은 정보를 가진 규칙이 DDQN을 따라가는가?"},
       STOP_CAL, ["dp:finite", "rule:blind", "rule:phase2", "rule:phase3", "run:ddqn-v2_{sc}_s0"]),
]
_BY_ID = {p["id"]: p for p in PRESETS}


def preset(pid: str) -> dict:
    return _BY_ID[pid]


@functools.lru_cache(maxsize=1024)
def _methods_for(pid: str, scenario: str, results: str) -> tuple[str, ...]:
    p, sc = _BY_ID[pid], SCENARIOS[scenario]
    base = _perturbation_base(scenario) or ""
    out = []
    for template in p["methods"]:
        for alt in template.split("|"):
            key = alt.format(sc=scenario, base=base)
            if key not in out and resolve_key(key, sc, Path(results)):
                out.append(key)
                break
    return tuple(out[:6])


def methods_for(p: dict, scenario: str, results: Path = RESULTS) -> list[str]:
    """The preset's methods for this scenario: templates filled in, missing ones dropped, at most 6."""
    return list(_methods_for(p["id"], scenario, str(results)))


def focus_for(p: dict, scenario: str) -> str | None:
    f = p["options"]["focus"]
    return f.format(sc=scenario, base=_perturbation_base(scenario) or "") if f else None


def public_presets() -> list[dict]:
    return [{k: v for k, v in p.items() if k != "methods"} for p in PRESETS]


def dp_scenarios() -> list[str]:
    """Every two-component scenario on which some preset shows the exact optimum."""
    out = []
    for p in PRESETS:
        if any(t.startswith("dp:") for t in p["methods"]):
            out += [s for s in p["scenarios"] if SCENARIOS[s].K == 2 and s not in out]
    return out
