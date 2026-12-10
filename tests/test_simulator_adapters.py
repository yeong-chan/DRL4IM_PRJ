"""Method adapters: one interface (act + explain) for every kind of policy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cbm.config import SCENARIOS
from cbm.env import CBMEnv
from cbm.metrics import evaluate
from policies.threshold import Opportunistic
from simulator.adapters import ConditionTree, Method, blind_view
from simulator.registry import RESULTS, load_learned


def test_tree_reproduces_saved_eval():
    sc = SCENARIOS["gp_K2s_cap1"]
    rec = json.loads(Path("results/rules_ddqn-v2_gp_K2s_cap1_s0.json").read_text())
    m = Method("tree:3:ddqn-v2_gp_K2s_cap1_s0", "t", "tree", ConditionTree(sc, rec["trees"]["3"]["replace_when"]), sc)
    got = evaluate(sc, m, n_episodes=20)
    saved = pd.read_csv("results/tree3-ddqn-v2_gp_K2s_cap1_s0/eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)


def test_rule_explain_reasons():
    sc = SCENARIOS["cpp_A"]
    rule = Opportunistic([0.55, 0.55], [0.7, 0.7])
    m = Method("rule:two", "r", "rule", rule, sc)
    m.bind(sc)
    obs = np.array([1, 1, 0.72, 0.60], np.float32)      # C1 above theta_U, C2 above theta_L only
    e = m.explain(obs)
    assert e["visit"] and e["reasons"] == ["trigger", "opportunistic"] and e["chosen"] == m.act(obs) == 3


def test_q_explain_top8_keeps_chosen():
    sc = SCENARIOS["gp_K6s"]
    m = Method("run:ddqn-v2_gp_K6s_s0", "d", "dqn", load_learned(RESULTS, "ddqn-v2_gp_K6s_s0"), sc)
    obs, _ = CBMEnv(sc).reset(seed=1)
    e = m.explain(obs)
    assert e["type"] == "q" and len(e["actions"]) == 8 and e["chosen"] in [x["a"] for x in e["actions"]]
    assert e["units"] == "relative"


def test_blind_view_runs_blind_agent_on_calendar_scenario():
    sc = SCENARIOS["gp_K2s_cal4"]
    agent = load_learned(RESULTS, "ddqn-v2_gp_K2s_cal4_blind_s0")
    m = Method("run:ddqn-v2_gp_K2s_cal4_blind_s0", "b", "dqn", agent, sc, view=blind_view(2))
    got = evaluate(sc, m, n_episodes=10)
    saved = pd.read_csv("results/ddqn-v2_gp_K2s_cal4_blind_s0/eval.csv").head(10)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)
