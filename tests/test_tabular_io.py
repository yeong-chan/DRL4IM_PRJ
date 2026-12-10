"""Tabular agents can be saved and reloaded; a retrained table equals the saved run."""
import numpy as np
import pandas as pd
import pytest

from agents.tabular import TabularAgent, TabularConfig
from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from simulator.registry import RESULTS

SAVED_TABLE = RESULTS / "sarsa_b10_cpp_A_s2" / "q_table.npz"


def test_tabular_retrain_save_load_reproduces(tmp_path):
    sc = SCENARIOS["cpp_A"]
    a = TabularAgent(sc, TabularConfig(algo="qlearning", n_bins=5, episodes=5000, seed=1))
    a.train()
    a.save(tmp_path / "q_table.npz")
    b = TabularAgent(sc, TabularConfig(algo="qlearning", n_bins=5, seed=1))
    b.load(tmp_path / "q_table.npz")
    got = evaluate(sc, b, n_episodes=20)
    saved = pd.read_csv("results/qlearning_b5_cpp_A_s1/eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)


@pytest.mark.skipif(not SAVED_TABLE.exists(), reason="no saved Q table: run python -m simulator.warm first")
def test_registry_loads_saved_table():
    from simulator.registry import load_learned, scan_runs
    assert any(r.folder == "sarsa_b10_cpp_A_s2" and r.family == "tabular" for r in scan_runs())
    agent = load_learned(RESULTS, "sarsa_b10_cpp_A_s2")
    got = evaluate(SCENARIOS["cpp_A"], agent, n_episodes=20)
    saved = pd.read_csv("results/sarsa_b10_cpp_A_s2/eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)
