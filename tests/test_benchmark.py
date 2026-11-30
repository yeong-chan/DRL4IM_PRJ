"""Tests for the dynamic-programming benchmark and for reproducibility of saved results."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.metrics import evaluate
from policies.fixed import ReplaceFailed
from policies.threshold import Opportunistic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return GridModel(SCENARIOS["cpp_A"], n=12, n_paths=3000, seed=1)


def test_transition_rows_are_distributions(model):
    rows = model.P[~model.down]
    assert np.allclose(rows.sum(axis=1), 1.0, atol=1e-5)
    assert (model.dt >= 0).all() and (model.dt <= model.sc.tau).all()
    # more degradation at the start cannot make failure less likely (same paths for every node)
    new, worn = 0, int(np.array([model.n - 1, model.n - 1]) @ model.base)
    assert model.pf[worn] >= model.pf[new]


def test_leaving_a_failed_component_keeps_the_machine_down(model):
    failed_state = int(np.array([model.n + 1, 0]) @ model.base)
    assert model.down[failed_state]
    W = model._W(np.zeros(model.S))
    assert W[failed_state] == pytest.approx(model.sc.c_D * model.sc.tau)


def test_dp_policy_is_consistent_with_the_simulator(model):
    sc = model.sc
    Wf, total = model.solve_finite()
    df = evaluate(sc, DPPolicy(model, Wf), n_episodes=150, seed=20_000)
    # the value computed on the grid and the cost of that policy in the simulator agree within a few percent
    assert df["cost_rate"].mean() == pytest.approx(model.cost_rate(total), rel=0.04)
    # and the policy is far better than replacing only failed components
    assert df["cost_rate"].mean() < evaluate(sc, ReplaceFailed(), n_episodes=150, seed=20_000)["cost_rate"].mean() - 0.5


def test_stationary_solutions_choose_the_same_actions(model):
    Wd = model.solve_discounted(0.99)
    Wa, gain = model.solve_average()
    act = lambda W: (model.repl_cost[None, :] + W[model.post]).argmin(axis=1)
    assert (act(Wd) == act(Wa)).mean() > 0.97
    assert gain > 0


def test_mid_episode_policy_is_the_stationary_one(model):
    Wf, _ = model.solve_finite()
    Wm = model.mid_cycle(Wf)
    Wa, _ = model.solve_average()
    assert Wm.shape == (1, model.S)                      # no calendar: one row
    act = lambda W: (model.repl_cost[None, :] + W[model.post]).argmin(axis=1)
    assert (act(Wm[0]) == act(Wa)).mean() > 0.97
    pol = DPPolicy(model, Wm, periodic=True)             # the same row at every step
    pol.t = 7
    obs = np.array([1, 1, 0.5, 0.9], np.float32)
    q7 = pol.q_values(obs)
    pol.t = 93
    assert np.array_equal(q7, pol.q_values(obs))


def test_step_dependent_policy_restarts_with_each_episode(model):
    Wf, _ = model.solve_finite()
    pol = DPPolicy(model, Wf)
    a = evaluate(model.sc, pol, n_episodes=3, seed=30_000)
    b = evaluate(model.sc, pol, n_episodes=3, seed=30_000)
    assert a.equals(b)


# ---------------------------------------------------------------- saved results still reproduce
@pytest.mark.parametrize("scenario", ["gp_K4", "gp_K6s"])
def test_saved_heuristic_rows_reproduce(scenario):
    """The grid winner stored in results/ must give the same per-episode numbers with today's code."""
    from policies.tuning import load_grid
    path = ROOT / "results" / f"heuristic_best_opportunistic_{scenario}.csv"
    if not path.exists():
        pytest.skip("saved results not available")
    grid = load_grid(ROOT / "results" / f"heuristic_grid_{scenario}.csv")
    best = grid[grid["family"] == "opportunistic"].sort_values("cost_rate").iloc[0]
    now = evaluate(SCENARIOS[scenario], Opportunistic(*best["params"]), n_episodes=10)
    assert np.allclose(pd.read_csv(path)["cost_rate"].iloc[:10], now["cost_rate"])


@pytest.mark.parametrize("run", ["ddqn-v2_gp_K4_s0", "ddqn-v2_gp_K6s_s0", "ddqn-v2_cpp_A_s0"])
def test_saved_agent_rows_reproduce(run):
    from scripts.train_dqn import load_agent
    run_dir = ROOT / "results" / run
    if not (run_dir / "config.json").exists():
        pytest.skip("saved run not available")
    agent = load_agent(run_dir)
    saved = pd.read_csv(run_dir / "eval.csv")
    now = evaluate(agent.sc, agent, n_episodes=10)
    assert np.allclose(saved["cost_rate"].iloc[:10], now["cost_rate"])
