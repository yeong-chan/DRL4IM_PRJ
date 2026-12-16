"""DP cache: solved once, then rebuilt without the expensive simulation step."""
import numpy as np
import pandas as pd
import pytest

from cbm.config import SCENARIOS
from cbm.dp import GridModel
from cbm.metrics import evaluate
from simulator.dpcache import DPCacheCold, dp_policy, is_cached, shell_model, solve


@pytest.fixture(scope="module")
def tmp_cache(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("DRL4IM_SIM_CACHE", str(tmp_path_factory.mktemp("dpcache")))
    yield
    mp.undo()


def test_cold_cache_raises(tmp_cache):
    with pytest.raises(DPCacheCold):
        dp_policy(SCENARIOS["cpp_A"], "finite")


def test_shell_model_never_simulates(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("_simulate must not run")
    monkeypatch.setattr(GridModel, "_simulate", boom)
    g = shell_model(SCENARIOS["gp_K2s_cap1"])
    assert g.A == len(SCENARIOS["gp_K2s_cap1"].actions) and g.S == 42 ** 2


@pytest.mark.parametrize("name,kind,folder", [("cpp_A", "finite", "dp-finite_cpp_A_s0"),
                                              ("cpp_A", "stationary", "dp-stationary_cpp_A_s0")])
def test_cached_dp_reproduces_saved_eval(tmp_cache, name, kind, folder):
    sc = SCENARIOS[name]
    if not is_cached(name):
        solve(sc)                      # about 90 s, once per session
    got = evaluate(sc, dp_policy(sc, kind), n_episodes=30)
    saved = pd.read_csv(f"results/{folder}/eval.csv").head(30)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], rtol=0, atol=1e-9)


def test_shell_model_with_a_replacement_stop():
    """E23: W has a row for intervals that start with a replacement stop; replacing actions read that row."""
    sc = SCENARIOS["gp_K2s_cal4_rt4"]
    g = shell_model(sc)
    assert g.two and not shell_model(SCENARIOS["gp_K2s_cal4"]).two
    W = np.zeros((sc.n_steps, 2, g.S))
    W[:, 1] = 100.0                                   # every interval after a replacement costs 100 more
    from cbm.dp import DPPolicy
    q = DPPolicy(g, W).q_values(np.array([1, 1, 0.5, 0.5]))
    rep = g.vecs.sum(axis=1) > 0
    np.testing.assert_allclose(q[rep] - g.repl_cost[rep], 100.0)
    np.testing.assert_allclose(q[~rep], 0.0)
