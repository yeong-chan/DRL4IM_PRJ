"""E22 (noisy inspection) and E23 (replacement takes time): the simulator, the filtered rule and the DP."""
import numpy as np
import pytest

from cbm.config import SCENARIOS
from cbm.dp import DPPolicy, GridModel
from cbm.env import CBMEnv
from cbm.metrics import evaluate, run_episode
from policies.filtered import Filtered
from policies.threshold import Opportunistic


def test_defaults_unchanged():
    sc = SCENARIOS["gp_K2"]
    assert sc.noise_sd == 0 and sc.history == 1 and sc.repl_time == 0 and sc.obs_dim == 4


def test_noise_does_not_change_the_degradation_paths():
    """Same seed, same actions: the true state is identical with and without noise; only the reading differs."""
    clean, noisy = CBMEnv(SCENARIOS["gp_K2"]), CBMEnv(SCENARIOS["gp_K2_n20"])
    clean.reset(seed=3), noisy.reset(seed=3)
    for _ in range(20):
        o1 = clean.step(0)[0]
        o2 = noisy.step(0)[0]
        assert np.allclose(clean.d, noisy.d)
        assert (o1[:2] == o2[:2]).all()                 # failure flags are exact
    assert not np.allclose(o1[2:], o2[2:])


def test_noise_size_and_history_layout():
    env = CBMEnv(SCENARIOS["gp_K2_n20h3"])
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2 + 2 * 3,) and (obs[4:] == 0).all()      # before the first visit the older readings are 0
    resid, prev, quiet = [], [obs[2:4]], 0
    for _ in range(2000):
        if env.j >= env.sc.n_steps:
            obs, _ = env.reset(seed=env.j)
            prev = [obs[2:4]]
            continue
        # replace both components every other visit so that the state stays in the middle of the range
        act = 3 if env.j % 2 else 0
        obs, *_ = env.step(act)
        quiet = 0 if act else quiet + 1               # visits since the last replacement
        truth = env.d / env.delta
        ok = (truth > 0.3) & (truth < 0.7)
        resid += list(obs[2:4][ok] - truth[ok])
        prev.insert(0, obs[2:4])
        if len(prev) >= 3 and quiet >= 2:
            assert np.allclose(obs[4:6], prev[1]) and np.allclose(obs[6:8], prev[2])
            del prev[3:]
    assert 0.17 < np.std(resid) < 0.23                             # the 0.20 asked for


def test_replacement_stops_machine():
    sc = SCENARIOS["gp_K2_rt4"]
    env = CBMEnv(sc)
    env.reset(seed=1)
    _, _, _, _, info = env.step(3)                                 # replace both
    assert info["downtime_raw"] >= 4.0 and info["cost_vec"][1] == sum(sc.c_R)
    free = CBMEnv(SCENARIOS["gp_K2"])
    free.reset(seed=1)
    assert free.step(3)[4]["downtime_raw"] < 4.0 or free.d.max() >= 1   # without the stop, downtime needs a failure


def test_nothing_degrades_while_stopped():
    """The interval of a replacing visit has tau - repl_time of running time."""
    sc = SCENARIOS["gp_K2_rt4"]
    env = CBMEnv(sc)
    env.reset(seed=5)
    seen = []
    orig = sc.process.sample_path
    object.__setattr__(sc.process, "sample_path", lambda rng, t: (seen.append(t), orig(rng, t))[1])
    try:
        env.step(1); env.step(0)
    finally:
        del sc.process.__dict__["sample_path"]
    assert seen == [6.0, 10.0]


def test_repl_time_costs_more():
    a = evaluate(SCENARIOS["gp_K2"], Opportunistic([.6, .6], [.8, .8]), 100, seed=20_000)["cost_rate"].mean()
    b = evaluate(SCENARIOS["gp_K2_rt4"], Opportunistic([.6, .6], [.8, .8]), 100, seed=20_000)["cost_rate"].mean()
    assert b > a


def test_filter_gain_one_is_the_raw_rule():
    sc = SCENARIOS["gp_K2_n10"]
    raw = evaluate(sc, Opportunistic([.6, .6], [.8, .8]), 40, seed=20_000)["cost_rate"].values
    f1 = evaluate(sc, Filtered(Opportunistic([.6, .6], [.8, .8]), 1.0), 40, seed=20_000)["cost_rate"].values
    assert np.allclose(raw, f1)


def test_dp_with_repl_time_beats_rule():
    sc = SCENARIOS["gp_K2_rt4"]
    g = GridModel(sc, n=12, n_paths=3000, seed=1)
    assert g.two
    Wf, total = g.solve_finite()
    assert Wf.shape == (sc.n_steps, 2, g.S)
    dp = evaluate(sc, DPPolicy(g, Wf), 150, seed=20_000)["cost_rate"].mean()
    rule = evaluate(sc, Opportunistic([.6, .6], [.8, .8]), 150, seed=20_000)["cost_rate"].mean()
    assert dp <= rule + 0.05
    assert abs(g.cost_rate(total) - dp) / dp < 0.05                # the model's own prediction matches the simulator


def test_dp_refuses_noise():
    with pytest.raises(AssertionError):
        GridModel(SCENARIOS["gp_K2_n10"], n=10, n_paths=100)


def test_equivalence_helpers():
    from scripts.equivalence import cvar, tost
    p_in, _ = tost([0.1, 0.2, 0.15, 0.05, 0.12], 1.0)
    p_out, _ = tost([1.5, 1.6, 1.4, 1.7, 1.5], 1.0)
    assert p_in < 0.01 and p_out > 0.9
    assert cvar(np.arange(100.0), 0.95) == np.arange(95, 100).mean()


def test_history_is_reset_for_replaced_component():
    env = CBMEnv(SCENARIOS["gp_K2_n20h3"])
    env.reset(seed=2)
    for _ in range(3):
        obs, *_ = env.step(0)
    obs, *_ = env.step(1)                                         # replace component 0 only
    assert obs[4] == 0.0 and obs[6] == 0.0                        # its older readings are reset to 0
    assert obs[5] != 0.0                                          # component 1 keeps its history


def test_noise_is_reproducible_from_the_first_seed():
    """Training seeds only the first episode (later resets pass no seed): the noise must still repeat run to run."""
    def readings():
        env = CBMEnv(SCENARIOS["gp_K2_n10"])
        env.reset(seed=0)
        return [env.reset()[0][2:4].tolist() for _ in range(3)]
    assert readings() == readings()
