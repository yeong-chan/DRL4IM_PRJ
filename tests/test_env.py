import numpy as np
import pytest

from cbm.config import CPP_B, GP_K2, Scenario
from cbm.degradation import CompoundPoisson, GammaProcess, first_passage
from cbm.env import CBMEnv, action_to_vec, vec_to_action
from cbm.metrics import evaluate
from policies.fixed import Constant, ReplaceFailed


class Scripted:
    """Deterministic process: the same shocks every interval."""

    K = 2

    def __init__(self, times, incs):
        self.times, self.incs = np.array(times, float), np.array(incs, float)

    def sample_path(self, rng, tau):
        return self.times, self.incs


def make_env(times, incs, **kw):
    sc = Scenario("t", Scripted(times, incs), delta=(10.0, 10.0), c_R=(20.0, 50.0),
                  c_D=15.0, tau=10.0, H=50.0, **kw)
    env = CBMEnv(sc)
    env.reset(seed=0)
    return env


def test_action_encoding_roundtrip():
    for a in range(8):
        assert vec_to_action(action_to_vec(a, 3)) == a
    assert list(action_to_vec(2, 2)) == [0, 1]


def test_no_failure_accumulates_and_replacement_resets():
    env = make_env([2, 5], [[1, 2], [1, 2]])
    obs, r, term, trunc, info = env.step(0)
    assert np.allclose(env.d, [2, 4]) and r == 0 and not term and not trunc
    assert np.allclose(obs, [1, 1, 0.2, 0.4])
    env.step(vec_to_action([0, 1]))  # replace component 2, then it degrades again
    assert np.allclose(env.d, [4, 4])


def test_failure_freezes_degradation_and_counts_downtime():
    # component 1 crosses 10 at t=5; the shock at t=8 must not be applied
    env = make_env([2, 5, 8], [[6, 1], [6, 1], [6, 1]])
    obs, r, *_, info = env.step(0)
    assert np.allclose(env.d, [12, 2])
    assert list(info["cost_vec"]) == [5.0, 0.0, 1.0, 0.0]
    assert r == -15.0 * 5 and info["n_comp_failed"] == 1
    assert list(obs[:2]) == [0, 1]


def test_unrepaired_system_stays_down_without_new_failure():
    env = make_env([2, 5, 8], [[6, 1], [6, 1], [6, 1]])
    env.step(0)
    _, r, *_, info = env.step(vec_to_action([0, 1]))  # replaces the wrong component
    assert list(info["cost_vec"]) == [10.0, 50.0, 0.0, 1.0]
    assert r == -(15.0 * 10 + 50.0)
    assert env.d[0] == 12 and env.d[1] == 0


def test_replacing_failed_component_restarts_system():
    env = make_env([2], [[6, 1]])
    env.step(0); env.step(0)  # d1 = 12 at t=2 of the second interval
    assert env.d[0] == 12
    obs, *_ = env.step(ReplaceFailed().act(env._obs()))
    assert np.allclose(env.d, [6, 3]) and list(obs[:2]) == [1, 1]


def test_joint_discount():
    env = make_env([], np.empty((0, 2)), joint_discount=10.0)
    assert env.step(3)[1] == -60.0
    assert env.step(1)[1] == -20.0


def test_reward_matches_cost_vector():
    env = CBMEnv(CPP_B)
    env.reset(seed=1)
    for a in [0, 1, 2, 3, 0, 0, 0]:
        _, r, *_, info = env.step(a)
        downtime, repl, *_ = info["cost_vec"]
        assert r == pytest.approx(-(CPP_B.c_D * downtime + repl))


def test_episode_truncates_at_horizon():
    env = CBMEnv(CPP_B)
    env.reset(seed=0)
    flags = [env.step(3)[2:4] for _ in range(100)]
    assert all(f == (False, False) for f in flags[:-1]) and flags[-1] == (False, True)


def test_seed_reproducibility():
    a = evaluate(GP_K2, ReplaceFailed(), n_episodes=3, seed=5)
    b = evaluate(GP_K2, ReplaceFailed(), n_episodes=3, seed=5)
    assert a.equals(b)


def test_first_passage_empty_path():
    d, t = first_passage(np.array([1.0, 2.0]), np.empty(0), np.empty((0, 2)), np.array([5.0, 5.0]))
    assert t is None and list(d) == [1.0, 2.0]


def test_process_means():
    rng = np.random.default_rng(0)
    tau, n = 10.0, 4000
    gp = GammaProcess(alpha=(0.4, 0.6), beta=(1.0, 1.2), shared=(0.3, 1.6))
    cpp = CompoundPoisson(lam=(0.1, 0.2), mu=(2.0, 2.5), sigma=(0.2, 0.3), shared=(0.04, 5.0, 0.4))
    for proc, expect in [
        (gp, [(0.4 / 1.0 + 0.3 / 1.6) * tau, (0.6 / 1.2 + 0.3 / 1.6) * tau]),
        (cpp, [(0.1 * 2.0 + 0.04 * 5.0) * tau, (0.2 * 2.5 + 0.04 * 5.0) * tau]),
    ]:
        tot = np.mean([proc.sample_path(rng, tau)[1].sum(axis=0) for _ in range(n)], axis=0)
        assert np.allclose(tot, expect, rtol=0.05)


def test_replace_all_costs_only_replacement_and_inspection_when_no_failure():
    sc = Scenario("t", Scripted([], np.empty((0, 2))), delta=(10.0, 10.0), c_R=(20.0, 50.0), H=100.0)
    df = evaluate(sc, Constant([1, 1]), n_episodes=1)
    assert df.cost_rate[0] == pytest.approx((12 * 10 + 70 * 10) / 100)


def test_threshold_policies():
    from policies.threshold import Opportunistic, SingleThreshold
    obs = np.array([1, 1, 0, 0.5, 0.8, 1.2], dtype=np.float32)  # component 3 failed
    assert list(action_to_vec(SingleThreshold(0.7).act(obs), 3)) == [0, 1, 1]
    assert list(action_to_vec(SingleThreshold([0.4, 0.9, 0.9]).act(obs), 3)) == [1, 0, 1]
    assert list(action_to_vec(Opportunistic(0.4, 0.9).act(obs), 3)) == [1, 1, 1]
    healthy = np.array([1, 1, 1, 0.5, 0.8, 0.6], dtype=np.float32)
    assert Opportunistic(0.4, 0.9).act(healthy) == 0
    assert list(action_to_vec(Opportunistic(0.6, 0.8).act(healthy), 3)) == [0, 1, 1]


def test_pareto_front():
    import pandas as pd
    from policies.tuning import pareto_front
    df = pd.DataFrame({"x": [1, 2, 3, 2], "y": [3, 2, 1, 3]})
    assert list(pareto_front(df, ["x", "y"]).index) == [0, 1, 2]


def test_multicritic_with_cost_weights_matches_scalar_reward():
    """Stored reward vector, weighted by w, must equal the env's scalar reward."""
    from agents.dqn import DQNConfig
    from agents.multicritic import MultiCriticAgent
    agent = MultiCriticAgent(CPP_B, DQNConfig(total_steps=1))
    env = CBMEnv(CPP_B)
    env.reset(seed=3)
    for a in [0, 0, 0, 3, 1, 0, 2, 0]:
        _, r, *_, info = env.step(a)
        stored = agent._stored_reward(r, info)
        assert float(stored @ (agent.w * agent.scales)) == pytest.approx(r)
        assert (stored <= 0).all() and (stored >= -1).all()


def test_agents_learn_shapes():
    from agents.dqn import DQNAgent, DQNConfig
    from agents.multicritic import MultiCriticAgent
    cfg = DQNConfig(total_steps=300, learning_starts=100, target_update=100)
    for agent in (DQNAgent(CPP_B, cfg), MultiCriticAgent(CPP_B, cfg, w=(15, 1, 100, 0))):
        log = agent.train(verbose=False)
        assert len(log) == 3
        obs = CBMEnv(CPP_B).reset(seed=0)[0]
        assert 0 <= agent.act(obs) < 4
    assert set(agent.critic_values(obs)) == {"downtime", "replacement_cost", "system_failure", "n_replacements"}
    assert all(v.shape == (4,) for v in agent.critic_values(obs).values())


def test_forced_repair_replaces_failed_component_even_if_agent_does_nothing():
    env = make_env([2, 5, 8], [[6, 1], [6, 1], [6, 1]], forced_repair=True)
    env.step(0)                      # component 1 fails at t=5
    _, r, *_, info = env.step(0)     # agent does nothing; repair is forced
    assert info["cost_vec"][1] == 20.0 and info["cost_vec"][3] == 1.0
    assert info["cost_vec"][2] == 1.0  # the repaired system runs and fails again at t=5


def test_refinements_run_and_old_checkpoints_load():
    import io
    import torch
    from agents.dqn import DQNAgent, DQNConfig
    from agents.multicritic import MultiCriticAgent
    cfg = DQNConfig(total_steps=400, learning_starts=100, target_update=100, dueling=True, center=True,
                    lr_end_frac=0.1, eval_every=200, eval_episodes=2)
    for agent in (DQNAgent(CPP_B, cfg), MultiCriticAgent(CPP_B, cfg, w=(15, 1, 100, 0))):
        agent.train(verbose=False)
        assert len(agent.val_log) == 2 and (agent.r_bar < 0).all()
        assert agent.opt.param_groups[0]["lr"] == pytest.approx(1e-4, rel=0.05)
    # a state dict with the first version's layer names still loads
    plain = DQNAgent(CPP_B, DQNConfig())
    old = {k.replace("trunk.0.", "net.0.").replace("trunk.2.", "net.2.").replace("adv.", "net.4."): v
           for k, v in plain.q.state_dict().items()}
    buf = io.BytesIO()
    torch.save(old, buf)
    buf.seek(0)
    other = DQNAgent(CPP_B, DQNConfig(seed=1))
    other.load(buf)
    obs = CBMEnv(CPP_B).reset(seed=0)[0]
    assert torch.equal(other.q(torch.as_tensor(obs).unsqueeze(0)), plain.q(torch.as_tensor(obs).unsqueeze(0)))


# ---------------------------------------------------------------- production calendar and replacement cap
def test_calendar_scales_downtime_cost_and_shows_the_position():
    from cbm.config import calendar
    prof = calendar(4.0, period=2)                      # one off-peak interval, one peak interval
    assert prof == pytest.approx((0.4, 1.6)) and sum(prof) / len(prof) == pytest.approx(1.0)
    # component 1 crosses 10 at t=5 in every interval if it is renewed first: 5 hours down each time
    sc = Scenario("t", Scripted([2, 5, 8], [[6, 1], [6, 1], [6, 1]]), delta=(10.0, 10.0), c_R=(20.0, 50.0),
                  c_D=15.0, tau=10.0, H=40.0, c_D_profile=prof)
    env = CBMEnv(sc)
    obs = env.reset(seed=0)[0]
    assert obs.shape == (6,) and list(obs[4:]) == [1, 0]
    obs, r, *_, info = env.step(0)                      # interval 0 is off-peak
    assert info["downtime_raw"] == 5.0 and info["cost_vec"][0] == pytest.approx(5.0 * 0.4)
    assert r == pytest.approx(-15.0 * 5.0 * 0.4) and list(obs[4:]) == [0, 1]
    obs, r, *_, info = env.step(vec_to_action([1, 0]))  # interval 1 is peak
    assert info["cost_vec"][0] == pytest.approx(5.0 * 1.6) and r == pytest.approx(-(15.0 * 5.0 * 1.6 + 20.0))


def test_flat_calendar_gives_the_same_costs_as_no_calendar():
    from cbm.config import calendar
    a = evaluate(GP_K2, ReplaceFailed(), n_episodes=3)
    b = evaluate(GP_K2.with_(c_D_profile=calendar(1.0)), ReplaceFailed(), n_episodes=3)
    assert np.allclose(a["cost_rate"], b["cost_rate"]) and np.allclose(b["downtime"], b["downtime_raw"])


def test_cap_limits_actions_and_rules_keep_within_it():
    from policies.threshold import Opportunistic, SingleThreshold
    proc = Scripted([2], [[1, 1, 1]])
    proc.K = 3
    sc = Scenario("t", proc, delta=(10.0, 10.0, 10.0), c_R=(20.0, 50.0, 30.0), H=50.0, max_replacements=1)
    assert sc.actions == (0, 1, 2, 4)
    env = CBMEnv(sc)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(vec_to_action([1, 1, 0]))
    # two components are over the threshold and one has failed: the failed one is chosen
    obs = np.array([1, 0, 1, 0.9, 1.2, 0.95], np.float32)
    for rule in (SingleThreshold(0.5), Opportunistic(0.5, 0.8)):
        rule.bind(sc)
        assert list(action_to_vec(rule.act(obs), 3)) == [0, 1, 0]
    # nothing failed: the component furthest over its threshold is chosen
    obs = np.array([1, 1, 1, 0.9, 0.6, 0.95], np.float32)
    rule = SingleThreshold(0.5)
    rule.bind(sc)
    assert list(action_to_vec(rule.act(obs), 3)) == [0, 0, 1]
    # without a cap the same rule replaces all three
    assert list(action_to_vec(SingleThreshold(0.5).act(obs), 3)) == [1, 1, 1]


def test_agent_under_a_cap_only_takes_allowed_actions():
    from agents.dqn import DQNAgent, DQNConfig
    from cbm.config import SCENARIOS
    sc = SCENARIOS["gp_K2_cap1"]
    agent = DQNAgent(sc, DQNConfig(total_steps=600, learning_starts=100, seed=0))
    assert agent.n_actions == 3 and list(agent.actions) == [0, 1, 2]
    agent.train(verbose=False)
    df = evaluate(sc, agent, n_episodes=2)              # the environment raises if the cap is exceeded
    assert (df["n_replacements"] <= sc.n_steps).all()


def test_agent_reads_the_calendar_position():
    from agents.dqn import DQNAgent, DQNConfig
    from cbm.config import SCENARIOS
    sc = SCENARIOS["gp_K2s_cal4"]
    agent = DQNAgent(sc, DQNConfig(total_steps=400, learning_starts=100, seed=0))
    assert agent.q.trunk[0].in_features == 2 * sc.K + 10 and agent.reward_scale == pytest.approx(30.0 * 1.6 * 10.0)
    agent.train(verbose=False)
    assert len(evaluate(sc, agent, n_episodes=1)) == 1
