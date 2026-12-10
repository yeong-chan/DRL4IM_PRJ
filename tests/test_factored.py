"""The per-component Q-network of E30."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent, DQNConfig, FactoredQNet
from cbm.config import SCENARIOS
from cbm.env import action_to_vec
from cbm.metrics import evaluate


def test_q_is_value_plus_one_advantage_per_component():
    torch.manual_seed(0)
    K, actions = 3, np.arange(8)
    net = FactoredQNet(obs_dim=6, actions=actions, K=K, hidden=16, n_critics=2)
    x = torch.randn(4, 6)
    q = net(x)
    assert q.shape == (4, 2, 8)
    h = net.trunk(x)
    v = net.val(h)                                          # (4, 2)
    adv = net.adv(h).view(4, 2, K, 2)
    adv = adv - adv.mean(3, keepdim=True)
    for j, a in enumerate(actions):
        bits = action_to_vec(a, K)
        expect = v + sum(adv[:, :, i, bits[i]] for i in range(K))
        assert torch.allclose(q[:, :, j], expect, atol=1e-6)


def test_under_a_cap_only_allowed_subsets_are_scored():
    sc = SCENARIOS["gp_K6s_cap3"]
    agent = DQNAgent(sc, DQNConfig(factored=True, total_steps=10))
    assert agent.q(torch.zeros(1, sc.obs_dim)).shape == (1, 1, len(sc.actions)) == (1, 1, 42)
    assert all(bin(agent.act(np.random.default_rng(i).random(sc.obs_dim).astype(np.float32))).count("1") <= 3
               for i in range(20))


def test_factored_agent_trains_saves_and_loads():
    sc = SCENARIOS["gp_K2s_cal4"]
    cfg = DQNConfig(factored=True, total_steps=1500, learning_starts=200, dueling=True, center=True, seed=3)
    agent = DQNAgent(sc, cfg)
    agent.train(verbose=False)
    with tempfile.TemporaryDirectory() as d:   # pytest's tmp_path is not writable on this machine
        agent.save(Path(d) / "q.pt")
        again = DQNAgent(sc, DQNConfig(factored=True, seed=3))
        again.load(Path(d) / "q.pt")
    a = evaluate(sc, agent, n_episodes=2, seed=40_000)
    b = evaluate(sc, again, n_episodes=2, seed=40_000)
    assert a.equals(b)


def test_visit_term_is_added_to_every_visit_and_old_networks_still_load():
    torch.manual_seed(0)
    K, actions = 3, np.arange(8)
    plain = FactoredQNet(6, actions, K, 16)
    net = FactoredQNet(6, actions, K, 16, visit_term=True)
    net.load_state_dict({**plain.state_dict(), **{k: v for k, v in net.state_dict().items() if k.startswith(("visit", "is_visit"))}})
    x = torch.randn(4, 6)
    extra = net(x) - plain(x)                          # same weights except the visit term
    b = net.visit(net.trunk(x))                        # (4, 1)
    assert torch.allclose(extra[:, :, 0], torch.zeros(4, 1), atol=1e-6)      # action 0 replaces nothing
    assert torch.allclose(extra[:, :, 1:], b.unsqueeze(2).expand(4, 1, 7), atol=1e-6)
    assert "is_visit" not in plain.state_dict()        # E30 checkpoints have no such key
