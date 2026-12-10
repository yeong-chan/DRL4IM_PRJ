"""Scenario variants (E11, E12) and the helpers of the rule-extraction script (E15)."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from cbm.config import SCENARIOS, calendar
from cbm.variants import CELLS, DELTA, FACTORS, LEVELS, MEAN_C_R, PERTURBATIONS, TAU, cell
from policies.threshold import Opportunistic, Phased, SingleThreshold
from scripts.extract_rules import compile_tree, features, rule_from_record


def moments(sc):
    """Mean and variance of each component's degradation per unit time."""
    p = sc.process
    a, b = np.array(p.alpha), np.array(p.beta)
    sa, sb = p.shared if p.shared else (0.0, 1.0)
    return a / b + sa / sb, a / b ** 2 + sa / sb ** 2


def flip(bits, factor):
    i = FACTORS.index(factor)
    return bits[:i] + ("1" if bits[i] == "0" else "0") + bits[i + 1:]


def test_factorial_cells_have_the_stated_levels():
    assert len(CELLS) == 64 and all(f"f2_{b}" in SCENARIOS for b in CELLS)
    for bits in CELLS:
        sc = cell(bits)
        v = {f: LEVELS[f][int(b)] for f, b in zip(FACTORS, bits)}
        mean, var = moments(sc)
        life = DELTA / mean / TAU
        assert np.isclose(life.mean(), v["life"])                    # mean lifetime in inspection intervals
        assert np.allclose(var / mean, v["vol"])                     # variance-to-mean ratio
        assert np.isclose(np.mean(sc.c_R), MEAN_C_R) and sc.c_D == v["c_D"]
        assert np.isclose(sc.joint_discount, v["setup"] * MEAN_C_R)
        shared = sc.process.shared[0] / sc.process.shared[1] if sc.process.shared else 0.0
        assert np.isclose(shared, v["shared"] * mean.min())
        assert min(sc.process.alpha) > 0


def test_a_factor_changes_only_its_own_quantity():
    for bits in CELLS:
        base, (m0, v0) = cell(bits), moments(cell(bits))
        for f in ("setup", "shared", "c_D"):                         # these leave each component's degradation alone
            other = cell(flip(bits, f))
            m1, v1 = moments(other)
            assert np.allclose(m0, m1) and np.allclose(v0, v1) and other.c_R == base.c_R
        m1, _ = moments(cell(flip(bits, "vol")))
        assert np.allclose(m0, m1)                                   # volatility keeps the means


def test_perturbations_change_what_their_name_says():
    for base in ("gp_K4", "gp_K6s"):
        m0, v0 = moments(SCENARIOS[base])
        assert all(f"{base}_{n}" in SCENARIOS for n in PERTURBATIONS)
        m, v = moments(SCENARIOS[f"{base}_rate130"])
        assert np.allclose(m, 1.3 * m0) and np.allclose(v, 1.3 * v0)
        m, v = moments(SCENARIOS[f"{base}_vol200"])
        assert np.allclose(m, m0) and np.allclose(v, 2 * v0)
        m, _ = moments(SCENARIOS[f"{base}_one200"])
        assert m[0] > m0[0] and np.allclose(m[1:], m0[1:])
        m, _ = moments(SCENARIOS[f"{base}_shared200"])
        assert np.allclose(m - m0, (m - m0)[0]) and (m > m0).all()   # the same extra amount for every component
        assert SCENARIOS[f"{base}_rate130"].c_R == SCENARIOS[base].c_R


def test_compiled_tree_predicts_like_sklearn():
    rng = np.random.default_rng(0)
    X = rng.random((500, 4))
    y = (X[:, 0] > 0.6) | ((X[:, 1] > 0.5) & (X[:, 2] < 0.3))
    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    f = compile_tree(t)
    Z = rng.random((200, 4))
    assert [f(z) for z in Z] == [bool(v) for v in t.predict(Z)]
    constant = compile_tree(DecisionTreeClassifier(max_depth=3).fit(X, np.zeros(len(X), bool)))
    assert constant(Z[0]) is False


def test_features_read_the_calendar():
    sc = SCENARIOS["gp_K2s_cal4"]                                     # positions 0-4 off-peak, 5-9 peak
    obs = np.zeros(sc.obs_dim, np.float32)
    obs[:2], obs[2:4] = (1, 0), (0.3, 1.2)                            # component 2 has failed
    obs[4 + 3] = 1                                                    # position 3
    f = features(sc, obs, 0)
    assert f["own"] == np.float32(0.3) and f["others_max"] == 1.0 and f["others_failed"] == 1 and f["others_higher"] == 1
    assert f["peak"] == 0 and f["to_switch"] == 2                     # positions 3 and 4 are left before the peak
    obs[4:] = 0
    obs[4 + 9] = 1
    assert features(sc, obs, 1)["peak"] == 1 and features(sc, obs, 1)["to_switch"] == 1
    assert "peak" not in features(SCENARIOS["gp_K2s"], obs[:4], 0)


def test_rules_are_rebuilt_from_their_records():
    sc = SCENARIOS["gp_K2s_cal4"]
    r = rule_from_record(sc, {"rule": "single (0.6, 0.55)"})
    assert isinstance(r, SingleThreshold) and r.theta.tolist() == [0.6, 0.55]
    r = rule_from_record(sc, {"rule": "two-level (0.3, 0.425, 0.775, 0.7)"})
    assert isinstance(r, Opportunistic) and r.theta_L.tolist() == [0.3, 0.425] and r.theta_U.tolist() == [0.775, 0.7]
    r = rule_from_record(sc, {"rule": "[0.3, 0.4, 0.85, 0.8, 0.25, 0.35, 0.7, 0.65]", "groups": [0] * 5 + [1] * 5})
    assert isinstance(r, Phased) and r.theta_L.tolist() == [[0.3, 0.4], [0.25, 0.35]]
    assert r.theta_U.tolist() == [[0.85, 0.8], [0.7, 0.65]]
    r.bind(sc)                                                         # as cbm.metrics.evaluate does
    obs = np.array([1, 1, 0.75, 0.1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], np.float32)   # position 7 is a peak interval
    assert r.act(obs) == 1                                             # 0.75 is over the peak threshold 0.7
    obs[4:] = 0
    obs[4 + 2] = 1
    assert r.act(obs) == 0                                             # but under the off-peak threshold 0.85
    assert calendar(4)[0] < 1 < calendar(4)[-1]


def test_priority_under_a_cap_is_by_margin_or_by_level():
    sc = SCENARIOS["gp_K2s_cap1"]
    obs = np.array([1, 1, 0.80, 0.70], np.float32)            # both components are over their thresholds
    by_margin = SingleThreshold([0.75, 0.50])                 # margins 0.05 and 0.20 -> component 2
    by_margin.bind(sc)
    assert by_margin.act(obs) == 2
    by_level = SingleThreshold([0.75, 0.50], by_level=True)   # levels 0.80 and 0.70 -> component 1
    by_level.bind(sc)
    assert by_level.act(obs) == 1
    obs[1] = 0                                                # a failed component always goes first
    assert by_level.act(obs) == 2
    r = rule_from_record(sc, {"rule": "single (0.75, 0.5)", "by_level": True})
    r.bind(sc)
    assert r.by_level and r.act(np.array([1, 1, 0.80, 0.70], np.float32)) == 1


def test_four_component_slice_is_part_of_the_six_component_machine():
    k4, k6, k2 = SCENARIOS["gp_K4s"], SCENARIOS["gp_K6s"], SCENARIOS["gp_K2s"]
    assert k4.process.alpha == k6.process.alpha[:4] and k4.process.beta == k6.process.beta[:4]
    assert k4.process.shared == k6.process.shared == k2.process.shared
    assert k4.delta == k6.delta[:4] and k4.c_R == k6.c_R[:4] and k4.delta[:2] == k2.delta
    assert (k4.c_D, k4.c_I, k4.tau, k4.joint_discount) == (k6.c_D, k6.c_I, k6.tau, k6.joint_discount)
    assert SCENARIOS["gp_K4s_cap2"].max_replacements == 2
    assert SCENARIOS["gp_K4s_cal8"].c_D_profile == SCENARIOS["gp_K6s_cal8"].c_D_profile
