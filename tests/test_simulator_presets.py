"""Experiment presets resolve to methods that exist; reference values come from the saved runs and the README."""
import pytest

from cbm.config import SCENARIOS
from simulator.presets import PRESETS, dp_scenarios, methods_for, preset
from simulator.references import reference_values
from simulator.registry import RESULTS


def test_every_preset_resolves_on_every_scenario():
    for p in PRESETS:
        if p["group"] == "info":
            continue
        assert p["scenario"] in p["scenarios"]
        for sc in p["scenarios"]:
            keys = methods_for(p, sc)
            assert keys, (p["id"], sc)
            assert len(keys) <= 6


def test_scene_defaults():
    assert methods_for(preset("scene1"), "cpp_A") == ["dp:finite", "rule:blind", "run:ddqn-v2_cpp_A_s0",
                                                     "run:ddqn_cpp_A_s0", "paper:e"]
    # dp:finite is dropped for K = 6; ddqn_gp_K6s does not exist, so the alternative ddqn-base is taken
    assert methods_for(preset("e7"), "gp_K6s") == ["rule:blind", "run:ddqn-base_gp_K6s_s0", "run:ddqn-v2_gp_K6s_s0"]
    assert "run:ddqn-v2_gp_K2s_cal8_blind_s0" not in methods_for(preset("e13"), "gp_K2s_cal8")
    assert methods_for(preset("e12"), "gp_K4_rate130") == ["rule:blind@gp_K4", "run:ddqn-v2_gp_K4_s0", "rule:blind"]


def test_stop_scenes():
    """Scenes 2 and 3 show E23's stop on a calendar, against the best rule with the same information."""
    keys = ["dp:finite", "rule:phase2", "rule:phase3", "run:ddqn-v2_gp_K2s_cal4_rt4_s0"]
    assert methods_for(preset("scene2"), "gp_K2s_cal4_rt4") == keys
    assert methods_for(preset("scene3"), "gp_K2s_cal4_rt4") == keys
    assert "rule:phase3" not in methods_for(preset("e23"), "gp_K2_rt2")      # no calendar, no calendar groups
    assert {"gp_K2s_cal4_rt4", "gp_K2_rt4"} <= set(dp_scenarios())


def test_scene_seeds_open_on_the_episodes_the_talk_describes():
    """Scene 2's episode ranks the methods as the 1,000 test episodes do; scene 3's has a last-peak inspection
    where the rule replaces and DDQN waits for off-peak."""
    from simulator.engine import run_lockstep
    from simulator.registry import build_method

    assert preset("scene1")["options"]["seed"] is None
    sc = SCENARIOS["gp_K2s_cal4_rt4"]
    keys = ["rule:phase2", "rule:phase3", "run:ddqn-v2_gp_K2s_cal4_rt4_s0"]
    ms = [build_method(k, sc) for k in keys]
    c = [t["cost_rate"] for t in run_lockstep(sc, ms, preset("scene2")["options"]["seed"])["totals"]]
    assert c[0] > c[1] > c[2] * 1.02
    st = run_lockstep(sc, ms, preset("scene3")["options"]["seed"])["steps"]
    j = 19
    assert st[j]["j"] == j and sc.cd_multiplier(j) > 1 and sc.cd_multiplier(j + 1) < 1
    assert all(st[j]["lanes"][1]["replace"]) and not any(st[j]["lanes"][2]["replace"])
    assert all(st[j + 1]["lanes"][2]["replace"]) and not any(st[j + 1]["lanes"][2]["failed"])


def test_hotkeys_and_dp_scenarios():
    assert {p["hotkey"]: p["id"] for p in PRESETS if p["hotkey"]} == {"1": "scene1", "2": "scene2", "3": "scene3"}
    dps = dp_scenarios()
    assert {"cpp_A", "gp_K2s_cal8", "gp_K2s_cap1"} <= set(dps) and len([s for s in dps if s.startswith("f2_")]) == 64
    assert all(SCENARIOS[s].K == 2 for s in dps)


def test_references():
    r = reference_values(RESULTS, SCENARIOS["cpp_A"], ["dp:finite", "run:ddqn-v2_cpp_A_s0", "paper:e"])
    assert r["dp:finite"]["report"] == 5.061 and r["dp:finite"]["saved"] == pytest.approx(5.061, abs=5e-4)
    assert r["run:ddqn-v2_cpp_A_s0"]["report"] == 5.072 and r["run:ddqn-v2_cpp_A_s0"]["saved_from"] == "ddqn-v2_cpp_A_s0"
    assert r["paper:e"]["report"] == 6.43
    cross = reference_values(RESULTS, SCENARIOS["gp_K4_rate130"], ["run:ddqn-v2_gp_K4_s0"])
    assert cross["run:ddqn-v2_gp_K4_s0"]["saved_from"] == "cross-ddqn-v2_gp_K4_rate130_s0"


def test_e11_factor_pills_describe_the_six_factors():
    from cbm.variants import FACTORS, LEVELS
    pills = preset("e11")["options"]["factor_pills"]
    assert [p["name"] for p in pills] == list(FACTORS)
    assert all((p["low"], p["high"]) == LEVELS[p["name"]] for p in pills)
