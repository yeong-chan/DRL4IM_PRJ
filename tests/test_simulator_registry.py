"""Simulator registry: finding trained runs in results/ and turning method keys into policies."""
import numpy as np
import pandas as pd
import pytest

from cbm.config import SCENARIOS
from cbm.metrics import evaluate
from simulator.registry import RESULTS, load_learned, parse_run_name, run_meta, scan_runs


def test_parse_run_name():
    assert parse_run_name("ddqn-v2_gp_K2s_cal4_blind_s3") == ("ddqn-v2", "gp_K2s_cal4_blind", 3)
    assert parse_run_name("qlearning_b5_cpp_A_s1") == ("qlearning_b5", "cpp_A", 1)
    assert parse_run_name("mcddqn-f150-r0_gp_K4_fr_s0") == ("mcddqn-f150-r0", "gp_K4_fr", 0)
    assert parse_run_name("figures") is None


def test_scan_runs_families():
    runs = {r.folder: r for r in scan_runs()}
    assert runs["ddqn_cpp_A_s0"].family == "dqn" and not runs["ddqn_cpp_A_s0"].has_config
    assert runs["ddqn-v2_gp_K4_s0"].tag == "v2" and runs["ddqn-v2_gp_K4_s0"].algo == "DDQN"
    assert runs["mcddqn-f150-r0_gp_K4_fr_s0"].family == "multicritic"
    assert "rule-blind_gp_K4_s0" not in runs and "cross-ddqn-v2_gp_K4_rate70_s0" not in runs


def test_inferred_meta():
    m = run_meta(RESULTS, "mcddqn-f150-r0_gp_K4_fr_s0")
    assert m["multicritic"] and m["w"] == [15.0, 1.0, 150.0, 0.0] and m["cfg"]["double"] is True
    assert run_meta(RESULTS, "dqn_cpp_A_s2")["cfg"]["double"] is False


@pytest.mark.parametrize("folder,scenario", [
    ("ddqn_cpp_A_s0", "cpp_A"), ("dqn_cpp_B_s1", "cpp_B"),
    ("mcddqn-f150-r0_gp_K4_fr_s0", "gp_K4_fr"), ("ddqn-v2_gp_K4_s0", "gp_K4")])
def test_loaded_runs_reproduce_saved_eval(folder, scenario):
    agent = load_learned(RESULTS, folder)
    got = evaluate(SCENARIOS[scenario], agent, n_episodes=20)
    saved = pd.read_csv(RESULTS / folder / "eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], rtol=0, atol=1e-9)


# --- method keys and catalog (Task 4) ---
from simulator.registry import build_method, compatibility, method_catalog, resolve_key  # noqa: E402


def test_catalog_blind_and_cross():
    cat = {e["key"]: e for e in method_catalog(SCENARIOS["gp_K2s_cal4"])}
    assert cat["run:ddqn-v2_gp_K2s_cal4_blind_s0"]["compatible"]
    assert not cat["run:ddqn-v2_gp_K6s_s0"]["compatible"] and cat["run:ddqn-v2_gp_K6s_s0"]["reason"] == "obs_dim"
    assert {"dp:finite", "rule:blind", "rule:phase2", "rule:phase3"} <= set(cat)
    cross = {e["key"]: e for e in method_catalog(SCENARIOS["gp_K4_rate130"])}
    assert cross["run:ddqn-v2_gp_K4_s0"]["trained_on"] == "gp_K4" and "rule:blind@gp_K4" in cross
    assert "dp:finite" not in cross


def test_build_cross_rule_reproduces_saved_eval():
    sc = SCENARIOS["gp_K4_rate130"]
    got = evaluate(sc, build_method("rule:blind@gp_K4", sc), n_episodes=10)
    saved = pd.read_csv("results/cross-rule_gp_K4_rate130_s0/eval.csv").head(10)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)


def test_cd_rule_and_unknown_keys():
    sc = SCENARIOS["gp_K4_fr"]
    assert build_method("rule:cd-f150", sc).label == "Tuned rule · failure penalty 150"
    assert not resolve_key("run:dqn_gp_K4_s0", SCENARIOS["gp_K4"])
    with pytest.raises(KeyError):
        build_method("rule:phase2", SCENARIOS["cpp_A"])


def test_compatibility_rules():
    assert compatibility(SCENARIOS["gp_K2s_cal4_blind"], SCENARIOS["gp_K2s_cal4"]) == (True, None, True)
    assert compatibility(SCENARIOS["gp_K2s"], SCENARIOS["gp_K2s_cap1"])[1] == "actions"
    assert compatibility(SCENARIOS["cpp_A"], SCENARIOS["gp_K2s_cal4"], tabular=True)[1] == "tabular_plain_only"


def test_run_labels():
    cat = {e["key"]: e["label"] for e in method_catalog(SCENARIOS["gp_K4_fr"])}
    assert cat["run:ddqn-v2_gp_K4_fr_s0"] == "DDQN-v2 · s0"
    assert cat["run:mcddqn-f150-r0-v2_gp_K4_fr_s0"] == "Multi-Critic DDQN-v2 · f150 · s0"
    assert cat["paper:e"] == "Paper e · replace failed"


def test_constant_paper_rules_beyond_the_cap_are_incompatible():
    from simulator.registry import build_method, method_catalog
    sc = SCENARIOS["gp_K2s_cap1"]
    cat = {m["key"]: m for m in method_catalog(sc)}
    assert cat["paper:d"]["compatible"] is False and cat["paper:d"]["reason"] == "cap"
    assert all(cat[k]["compatible"] for k in ("paper:a", "paper:b", "paper:c", "paper:e"))
    with pytest.raises(ValueError):
        build_method("paper:d", sc)
    assert cat["paper:d"]["key"] and {m["key"]: m for m in method_catalog(SCENARIOS["cpp_A"])}["paper:d"]["compatible"]
