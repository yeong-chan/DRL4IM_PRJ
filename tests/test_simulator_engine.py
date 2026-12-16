"""Simulator engine: lockstep episodes on a shared degradation path, and batch evaluation."""
import numpy as np
import pytest

from cbm.config import SCENARIOS
from cbm.env import CBMEnv
from cbm.metrics import run_episode
from simulator.engine import after_stop, run_lockstep
from simulator.registry import build_method


@pytest.mark.parametrize("key", ["rule:blind", "paper:e", "run:ddqn-v2_cpp_A_s0", "paper:a"])
@pytest.mark.parametrize("seed", [10_000, 10_007])
def test_single_line_equals_run_episode(key, seed):
    sc = SCENARIOS["cpp_A"]
    ep = run_lockstep(sc, [build_method(key, sc)], seed)
    ref = run_episode(CBMEnv(sc), build_method(key, sc), seed)
    assert ep["totals"][0]["cost_rate"] == pytest.approx(ref["cost_rate"], abs=1e-9)
    assert len(ep["steps"]) == sc.n_steps


def test_line_without_replacements_is_exact_with_a_stop_scenario():
    sc = SCENARIOS["gp_K2_rt2"]       # "do nothing" never stops for a replacement, so it meets the full path
    ep = run_lockstep(sc, [build_method("paper:a", sc)], 10_000)
    ref = run_episode(CBMEnv(sc), build_method("paper:a", sc), 10_000)
    assert ep["totals"][0]["cost_rate"] == pytest.approx(ref["cost_rate"], abs=1e-9)


def test_after_stop_keeps_the_later_shocks_on_the_line_clock():
    t, inc = after_stop(np.array([1.0, 3.0, 5.0]), np.array([[0.1, 0.0], [0.2, 0.2], [0.0, 0.3]]), 2.0)
    np.testing.assert_allclose(t, [1.0, 3.0])
    np.testing.assert_allclose(inc, [[0.2, 0.2], [0.0, 0.3]])
    t0, i0 = np.array([1.0]), np.array([[0.1]])
    assert after_stop(t0, i0, 0.0)[0] is t0


def test_replacement_stop_in_the_episode():
    sc = SCENARIOS["gp_K2s_cal4_rt4"]
    ep = run_lockstep(sc, [build_method(k, sc) for k in ("rule:phase3", "run:ddqn-v2_gp_K2s_cal4_rt4_s0")], 10_000)
    for i in range(2):
        lanes = [s["lanes"][i] for s in ep["steps"]]
        stops = [L["stop"] for L in lanes]
        assert all(st == (4.0 if L["ran"] and any(L["replace"]) else 0.0) for st, L in zip(stops, lanes))
        assert sum(stops) > 0
        assert ep["totals"][i]["downtime_raw"] >= sum(stops) - 1e-9
        for L in lanes:                                   # a failure comes after the stop, inside the interval
            if L["t_fail"] is not None:
                assert L["stop"] <= L["t_fail"] <= sc.tau


def test_all_lines_down_draws_no_path():
    sc = SCENARIOS["cpp_A"]
    ep = run_lockstep(sc, [build_method("paper:a", sc)], 10_000)
    assert any(s["path"] is None for s in ep["steps"])          # once failed, "do nothing" never runs again
    assert all(not lane["ran"] for s in ep["steps"] if s["path"] is None for lane in s["lanes"])


def test_lines_share_the_path():
    sc = SCENARIOS["gp_K2"]
    ep = run_lockstep(sc, [build_method(k, sc) for k in ("rule:blind", "run:ddqn-v2_gp_K2_s0")], 10_001)
    s = ep["steps"][0]
    for lane in s["lanes"]:
        if lane["ran"] and lane["t_fail"] is None:
            np.testing.assert_allclose(lane["end"], np.array(lane["post"]) + np.array(s["path"]["cum"][-1]), atol=1e-9)
    assert len(s["path"]["t"]) <= 21


def test_cpp_shocks_are_labelled():
    sc = SCENARIOS["cpp_B"]   # independent and shared shocks
    ep = run_lockstep(sc, [build_method("paper:e", sc)], 10_002)
    shocks = {x for s in ep["steps"] if s["path"] for x in s["path"]["shock"]}
    assert "shared" in shocks and shocks <= {"shared", 0, 1}


# --- batch evaluation (Task 7) ---
import pandas as pd  # noqa: E402

from simulator.engine import batch_stream, paired_gap, summarize_costs  # noqa: E402


def test_summarize_and_gap():
    x = np.arange(1, 101, dtype=float)
    s = summarize_costs(x)
    assert s["mean"] == 50.5 and s["cvar5"] == np.mean([96, 97, 98, 99, 100]) and s["p95"] == pytest.approx(95.05)
    g = paired_gap(x * 1.002, x)
    assert g["gap_pct"] == pytest.approx(0.2) and g["within_1"]


def test_batch_reproduces_saved_rows():
    keys = ["rule:blind", "run:ddqn-v2_cpp_A_s0", "run:ddqn_cpp_A_s0"]
    msgs = list(batch_stream("cpp_A", keys, 50, workers=3))
    assert msgs[0]["type"] == "start" and msgs[-1]["type"] == "done"
    rows = {k: sorted((r for m in msgs if m["type"] == "progress" and m["key"] == k for r in m["rows"]),
                      key=lambda r: r["seed"]) for k in keys}
    for k, folder in zip(keys, ["rule-blind_cpp_A_s0", "ddqn-v2_cpp_A_s0", "ddqn_cpp_A_s0"]):
        saved = pd.read_csv(f"results/{folder}/eval.csv").head(50)["cost_rate"].to_numpy()
        np.testing.assert_allclose([r["cost_rate"] for r in rows[k]], saved, atol=1e-9)
    assert msgs[-1]["stats"]["rule:blind"]["n"] == 50 and set(msgs[-1]["gaps"]) == set(keys)


def test_batch_records_q_bias():
    msgs = list(batch_stream("cpp_A", ["run:ddqn_cpp_A_s0", "rule:blind"], 25, workers=2, record_q=True))
    qb = msgs[-1]["qbias"]
    assert set(qb) == {"run:ddqn_cpp_A_s0"} and qb["run:ddqn_cpp_A_s0"]["predicted"] > 0


def test_cancelled_batch_stops_its_workers():
    """Review focus 5: after a cancel the pool's processes are gone within a chunk, not after the whole batch."""
    import multiprocessing
    import threading
    import time

    from simulator.engine import batch_stream
    stop = threading.Event()
    gen = batch_stream("cpp_A", ["paper:e"], 6000, workers=2, stop=stop)
    assert next(gen)["type"] == "start"
    assert next(gen)["type"] == "progress"
    stop.set()
    assert next(gen)["type"] == "cancelled"
    gen.close()
    deadline = time.time() + 3
    while multiprocessing.active_children() and time.time() < deadline:
        time.sleep(0.1)
    assert not multiprocessing.active_children()
