"""Simulation engine of the simulator.

Live mode (run_lockstep): every method gets its own CBMEnv, but all of them draw the degradation of an
interval from one shared path (common random numbers). The path of interval j is sampled once, from an RNG
seeded like env.reset(seed), and only if at least one line runs in that interval. A single line therefore
follows exactly the episode cbm.metrics.run_episode would give it, and several lines see the same shocks.
With a replacement stop (E23) a line that replaces is stopped for the first repl_time units of the interval and
meets only the shocks after that, at the same moments as the others; its episode then differs from
run_episode's, which draws a shorter path. Batch mode stays exact.
CBMEnv.step still does all the accounting (costs, cap, forced repair, calendar).

Batch mode (batch_stream): the report's test episodes (seed 10000 + i), run with cbm.metrics.run_episode in a
process pool, streamed as they finish.
"""
from __future__ import annotations

import functools
import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from gymnasium.utils import seeding

from cbm.config import SCENARIOS, Scenario
from cbm.degradation import CompoundPoisson
from cbm.env import CBMEnv, action_to_vec
from cbm.metrics import run_episode


class SharedPath:
    """Stands in for a scenario's degradation process: returns the path the engine loaded for this interval."""

    def __init__(self, process):
        self.K = process.K
        self.shared = getattr(process, "shared", None)
        self._path = None

    def load(self, times, incs):
        self._path = (times, incs)

    def sample_path(self, rng, tau):
        assert self._path is not None, "no path loaded for this interval"
        return self._path


def after_stop(times, incs, stop: float):
    """The part of an interval's path that a line stopped for `stop` time units still meets, on its own clock:
    shocks (or gamma steps) during the stop leave the stopped machine alone, the rest come at the same moments."""
    if stop <= 0:
        return times, incs
    keep = times > stop + 1e-9
    return times[keep] - stop, incs[keep]


def scenario_info(sc: Scenario) -> dict:
    p = sc.process
    return {"name": sc.name, "K": sc.K, "tau": sc.tau, "n_steps": sc.n_steps, "H": sc.H, "c_I": sc.c_I,
            "c_D": sc.c_D, "c_R": list(sc.c_R), "delta": list(sc.delta), "joint_discount": sc.joint_discount,
            "calendar": list(sc.c_D_profile), "show_calendar": sc.show_calendar, "cap": sc.max_replacements,
            "forced_repair": sc.forced_repair, "process": "cpp" if isinstance(p, CompoundPoisson) else "gamma",
            "shared": getattr(p, "shared", None) is not None}


def _path_json(sc: Scenario, times, incs, frames: int) -> dict:
    """The interval's path in d/delta units. Gamma paths are thinned to about `frames` points (the last kept);
    compound Poisson paths keep every shock, labelled 'shared' or with the index of the component hit."""
    delta = np.asarray(sc.delta, float)
    if len(times) == 0:
        return {"t": [], "cum": [], "shock": []}
    cum = np.cumsum(incs, axis=0) / delta
    if isinstance(sc.process, CompoundPoisson):
        idx = np.arange(len(times))
        shared = sc.process.shared is not None and sc.K > 1
        shock = ["shared" if shared and (row > 0).all() and np.allclose(row, row[0]) else int(np.argmax(row))
                 for row in incs]
    else:
        stride = max(1, len(times) // frames)
        idx = np.arange(stride - 1, len(times), stride)
        if idx[-1] != len(times) - 1:
            idx = np.append(idx, len(times) - 1)
        shock = [None] * len(idx)
    return {"t": [float(t) for t in times[idx]], "cum": cum[idx].round(6).tolist(), "shock": shock}


def run_lockstep(sc: Scenario, methods: list, seed: int, frames: int = 20) -> dict:
    """One episode with every method on the same degradation paths. Returns the episode JSON for the UI."""
    rng = seeding.np_random(seed)[0]
    shared = SharedPath(sc.process)
    lsc = sc.with_(process=shared)
    K, delta = sc.K, np.asarray(sc.delta, float)
    envs, obs = [], []
    for m in methods:
        env = CBMEnv(lsc)
        o, _ = env.reset(seed=seed)
        m.reset()                      # same order as cbm.metrics.run_episode
        m.bind(sc)
        envs.append(env)
        obs.append(o)
    acc = [{"tot": np.zeros(4), "comp_fail": 0, "raw_down": 0.0} for _ in methods]
    steps = []
    for j in range(sc.n_steps):
        decided = []
        for m, env, o in zip(methods, envs, obs):
            d = env.d.copy()
            failed = d >= delta
            ex = m.explain(o)
            a = m.act(o)
            vec = action_to_vec(a, K).astype(bool)
            if sc.forced_repair:
                vec = vec | failed
            post = np.where(vec, 0.0, d)
            decided.append((a, d, failed, vec, post, ex, not (post >= delta).any()))
        path = None
        if any(x[-1] for x in decided):
            times, incs = sc.process.sample_path(rng, sc.tau)
            path = _path_json(sc, times, incs, frames)
        lanes = []
        for i, (m, env) in enumerate(zip(methods, envs)):
            a, d, failed, vec, post, ex, runs = decided[i]
            stop = float(sc.repl_time) if runs and vec.any() else 0.0   # E23: a replacement stops the line first
            if runs:
                shared.load(*after_stop(times, incs, stop))
            o2, _, _, _, info = env.step(a)
            obs[i] = o2
            cv = info["cost_vec"]
            acc[i]["tot"] += cv
            acc[i]["comp_fail"] += info["n_comp_failed"]
            acc[i]["raw_down"] += info["downtime_raw"]
            fail = int(cv[2])
            lanes.append({"level": (d / delta).round(6).tolist(), "failed": failed.tolist(), "action": int(a),
                          "replace": vec.astype(int).tolist(), "post": (post / delta).round(6).tolist(),
                          "ran": bool(runs), "stop": stop,
                          "t_fail": float(sc.tau - info["downtime_raw"] + stop) if fail else None,
                          "end": (env.d / delta).round(6).tolist(),
                          "cost": {"I": float(sc.c_I), "D": float(sc.c_D * cv[0]), "R": float(cv[1])},
                          "failure": fail, "n_rep": int(cv[3]), "explain": ex})
        steps.append({"j": j, "path": path, "lanes": lanes})
    totals = []
    for a_ in acc:
        downtime, repl_cost, sys_fail, n_rep = a_["tot"]
        tc_I, tc_D = sc.c_I * sc.n_steps, sc.c_D * downtime
        totals.append({"cost_rate": float((tc_I + tc_D + repl_cost) / sc.H), "tc_I": float(tc_I), "tc_D": float(tc_D),
                       "tc_R": float(repl_cost), "downtime": float(downtime), "n_system_failures": float(sys_fail),
                       "n_component_failures": int(a_["comp_fail"]), "n_replacements": float(n_rep),
                       "downtime_raw": float(a_["raw_down"])})
    return {"scenario": scenario_info(sc), "seed": int(seed),
            "lanes": [{"key": m.key, "label": m.label, "kind": m.kind, "trained_on": m.trained_on,
                       "meta": m.lane_meta()} for m in methods],
            "steps": steps, "totals": totals}


# ------------------------------------------------------------------------------------------------ batch mode
ROW_KEYS = ("cost_rate", "tc_I", "tc_D", "tc_R", "n_system_failures", "n_replacements", "downtime_raw")
Q_KINDS = ("dqn", "multicritic")


def summarize_costs(x) -> dict:
    """Mean with a 95% interval, and the tail: P95, P99 and the mean of the worst 5% of episodes."""
    x = np.asarray(x, float)
    n = len(x)
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    k = int(np.ceil(0.05 * n))
    return {"n": n, "mean": float(x.mean()), "sd": sd, "ci95": 1.96 * sd / np.sqrt(n),
            "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
            "cvar5": float(np.sort(x)[-k:].mean())}


def paired_gap(x, ref) -> dict:
    """Gap to the reference on the same episodes, in cost units and % of the reference, with a 95% interval.
    within_q: the whole interval lies inside +-q % (equivalence at margin q)."""
    x, ref = np.asarray(x, float), np.asarray(ref, float)
    d = x - ref
    base = float(ref.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    gap_pct = 100 * float(d.mean()) / base
    ci_pct = 100 * 1.96 * sd / np.sqrt(len(d)) / base
    return {"gap": float(d.mean()), "gap_pct": gap_pct, "ci95_pct": ci_pct,
            "within_0_5": abs(gap_pct) + ci_pct <= 0.5, "within_1": abs(gap_pct) + ci_pct <= 1.0}


class _QRecorder:
    """Acts like the learned agent and records the predicted cost of every action it takes."""

    def __init__(self, method, sink: list):
        self.m, self.sink = method, sink
        agent = method.policy
        self.agent = agent

    def reset(self):
        self.m.reset()

    def bind(self, sc):
        self.m.bind(sc)

    @torch.no_grad()
    def act(self, obs):
        a = self.agent
        q = a._scalarize(a.q(torch.as_tensor(np.asarray(self.m.view(obs), np.float32)).unsqueeze(0)))[0]
        i = int(q.argmax())
        self.sink.append(float(-q[i]) * a.reward_scale)
        return int(a.actions[i])


def _init_worker():
    torch.set_num_threads(1)


@functools.lru_cache(maxsize=16)
def _worker_method(results: str, upload_dir: str | None, sc_name: str, key: str):
    from .registry import build_method
    return build_method(key, SCENARIOS[sc_name], Path(results), Path(upload_dir) if upload_dir else None)


def _batch_chunk(results: str, upload_dir: str | None, sc_name: str, key: str, start: int, count: int,
                 record_q: bool) -> tuple[str, list[dict]]:
    """Episodes start .. start + count - 1 of one method, scored exactly as cbm.metrics.evaluate scores them."""
    sc = SCENARIOS[sc_name]
    m = _worker_method(results, upload_dir, sc_name, key)
    env = CBMEnv(sc)
    rows = []
    for seed in range(start, start + count):
        sink: list[float] = []
        policy = _QRecorder(m, sink) if record_q and m.kind in Q_KINDS else m
        r = run_episode(env, policy, seed)
        row = {"seed": seed, **{k: float(r[k]) for k in ROW_KEYS}}
        if sink:
            row["q_pred"] = float(np.mean(sink))
            row["realised"] = float((r["tc_D"] + r["tc_R"]) / sc.n_steps / (1 - m.policy.cfg.gamma))
        rows.append(row)
    return key, rows


def batch_stream(sc_name: str, keys: list[str], n: int, *, results: Path = Path("results"),
                 upload_dir: Path | None = None, ref: str | None = None, seed0: int = 10_000, chunk: int = 25,
                 workers: int | None = None, record_q: bool = False,
                 stop: threading.Event | None = None) -> Iterator[dict]:
    """Run n test episodes per method in a process pool; yield progress as chunks finish, then the statistics."""
    yield {"type": "start", "keys": list(keys), "n": n}
    jobs = [(k, seed0 + s, min(chunk, n - s)) for s in range(0, n, chunk) for k in keys]
    workers = min(len(jobs), workers or min(12, max(1, (os.cpu_count() or 2) - 2)))
    rows = {k: [] for k in keys}
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
    futs = []
    try:
        futs = [ex.submit(_batch_chunk, str(results), str(upload_dir) if upload_dir else None, sc_name, k, st, c, record_q)
                for k, st, c in jobs]
        for f in as_completed(futs):
            if stop is not None and stop.is_set():
                yield {"type": "cancelled"}
                return
            try:
                key, new = f.result()
            except Exception as e:   # e.g. a method that cannot be built in the worker
                yield {"type": "error", "detail": f"{type(e).__name__}: {e}"}
                return
            rows[key] += new
            yield {"type": "progress", "key": key, "done": len(rows[key]), "rows": new}
    finally:
        # Cancel the pending chunks here and wait for the running ones (at most one chunk per worker): with
        # wait=False the executor is collected as soon as this generator closes, and its manager thread then
        # keeps feeding every pending chunk to the workers.
        for f in futs:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)
    costs = {k: np.array([r["cost_rate"] for r in sorted(v, key=lambda r: r["seed"])]) for k, v in rows.items()}
    ref = ref if ref in costs else keys[0]
    done = {"type": "done", "stats": {k: summarize_costs(c) for k, c in costs.items()},
            "gaps": {k: paired_gap(c, costs[ref]) for k, c in costs.items()}, "ref": ref}
    if record_q:
        done["qbias"] = {k: {"predicted": float(np.mean([r["q_pred"] for r in v])),
                             "realised": float(np.mean([r["realised"] for r in v]))}
                         for k, v in rows.items() if v and "q_pred" in v[0]}
    yield done
