"""Near-exact benchmark for small K by dynamic programming on a grid (experiment E10).

The state seen at an inspection is, per component, either "failed" or a ratio
d_i / delta_i in [0, 1). The ratio is put on a grid of n + 1 nodes (0, 1/n, ..., 1) and
"failed" is one more node, so there are (n + 2)^K states.

A decision only changes the state through the *post-decision state* x (replaced
components at 0, the others unchanged), so one interval is simulated from every
post-decision node:
    P[x, s']  probability of the next inspection state (bilinear weights on the grid)
    dt[x]     expected downtime in the interval
The same sampled paths are used for every node (common random numbers). They come from
`process.sample_path`, the code the environment itself uses.

If a failed component is left in place the machine stays down: the state does not
change and the whole interval is downtime (as in CBMEnv.step).
"""
from __future__ import annotations

import itertools

import numpy as np

from .config import Scenario
from .env import action_to_vec


class GridModel:
    two = False   # default for models rebuilt without __init__ (simulator/dpcache.py): no replacement time

    def __init__(self, scenario: Scenario, n: int = 40, n_paths: int = 20_000, seed: int = 123):
        assert scenario.K <= 3, "the grid has (n + 2)^K states; meant for K = 2"
        assert scenario.noise_sd == 0 and scenario.history == 1, "the DP is for an exactly observed state"
        self.sc, self.n, self.K = scenario, n, scenario.K
        self.two = scenario.repl_time > 0                # a visit with a replacement stops the machine (E23): two kinds of interval
        self.m = n + 2                                   # nodes per component; index n + 1 = failed
        self.S = self.m ** self.K
        self.base = self.m ** np.arange(self.K)          # state index = sum(node_i * base_i)
        self.nodes = np.array(list(itertools.product(range(self.m), repeat=self.K)))[:, ::-1]  # (S, K), node of component i
        assert (self.nodes @ self.base == np.arange(self.S)).all()
        self.failed = self.nodes == n + 1                # (S, K)
        self.down = self.failed.any(axis=1)              # machine cannot run in these post-decision states
        self._actions()
        self._simulate(n_paths, seed)

    # ------------------------------------------------------------------ actions
    def _actions(self):
        sc, K = self.sc, self.K
        self.action_ids = np.array(sc.actions)                                  # integer actions allowed by the cap
        self.A = len(self.action_ids)
        vecs = np.array([action_to_vec(a, K) for a in self.action_ids])         # (A, K)
        n_rep = vecs.sum(axis=1)
        self.repl_cost = vecs @ np.array(sc.c_R, float) - sc.joint_discount * np.maximum(n_rep - 1, 0)
        self.vecs = vecs
        post = np.where(vecs[None, :, :] == 1, 0, self.nodes[:, None, :])       # (S, A, K): replaced -> node 0
        self.post = post @ self.base                                            # (S, A) index of the post-decision state

    # ------------------------------------------------------------------ one interval from every node
    def _simulate(self, M, seed):
        self.P, self.dt, self.pf = self._one(M, seed, self.sc.tau, 0.0)
        if self.two:   # interval that starts with a replacement: the machine is stopped for repl_time, then runs tau - repl_time
            self.P1, self.dt1, self.pf1 = self._one(M, seed, self.sc.tau - self.sc.repl_time, self.sc.repl_time)

    def _one(self, M, seed, length, stop):
        """One interval of running time `length` from every node, after `stop` time units of standstill."""
        sc, n, K = self.sc, self.n, self.K
        rng = np.random.default_rng(seed)
        paths = [sc.process.sample_path(rng, length) for _ in range(M)]
        T = max(1, max(len(t) for t, _ in paths))
        times = np.full((M, T), length)                  # padding: an event at the end that adds nothing
        cum = np.zeros((M, T, K))
        for i, (t, inc) in enumerate(paths):
            if len(t):
                times[i, :len(t)] = t
                c = np.cumsum(inc, axis=0) / np.array(sc.delta, float)          # in ratio units
                cum[i, :len(t)] = c
                cum[i, len(t):] = c[-1]
        rows = np.arange(M)
        P = np.zeros((self.S, self.S), np.float32)
        dt = np.zeros(self.S)                            # expected downtime
        pf = np.zeros(self.S)                            # probability of a failure in the interval
        corners = np.array(list(itertools.product((0, 1), repeat=K)))           # (2^K, K)
        for s in np.flatnonzero(~self.down):
            x = np.minimum(self.nodes[s] / n, 1.0 - 1e-9)                       # node n stands for "just below the limit"
            path = x + cum                                                      # (M, T, K)
            hit = (path >= 1.0).any(axis=2)                                     # (M, T)
            fails = hit.any(axis=1)
            first = np.where(fails, hit.argmax(axis=1), T - 1)
            r = path[rows, first]                                               # (M, K) state at the failure, or at tau
            dt[s] = stop + np.where(fails, length - times[rows, first], 0.0).mean()
            pf[s] = fails.mean()
            # next state: failed components go to the failed node, the others are spread over two grid nodes
            fl = r >= 1.0
            pos = np.clip(r, 0.0, 1.0) * n
            lo = np.minimum(np.floor(pos).astype(int), n - 1)
            frac = pos - lo
            idx = np.zeros((M, len(corners)), int)
            wgt = np.ones((M, len(corners)))
            for j, corner in enumerate(corners):
                for i in range(K):
                    node = np.where(fl[:, i], n + 1, lo[:, i] + corner[i])
                    w = np.where(fl[:, i], 1.0 if corner[i] == 0 else 0.0, frac[:, i] if corner[i] else 1.0 - frac[:, i])
                    idx[:, j] += node * self.base[i]
                    wgt[:, j] *= w
            P[s] = np.bincount(idx.ravel(), weights=wgt.ravel(), minlength=self.S) / M
        return P, dt, pf

    # ------------------------------------------------------------------ Bellman pieces
    def _W(self, V, gamma=1.0, mult=1.0):
        """Cost-to-go of every post-decision state: this interval's downtime cost plus the value at the next inspection.
        `mult` is the calendar multiplier of the interval."""
        sc = self.sc
        run = sc.c_D * mult * self.dt + gamma * (self.P @ V)
        stay = sc.c_D * mult * sc.tau + gamma * V        # failed component left in place: same state next time
        W = np.where(self.down, stay, run)
        if not self.two:
            return W
        run1 = sc.c_D * mult * self.dt1 + gamma * (self.P1 @ V)
        return np.stack([W, np.where(self.down, stay, run1)])   # [0]: nothing replaced, [1]: at least one replaced

    def q(self, W):
        """(S, A) cost of every action at every grid state, given the post-decision cost-to-go W."""
        if W.ndim == 1:
            return self.repl_cost[None, :] + W[self.post]
        rep = (self.vecs.sum(axis=1) > 0)[None, :]
        return self.repl_cost[None, :] + np.where(rep, W[1][self.post], W[0][self.post])

    def _V(self, W):
        return self.q(W).min(axis=1)

    def solve_discounted(self, gamma=0.99, tol=1e-9, max_iter=20_000):
        """The problem the RL agents solve. Returns W (the stationary post-decision cost-to-go)."""
        assert not self.sc.c_D_profile, "stationary solutions assume a constant downtime cost; use solve_finite"
        V = np.zeros(self.S)
        for _ in range(max_iter):
            V2 = self._V(self._W(V, gamma))
            if np.abs(V2 - V).max() < tol:
                break
            V = V2
        return self._W(V2, gamma)

    def solve_average(self, tol=1e-9, max_iter=20_000):
        """Relative value iteration. Returns (W, gain per inspection)."""
        assert not self.sc.c_D_profile, "stationary solutions assume a constant downtime cost; use solve_finite"
        h = np.zeros(self.S)
        for _ in range(max_iter):
            v = self._V(self._W(h))
            gain = v[0]                                  # state 0 = everything new
            h2 = v - gain
            if np.abs(h2 - h).max() < tol:
                break
            h = h2
        return self._W(h2), float(gain)

    def solve_finite(self, n_steps=None):
        """Backward induction over the episode: optimal for the reported metric (total cost over the horizon).
        Returns (W of shape (n_steps, S), expected total cost from the all-new state)."""
        n_steps = n_steps or self.sc.n_steps
        V = np.zeros(self.S)
        Ws = np.zeros((n_steps, 2, self.S) if self.two else (n_steps, self.S))
        for t in range(n_steps - 1, -1, -1):
            Ws[t] = self._W(V, mult=self.sc.cd_multiplier(t))
            V = self._V(Ws[t])
        return Ws, float(V[0])

    def mid_cycle(self, Ws):
        """Rows of a finite-horizon solution for one calendar cycle in the middle of the episode: the cost-to-go
        of a policy that ignores how much of the episode is left (differences between states have converged there)."""
        cycle = len(self.sc.c_D_profile) or 1
        start = (len(Ws) // 2 // cycle) * cycle
        return Ws[start:start + cycle]

    def cost_rate(self, total_cost):
        """Reported cost rate for an expected total of downtime and replacement cost over one episode."""
        sc = self.sc
        return (sc.c_I * sc.n_steps + total_cost) / sc.H


class DPPolicy:
    """Greedy policy for a post-decision cost-to-go W, usable at any continuous state (multilinear interpolation).

    W of shape (S,): the same at every inspection. W of shape (n, S): row t at inspection t, or, with
    periodic=True, row t % n (a policy that depends only on the position in the production calendar).
    """

    def __init__(self, model: GridModel, W, periodic: bool = False):
        self.g, self.W, self.periodic = model, np.asarray(W), periodic
        self.t = 0
        self.corners = np.array(list(itertools.product((0, 1), repeat=model.K)))

    def reset(self):
        self.t = 0

    def _value(self, W, failed, ratio):
        g = self.g
        pos = np.clip(ratio, 0.0, 1.0) * g.n
        lo = np.minimum(np.floor(pos).astype(int), g.n - 1)
        frac = pos - lo
        total = 0.0
        for corner in self.corners:
            w, idx = 1.0, 0
            for i in range(g.K):
                if failed[i]:
                    if corner[i]:
                        w = 0.0
                        break
                    idx += (g.n + 1) * g.base[i]
                else:
                    w *= frac[i] if corner[i] else 1.0 - frac[i]
                    idx += (lo[i] + corner[i]) * g.base[i]
            if w:
                total += w * W[idx]
        return total

    def q_values(self, obs):
        g = self.g
        K = g.K
        failed, ratio = obs[:K] == 0, np.asarray(obs[K:2 * K], float)
        W = self.W
        if W.ndim == (3 if g.two else 2):                # one row per inspection (or per position in the calendar)
            W = W[self.t % len(W) if self.periodic else min(self.t, len(W) - 1)]
        out = []
        for a in range(g.A):
            Wa = W[int(g.vecs[a].sum() > 0)] if g.two else W
            out.append(g.repl_cost[a] + self._value(Wa, failed & (g.vecs[a] == 0), np.where(g.vecs[a] == 1, 0.0, ratio)))
        return np.array(out)

    def act(self, obs):
        a = int(self.g.action_ids[np.argmin(self.q_values(obs))])
        self.t += 1
        return a
