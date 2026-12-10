"""Scenario definitions. Paper scenarios follow Zhang & Si (2020) Tables 1, 2, 6, 9, 10."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .degradation import CompoundPoisson, GammaProcess


@dataclass(frozen=True)
class Scenario:
    name: str
    process: object            # has .K and .sample_path(rng, tau)
    delta: tuple               # failure thresholds
    c_R: tuple                 # replacement cost per component
    c_I: float = 12.0          # cost per inspection
    c_D: float = 15.0          # downtime cost per unit time
    tau: float = 10.0          # inspection interval
    H: float = 1000.0          # horizon
    joint_discount: float = 0.0  # saved per extra component replaced at the same inspection
    # If True, failed components are always replaced at inspection (the agent cannot
    # leave the system down). The paper's setting is False.
    forced_repair: bool = False
    # Production calendar: in inspection interval j downtime costs c_D * c_D_profile[j % len] per
    # unit time. Empty = constant c_D. With a calendar the observation also shows the position in the cycle.
    c_D_profile: tuple = ()
    show_calendar: bool = True   # False hides the cycle position from the observation (control experiments)
    # At most this many components can be replaced at one inspection (crew or spare-part limit).
    # None = no limit. If more components have failed than the cap allows, the machine stays down.
    max_replacements: int | None = None
    # E22 (noisy inspection): the inspection reads d_i / delta_i + N(0, noise_sd^2); noise_sd is in units of the
    # threshold. Whether a component has failed is always seen exactly. `history` = how many readings the agent sees
    # (newest first); 1 is the usual observation.
    noise_sd: float = 0.0
    history: int = 1
    # E23 (replacement takes time): a visit that replaces at least one component stops the machine for repl_time
    # (cost c_D x calendar multiplier, like any downtime). Components that stay do not degrade while it is stopped.
    repl_time: float = 0.0

    def __post_init__(self):
        K = len(self.delta)
        assert len(self.c_R) == K and getattr(self.process, "K", K) == K, "delta, c_R and the process must match"
        assert abs(self.H / self.tau - round(self.H / self.tau)) < 1e-9, "the horizon must be a whole number of intervals"
        assert not (self.forced_repair and self.max_replacements is not None), "forced repair could exceed the cap"
        assert 0.0 <= self.repl_time < self.tau, "a replacement must take less than one inspection interval"
        assert self.noise_sd >= 0 and self.history >= 1
        if self.c_D_profile:
            assert self.n_steps % len(self.c_D_profile) == 0, "the calendar must fit the episode a whole number of times"

    @property
    def K(self):
        return len(self.delta)

    @property
    def n_steps(self):
        return int(round(self.H / self.tau))

    @property
    def obs_dim(self):
        """Working flags, the newest degradation reading, with a calendar a one-hot position in the cycle, then
        the history - 1 older readings."""
        return (self.K + self.K * self.history + (len(self.c_D_profile) if self.show_calendar else 0))

    def cd_multiplier(self, j: int) -> float:
        return self.c_D_profile[j % len(self.c_D_profile)] if self.c_D_profile else 1.0

    @property
    def cd_peak(self) -> float:
        """Largest calendar multiplier (1 without a calendar); used to scale rewards."""
        return max(self.c_D_profile) if self.c_D_profile else 1.0

    @property
    def actions(self) -> tuple:
        """Integer actions (bit k = replace component k) allowed by the cap, in increasing order."""
        cap = self.K if self.max_replacements is None else self.max_replacements
        return tuple(a for a in range(2 ** self.K) if bin(a).count("1") <= cap)

    def with_(self, **kw):
        return replace(self, **kw)


# --- Paper, K=2, compound Poisson (Tables 1-2) ---
_CPP = dict(lam=(0.1, 0.2), mu=(2.0, 2.5), sigma=(0.2, 0.3))
_K2 = dict(delta=(15.0, 10.0), c_R=(20.0, 50.0), c_I=12.0, c_D=15.0, tau=10.0)

CPP_A = Scenario("cpp_A", CompoundPoisson(**_CPP, shared=None), **_K2)
CPP_B = Scenario("cpp_B", CompoundPoisson(**_CPP, shared=(0.04, 5.0, 0.4)), **_K2)

# --- Paper, K=2, gamma process (Table 6). tau is not stated; 10 is implied by the baselines. ---
_GP2 = GammaProcess(alpha=(0.4, 0.6), beta=(1.0, 1.2), shared=(0.3, 1.6))
GP_K2 = Scenario("gp_K2", _GP2, **_K2)
GP_K2_JOINT = Scenario("gp_K2_joint", _GP2, **_K2, joint_discount=10.0)  # both for $60


# --- Paper, K=12, gamma process (Tables 9-10). u_i, v_i drawn once with a fixed seed. ---
def _gp_k12():
    rng = np.random.default_rng(0)
    alpha = tuple(0.6 + rng.uniform(0, 0.05, 12))
    beta = tuple(1.6 + rng.uniform(0, 0.1, 12))
    return Scenario(
        "gp_K12", GammaProcess(alpha, beta, shared=(0.3, 1.2)),
        delta=(15.0,) * 12, c_R=(20.0,) * 12, c_I=12.0, c_D=20.0, tau=10.0,
    )


GP_K12 = _gp_k12()

# --- Our own mid-size scenario for the multi-objective experiments (not from the paper). ---
GP_K4 = Scenario(
    "gp_K4",
    GammaProcess(alpha=(0.4, 0.6, 0.5, 0.7), beta=(1.0, 1.2, 1.0, 1.4), shared=(0.3, 1.6)),
    delta=(15.0, 10.0, 12.0, 12.0), c_R=(20.0, 50.0, 30.0, 40.0),
    c_I=12.0, c_D=15.0, tau=10.0,
)

# Same system with mandatory repair: needed once failures are penalised, otherwise
# "fail once and stay down" minimises the failure count.
GP_K4_FR = GP_K4.with_(name="gp_K4_fr", forced_repair=True)

# Harder scenario of our own: six heterogeneous components, slower degradation
# (about six inspections per lifetime) and a set-up cost of 30 per maintenance visit.
# A visit that replaces n components costs 30 + sum of (c_R,i - 30); with joint_discount
# this is written as full prices c_R,i minus 30 for every component after the first.
GP_K6S = Scenario(
    "gp_K6s",
    GammaProcess(alpha=(0.15, 0.22, 0.18, 0.25, 0.20, 0.15), beta=(1.0, 1.2, 1.0, 1.4, 1.1, 0.9),
                 shared=(0.08, 1.5)),
    delta=(15.0, 12.0, 14.0, 12.0, 13.0, 16.0), c_R=(40.0, 55.0, 45.0, 60.0, 50.0, 40.0),
    c_I=12.0, c_D=30.0, tau=10.0, joint_discount=30.0,
)

# Two-component slice of gp_K6s (its components 1 and 2): slow degradation and a set-up cost,
# small enough for the exact benchmark in cbm/dp.py.
GP_K2S = Scenario(
    "gp_K2s", GammaProcess(alpha=(0.15, 0.22), beta=(1.0, 1.2), shared=(0.08, 1.5)),
    delta=(15.0, 12.0), c_R=(40.0, 55.0), c_I=12.0, c_D=30.0, tau=10.0, joint_discount=30.0,
)

# Four-component slice of gp_K6s (its components 1 to 4). With gp_K2s and gp_K6s it gives the gap
# between RL and the rules against the number of components on one machine (E27, 2026-12-10).
GP_K4S = Scenario(
    "gp_K4s", GammaProcess(alpha=(0.15, 0.22, 0.18, 0.25), beta=(1.0, 1.2, 1.0, 1.4), shared=(0.08, 1.5)),
    delta=(15.0, 12.0, 14.0, 12.0), c_R=(40.0, 55.0, 45.0, 60.0), c_I=12.0, c_D=30.0, tau=10.0, joint_discount=30.0,
)

SCENARIOS = {s.name: s for s in (CPP_A, CPP_B, GP_K2, GP_K2_JOINT, GP_K12, GP_K4, GP_K4_FR, GP_K6S, GP_K2S, GP_K4S)}


def calendar(ratio: float, period: int = 10) -> tuple:
    """Off-peak for the first half of the cycle, peak for the second. Peak / off-peak = ratio, mean = 1."""
    off = 2.0 / (1.0 + ratio)
    return (off,) * (period // 2) + (ratio * off,) * (period - period // 2)


def _variants():
    """Scenarios with the two conditions the paper does not have. Names: <base>_cap<m>, <base>_cal<ratio>."""
    out = []
    for base, caps in ((CPP_B, (1,)), (GP_K2, (1,)), (GP_K2S, (1,)), (GP_K6S, (1, 2, 3))):
        out += [base.with_(name=f"{base.name}_cap{m}", max_replacements=m) for m in caps]
    for base in (GP_K2S, GP_K6S):
        out += [base.with_(name=f"{base.name}_cal{r}", c_D_profile=calendar(r)) for r in (2, 4, 8)]
        out.append(base.with_(name=f"{base.name}_cal4_blind", c_D_profile=calendar(4), show_calendar=False))
    # E27: the hardest six-component conditions, scaled to four components (cap = half the components)
    out += [GP_K4S.with_(name="gp_K4s_cap2", max_replacements=2), GP_K4S.with_(name="gp_K4s_cal8", c_D_profile=calendar(8))]
    # E20: inspection interval. Degradation is per unit time and costs do not change; only the time between visits does, so
    # the number of inspections per episode is H / tau (200 and 50) and every inspection costs c_I.
    for base in (CPP_A, GP_K2, GP_K2S, GP_K4):
        out += [base.with_(name=f"{base.name}_tau{t}", tau=float(t)) for t in (5, 20)]
    # E21: discretisation step of the gamma process (0.1 in every other scenario)
    for base in (GP_K2, GP_K2S, GP_K4):
        out += [base.with_(name=f"{base.name}_eta{tag}", process=replace(base.process, eta=eta))
                for tag, eta in (("05", 0.05), ("02", 0.02))]
    # E22: noisy inspection. _n<p>: reading = d / delta + N(0, (p/100)^2); _h<k>: the agent also sees the k - 1 previous readings.
    # The runs use gp_K2 and gp_K2s (amendment of 2026-12-10); the gp_K4 variants stay defined but are not run.
    for base in (GP_K2, GP_K2S, GP_K4):
        for pct in (5, 10, 20):
            out.append(base.with_(name=f"{base.name}_n{pct}", noise_sd=pct / 100))
        for pct in (10, 20):
            out.append(base.with_(name=f"{base.name}_n{pct}h3", noise_sd=pct / 100, history=3))
    # E23: a replacement stops the machine for _rt<t> time units (the inspection interval is 10)
    for base in (GP_K2, GP_K4):
        out += [base.with_(name=f"{base.name}_rt{t}", repl_time=float(t)) for t in (1, 2, 4)]
    cal = GP_K2S.with_(name="gp_K2s_cal4", c_D_profile=calendar(4))
    out += [cal.with_(name=f"{cal.name}_rt{t}", repl_time=float(t)) for t in (2, 4)]
    # E34: held-out check of E33 (stop + calendar) with another calendar ratio and with the paper's two-component machine
    out += [GP_K2S.with_(name=f"gp_K2s_cal8_rt{t}", c_D_profile=calendar(8), repl_time=float(t)) for t in (2, 4)]
    out += [GP_K2.with_(name=f"gp_K2_cal4_rt{t}", c_D_profile=calendar(4), repl_time=float(t)) for t in (2, 4)]
    return out


SCENARIOS.update({s.name: s for s in _variants()})
