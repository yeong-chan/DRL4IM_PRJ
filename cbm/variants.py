"""Scenario variants for the condition sweep (E11) and the robustness test (E12).

E12: gp_K4 and gp_K6s with a changed degradation process, see PERTURBATIONS at the end.

E11: a 2^6 factorial around a two-component gamma-process machine. Name: f2_<six digits>
(f4_<six digits> is the same condition with four components). Digit k is the level (0 = low, 1 = high) of factor k:

  1 set-up   saving for every further component replaced at the same visit: 0 / 50% of the mean replacement cost
  2 shared   share of the slower component's mean degradation that comes from the shared process: 0 / 60%
  3 c_D      downtime cost per unit time: 10 / 90
  4 life     mean lifetime in inspection intervals: 2 / 6
  5 hetero   identical components / lifetimes and costs 30% above and below the mean (the short-lived one is the expensive one)
  6 vol      variance-to-mean ratio of the degradation: 0.5 / 2

A factor changes only its own quantity. The mean lifetime, the mean replacement cost, the cost of
replacing a single component and each component's own degradation distribution stay as they are when
another factor moves (the shared share changes how the two components move together, not how fast
or how irregularly each one degrades).

Importing this module (done by cbm/__init__.py) adds all of these scenarios to config.SCENARIOS.
"""
from __future__ import annotations

import itertools

from .config import SCENARIOS, Scenario
from .degradation import GammaProcess

FACTORS = ("setup", "shared", "c_D", "life", "hetero", "vol")
LEVELS = {"setup": (0.0, 0.5), "shared": (0.0, 0.6), "c_D": (10.0, 90.0),
          "life": (2.0, 6.0), "hetero": (0.0, 0.3), "vol": (0.5, 2.0)}
DELTA, MEAN_C_R, TAU = 13.5, 47.5, 10.0


def cell(bits: str, K: int = 2) -> Scenario:
    """The scenario for a string of six 0/1 levels, in the order of FACTORS. Named f<K>_<bits>.
    With more than two components the lifetimes and costs are spread evenly between the two extremes."""
    v = {f: LEVELS[f][int(b)] for f, b in zip(FACTORS, bits)}
    h = v["hetero"]
    u = [1 - 2 * i / (K - 1) for i in range(K)]                # +1 .. -1: long-lived and cheap first
    life = [v["life"] * (1 + h * x) for x in u]                # in inspection intervals
    rate = [DELTA / (L * TAU) for L in life]                   # mean degradation per unit time
    shared_rate = v["shared"] * min(rate)
    beta = 1.0 / v["vol"]                                      # gamma increments: variance / mean = 1 / beta
    process = GammaProcess(alpha=tuple((r - shared_rate) * beta for r in rate), beta=(beta,) * K,
                           shared=(shared_rate * beta, beta) if shared_rate > 0 else None)
    return Scenario(f"f{K}_{bits}", process, delta=(DELTA,) * K,
                    c_R=tuple(MEAN_C_R * (1 - h * x) for x in u), c_I=12.0, c_D=v["c_D"], tau=TAU,
                    joint_discount=v["setup"] * MEAN_C_R)


CELLS = ["".join(b) for b in itertools.product("01", repeat=len(FACTORS))]
SCENARIOS.update({f"f2_{b}": cell(b) for b in CELLS})
# the same conditions with four components, for a check with trained agents where no exact optimum exists
SCENARIOS.update({f"f4_{b}": cell(b, 4) for b in CELLS})


# --- E12: the machine degrades differently from the model the policy was obtained on ---
# name -> change of a gamma-process scenario; registered as <base>_<name> for gp_K4 and gp_K6s.
PERTURBATIONS = {
    "rate70": ("rate", 0.70), "rate85": ("rate", 0.85), "rate115": ("rate", 1.15),
    "rate130": ("rate", 1.30), "rate150": ("rate", 1.50),   # every component, own and shared part
    "shared50": ("shared", 0.5), "shared200": ("shared", 2.0),   # the shared process only
    "vol200": ("vol", 2.0),                                  # twice the variance, same mean
    "one200": ("one", 2.0),                                  # component 1 alone degrades twice as fast (own part)
}


def perturb(sc: Scenario, kind: str, x: float, name: str) -> Scenario:
    p = sc.process
    alpha, beta, shared = list(p.alpha), list(p.beta), p.shared
    if kind == "rate":      # gamma shape scales the speed; variance / mean stays
        alpha, shared = [a * x for a in alpha], (shared[0] * x, shared[1])
    elif kind == "shared":
        shared = (shared[0] * x, shared[1])
    elif kind == "vol":     # shape / x and rate / x: same mean, variance times x
        alpha, beta, shared = [a / x for a in alpha], [b / x for b in beta], (shared[0] / x, shared[1] / x)
    elif kind == "one":
        alpha[0] *= x
    return sc.with_(name=name, process=GammaProcess(tuple(alpha), tuple(beta), shared, p.eta))


for _base in ("gp_K4", "gp_K6s"):
    SCENARIOS.update({f"{_base}_{n}": perturb(SCENARIOS[_base], kind, x, f"{_base}_{n}")
                      for n, (kind, x) in PERTURBATIONS.items()})
