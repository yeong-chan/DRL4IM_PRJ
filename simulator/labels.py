"""Display names of scenarios: gp_K2s_cal4_rt4 -> "GP-2B · calendar ×4 · stop 4".

The scenario key (cbm.config.SCENARIOS) stays the identifier everywhere: API, URLs, result folders, caches.
The display name is only what the screen shows. simulator/web/js/labels.js holds the same rules for the page;
tests/test_simulator_labels.py and simulator/web/tests/labels.test.mjs share one list of examples.

Machine: <process>-<components><letter>. CPP: A = independent shocks, B = shared shocks.
GP: A = the paper's wear rates, B = slow wear with a set-up cost, F = a cell of the E11 factorial.
Conditions follow, separated by " · ".
"""
from __future__ import annotations

import re

SEP = " · "
_MACHINE = re.compile(r"(cpp_[AB]|gp_K\d+s?|f\d+)(?:_(.+))?")
_FIXED = {"joint": "joint $60", "fr": "forced repair", "vol200": "variance ×2", "one200": "one component ×2"}
_PATTERNS = (
    (re.compile(r"cap(\d+)"), lambda m: [f"cap {m[1]}"]),
    (re.compile(r"cal(\d+)"), lambda m: [f"calendar ×{m[1]}"]),
    (re.compile(r"rt(\d+)"), lambda m: [f"stop {m[1]}"]),
    (re.compile(r"tau(\d+)"), lambda m: [f"τ {m[1]}"]),
    (re.compile(r"eta(\d+)"), lambda m: [f"step 0.{m[1]}"]),
    (re.compile(r"n(\d+)"), lambda m: [f"noise {m[1]}%"]),
    (re.compile(r"n(\d+)h(\d+)"), lambda m: [f"noise {m[1]}%", f"{m[2]} readings"]),
    (re.compile(r"rate(\d+)"), lambda m: [f"wear ×{int(m[1]) / 100:g}"]),
    (re.compile(r"shared(\d+)"), lambda m: [f"shared ×{int(m[1]) / 100:g}"]),
)


def _machine(base: str) -> str:
    if base.startswith("cpp_"):
        return f"CPP-2{base[-1]}"
    if base.startswith("f"):
        return f"GP-{base[1:]}F"
    slow = base.endswith("s")
    return f"GP-{base[4:-1] if slow else base[4:]}{'B' if slow else 'A'}"


def scenario_label(name: str) -> str:
    """The display name of a scenario key; a key this does not understand comes back as it is."""
    m = _MACHINE.fullmatch(name or "")
    if not m:
        return name
    base, rest = m[1], m[2]
    tokens = rest.split("_") if rest else []
    if base.startswith("f"):                       # E11: the six factor levels, as they are
        return SEP.join([_machine(base), *tokens]) if len(tokens) == 1 and re.fullmatch(r"[01]{6}", tokens[0]) else name
    parts = [_machine(base)]
    for tok in tokens:
        if tok == "blind" and parts[-1].startswith("calendar"):
            parts[-1] = "hidden " + parts[-1]
            continue
        if tok in _FIXED:
            parts.append(_FIXED[tok])
            continue
        for pattern, words in _PATTERNS:
            hit = pattern.fullmatch(tok)
            if hit:
                parts += words(hit)
                break
        else:
            return name
    return SEP.join(parts)
