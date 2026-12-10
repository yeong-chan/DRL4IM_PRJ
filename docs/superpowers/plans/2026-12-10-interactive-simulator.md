# Maintenance Twin (interactive simulator) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local web app (`python -m simulator`) for the final-presentation demo. Several maintenance
policies run side by side on the same degradation paths in a 3D factory view, with live KPI charts, an
explanation panel, a batch mode that reproduces the report's numbers, and one preset per experiment.

**Architecture:** A FastAPI backend wraps the existing research code (`cbm/`, `policies/`, `agents/`,
`scripts/`) and does not reimplement it. A lockstep engine runs one `CBMEnv` per method on a shared
degradation path and returns the whole episode as JSON. The browser animates that JSON client-side. Batch runs
stream over a WebSocket from a process pool. The frontend is Preact + htm + Three.js + ECharts as ES modules
vendored under `simulator/web/vendor/`: no npm install, no build step, works offline.

**Tech Stack:** Python 3.12 (numpy, torch CPU, gymnasium, pandas, scikit-learn), FastAPI + uvicorn + httpx (tests);
Preact 10, htm 3, three.js (r17x) with OrbitControls / CSS2DRenderer / UnrealBloomPass, ECharts 5; Node 24 only
for `npm pack` (vendoring) and `node --test` (pure JS tests).

**Spec:** `docs/superpowers/specs/2026-12-10-interactive-simulator-design.md`

## Global Constraints

- Python: `PY=/c/Users/hani0/.venvs/drl4im/Scripts/python.exe` (PowerShell: `& C:\Users\hani0\.venvs\drl4im\Scripts\python.exe`). Run everything from the repo root as modules; tests with `$PY -m pytest`.
- The behaviour of `cbm/`, `policies/`, `agents/`, `scripts/` must not change. The only edit there is adding `save`/`load` to `agents/tabular.py`.
- Nothing is written into `results/` except `results/<tabular run>/q_table.npz`.
- DP cache directory: env var `DRL4IM_SIM_CACHE`, default `~/.cache/drl4im-sim` (outside OneDrive). W is stored as float64.
- DP settings are fixed to those of `scripts/headroom.py`: grid `n=40`, `n_paths=20_000`, `GridModel` default seed 123.
- Test episodes: seeds `10_000 + i`, as in `cbm.metrics.evaluate`.
- Lockstep RNG: `gymnasium.utils.seeding.np_random(seed)[0]`.
- Every web asset is local (`simulator/web/vendor/`). No CDN URL may appear in any file served at runtime.
- UI language: English by default, Korean toggle. In Korean, NN/algorithm terms stay in English (Q, DDQN, network, reward centering, dueling, tabular, …).
- Themes: dark is the default (background `#0E1116`, panels `#161B22`); light is a toggle.
- At most 6 lines (methods) at once. No parameter sliders anywhere.
- Server: host `127.0.0.1`, port `8765`.
- Batch workers call `torch.set_num_threads(1)`.
- **No git commits by the executor.** Each task ends with a checkpoint: list the changed files and a short English one-line message without any `Co-Authored-By` line. The user commits in PowerShell.

## Review Focus

1. **An uploaded model whose `q.pt` does not fit its `config.json`, or fits another scenario:** expect a 422 with a readable message and no server crash. The test goes in Task 9.
2. **A DP method on a scenario whose cache is cold:** the request must not hang for ~90 s without feedback. Expect a 409 `dp_cache_cold`, then a solve job with status polling. Tests go in Tasks 2 and 9.
3. **Every line is down for a whole interval** (e.g. paper rule "a: do nothing"): expect `path: null` for that interval, no RNG draw, and an episode that still has `n_steps` steps. The test goes in Task 6.
4. **Six components with 64 actions in the Explain panel:** expect at most 8 actions, the chosen one always included. The test goes in Task 3.
5. **A batch that is cancelled or whose WebSocket disconnects:** expect pending futures to be cancelled and a second batch to start and finish normally. The test goes in Task 9.

---

## File map

```
agents/tabular.py                      + save(path), load(path)                     (Task 5)
simulator/__init__.py                  empty
simulator/__main__.py                  CLI: uvicorn + open browser                  (Task 9)
simulator/registry.py                  run discovery, config inference, method keys (Tasks 1, 4)
simulator/dpcache.py                   DP solve/cache, model without _simulate      (Task 2)
simulator/adapters.py                  Method wrapper, ConditionTree, explain data   (Task 3)
simulator/warm.py                      python -m simulator.warm                      (Task 5)
simulator/engine.py                    lockstep episode, batch stream, statistics    (Tasks 6, 7)
simulator/presets.py                   experiment presets                            (Task 8)
simulator/references.py                saved eval means, README/log values           (Task 8)
simulator/server.py                    FastAPI app                                   (Task 9)
simulator/shoot.py                     headless Edge screenshots                     (Task 10)
simulator/web/index.html, css/tokens.css, css/app.css
simulator/web/js/app.js, api.js, url.js, i18n.js, player.js, scene3d.js, charts.js
simulator/web/js/components/{Header,PresetMenu,MethodsDrawer,KpiPanel,Timeline,ExplainPanel,BatchView,InfoCard,Toast}.js
simulator/web/vendor/...               preact, hooks, htm, three (+addons), echarts, fonts
simulator/web/tests/{player,i18n,url}.test.mjs                                       (node --test)
tests/test_simulator_registry.py, test_simulator_dpcache.py, test_simulator_adapters.py,
tests/test_simulator_engine.py, test_simulator_presets.py, test_simulator_api.py, test_tabular_io.py
requirements.txt                       + fastapi, uvicorn, httpx                     (Task 9)
README.md                              + section "Interactive simulator"             (Task 13)
```

### Method keys (used by every task)

| Key | Meaning | Source |
|---|---|---|
| `dp:finite`, `dp:stationary` | exact optimum (K=2) | `dpcache.dp_policy` |
| `paper:a` … `paper:e` | paper fixed rules (b, c only for K=2) | `policies.fixed.paper_baselines(K)`, in the order a, b, c, d, e |
| `rule:<name>` | `name` ∈ blind, single, two, phase2, phase3, advance | `results/headroom_<sc>.json` → `policies["rule-<name>"]`, via `scripts.extract_rules.rule_from_record` |
| `rule:<name>@<base>` | the rule tuned on another scenario (E12) | `results/headroom_<base>.json` |
| `rule:cd-f<f>` | rule tuned with failure penalty f (E5/E8) | `results/heuristic_cd_opportunistic_f<f>_<sc>.json` → `Opportunistic(params[:K], params[K:])` |
| `tree:<depth>:<source>` | extracted tree | `results/rules_<source>.json` → `trees[str(depth)]["replace_when"]`; its `scenario` must equal the current one |
| `run:<folder>` | learned run (DQN / DDQN / Multi-Critic / tabular) | `results/<folder>/` |
| `upload:<id>` | uploaded model | upload directory |

---

### Task 1: Run discovery and loading of learned runs

**Files:**
- Create: `simulator/__init__.py` (empty), `simulator/registry.py`
- Test: `tests/test_simulator_registry.py`

**Interfaces:**
- Produces:
  - `RESULTS = Path("results")`
  - `@dataclass(frozen=True) class RunInfo: folder: str; method: str; scenario: str; seed: int; family: str; algo: str; tag: str; has_config: bool`
    - `family` ∈ {"dqn", "multicritic", "tabular"}
    - `algo` ∈ {"DQN", "DDQN", "Multi-Critic DDQN", "Multi-Critic DQN", "MC control", "SARSA", "Q-learning"}
  - `parse_run_name(folder: str) -> tuple[str, str, int] | None` → `(method, scenario, seed)`. Strip `_s(\d+)$`, then take the longest suffix after a `_` that is a key of `cbm.config.SCENARIOS`.
  - `scan_runs(results: Path = RESULTS) -> list[RunInfo]`: folders containing `q.pt` or `q_table.npz` whose method matches one of
    - `^(dqn|ddqn)(-.+)?$`
    - `^mc(dqn|ddqn)-f([\d.]+)-r([\d.]+)(-.+)?$`
    - `^(mc|sarsa|qlearning)_b(\d+)$`
  - `run_meta(results: Path, folder: str) -> dict`: `config.json` if present; otherwise inferred for methods `dqn`, `ddqn`, `mc(d)dqn-f<f>-r<r>` without a tag. Inferred values: `DQNConfig()` defaults with `double` from the prefix and `seed` from the folder; `multicritic` true for `mc…`; `w = [c_D, 1.0, f, r]`. Raises `ValueError` for anything else without a config.
  - `load_learned(results: Path, folder: str)` → a ready `DQNAgent` / `MultiCriticAgent` (built like `scripts.train_dqn.build_agent`, then `.load(q.pt)`) or a `TabularAgent` (Task 5 adds `load`).

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `$PY -m pytest tests/test_simulator_registry.py -v`. Expected: FAIL with `ModuleNotFoundError: simulator.registry`.

- [ ] **Step 3: Implement `RunInfo`, `parse_run_name`, `scan_runs`, `run_meta`, `load_learned` in `simulator/registry.py`**

Import `cbm` (which registers the variant scenarios) before reading `SCENARIOS`. Tabular folders are listed only when `q_table.npz` exists.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `$PY -m pytest tests/test_simulator_registry.py -v`. Expected: all PASS. If an inferred run fails to reproduce, report which one and stop; do not change the tolerance.

- [ ] **Step 5: Checkpoint.** Files: `simulator/__init__.py simulator/registry.py tests/test_simulator_registry.py`. Message: `Add simulator run registry`

---

### Task 2: DP solve and cache

**Files:**
- Create: `simulator/dpcache.py`
- Test: `tests/test_simulator_dpcache.py`

**Interfaces:**
- Produces:
  - `GRID = 40`, `PATHS = 20_000`
  - `class DPCacheCold(Exception)`, with attribute `.scenario: str`
  - `cache_dir() -> Path`: env `DRL4IM_SIM_CACHE` or `Path.home() / ".cache" / "drl4im-sim"`; created on use.
  - `cache_path(name: str) -> Path`: `cache_dir() / f"dp_{name}_n{GRID}_p{PATHS}.npz"`
  - `is_cached(name: str) -> bool`
  - `solve(sc: Scenario) -> Path`: `GridModel(sc, n=GRID, n_paths=PATHS).solve_finite()`. Saves `Wf` (float64, shape `(n_steps, S)`) and `total` with `np.savez_compressed`. Writes to a temp name, then `os.replace`.
  - `shell_model(sc: Scenario, n: int = GRID) -> GridModel`: `GridModel.__new__` + the attributes set in `GridModel.__init__` before `_simulate` (sc, n, K, m, S, base, nodes, failed, down), then `_actions()`. Never calls `_simulate`.
  - `dp_policy(sc: Scenario, kind: str) -> DPPolicy`:
    - `kind="finite"` → `DPPolicy(g, Wf)`
    - `kind="stationary"` → `DPPolicy(g, g.mid_cycle(Wf), periodic=True)`
    - raises `DPCacheCold(sc.name)` when not cached; asserts `sc.K == 2`.

- [ ] **Step 1: Write the failing tests** (session fixture sets `DRL4IM_SIM_CACHE` to a `tmp_path_factory` directory)

```python
def test_cold_cache_raises(tmp_cache):
    with pytest.raises(DPCacheCold):
        dp_policy(SCENARIOS["cpp_A"], "finite")

def test_shell_model_never_simulates(monkeypatch):
    monkeypatch.setattr(GridModel, "_simulate", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    g = shell_model(SCENARIOS["gp_K2s_cap1"])
    assert g.A == len(SCENARIOS["gp_K2s_cap1"].actions) and g.S == 42 ** 2

@pytest.mark.parametrize("name,kind,folder", [("cpp_A", "finite", "dp-finite_cpp_A_s0"),
                                              ("cpp_A", "stationary", "dp-stationary_cpp_A_s0")])
def test_cached_dp_reproduces_saved_eval(tmp_cache, name, kind, folder):
    sc = SCENARIOS[name]
    if not is_cached(name):
        solve(sc)                      # ~90 s once per session
    got = evaluate(sc, dp_policy(sc, kind), n_episodes=30)
    saved = pd.read_csv(f"results/{folder}/eval.csv").head(30)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], rtol=0, atol=1e-9)
```

- [ ] **Step 2: Run to make sure it fails**

Run: `$PY -m pytest tests/test_simulator_dpcache.py -v`. Expected: FAIL, module missing.

- [ ] **Step 3: Implement `simulator/dpcache.py`** with the interface above.

- [ ] **Step 4: Run to make sure it passes**

Run: `$PY -m pytest tests/test_simulator_dpcache.py -v`. Expected: PASS (about 2 min).

- [ ] **Step 5: Checkpoint.** Files: `simulator/dpcache.py tests/test_simulator_dpcache.py`. Message: `Add DP cache for the simulator`

---

### Task 3: Method adapter, tree policy and explain data

**Files:**
- Create: `simulator/adapters.py`
- Test: `tests/test_simulator_adapters.py`

**Interfaces:**
- Consumes: `load_learned` (Task 1), `dp_policy` (Task 2), `scripts.extract_rules.features`, `policies.threshold.*`, `policies.fixed.*`, `cbm.env.action_to_vec`.
- Produces:
  - `class Method` with:
    - constructor `Method(key: str, label: str, kind: str, policy, sc: Scenario, view: Callable | None = None, trained_on: str | None = None)`; `view=None` means identity
    - attributes `key: str`, `label: str`, `kind: str`, `policy`, `sc: Scenario`, `view: Callable[[np.ndarray], np.ndarray]`, `trained_on: str | None`
    - `kind` ∈ {"dp", "paper", "rule", "tree", "dqn", "multicritic", "tabular"}
    - methods `bind(sc)`, `reset()`, `act(obs) -> int`, `explain(obs) -> dict`, `lane_meta() -> dict`
    - `act` and `explain` apply `view` first. `bind`/`reset` forward to the policy when it has them, so a `Method` works with `cbm.metrics.run_episode`.
  - `blind_view(K: int) -> Callable`: returns `obs[:2*K]`.
  - `class ConditionTree(policies.threshold.Rule)`:
    - `__init__(self, sc, boxes: list[list[dict]])`: `boxes[i]` is component i's `replace_when` list.
    - A box matches when, for every feature, `lo < value <= hi`, with `None` meaning unbounded. Values come from `features(sc, obs, i)`.
    - `act` = `vec_to_action(self.limit(rep | failed, failed, ratio, ratio))`, exactly as `scripts.extract_rules.TreePolicy`.
    - `matched(obs) -> list[dict | None]`: the box that matched, per component.
  - Explain dicts. Every dict has `"type"`, and `"chosen": int` (integer action):
    - `"q"` (dqn, multicritic, tabular):
      - `actions: [{"a": int, "vec": [0/1]*K, "cost": float}]`, sorted by cost ascending; at most 8, the chosen one always included;
      - `units: "cost" | "relative"`; `"relative"` when `cfg.center`;
      - multicritic adds `per_objective: {"downtime"|"replacement_cost"|"system_failure"|"n_replacements": [cost per listed action]}`;
      - tabular adds `state_bins: [int]*K`;
      - cost = `-scalarized_q * agent.reward_scale` (DQN / Multi-Critic). Per-objective cost m = `-q[m] * scales[m] * w[m]`. Tabular: `-Q[s] * reward_scale`.
    - `"dp"`: `actions` as above with `cost = DPPolicy.q_values(obs)`. Must be computed **before** `act`, since `act` advances `t`.
    - `"rule"`:
      - `levels: [float]*K`, `failed: [bool]*K`, `theta_L: [float]*K`, `theta_U: [float]*K`, `visit: bool`;
      - `reasons: [ "failed" | "trigger" | "opportunistic" | "capped" | null ]*K`;
      - `group: "off-peak" | "peak" | "last off-peak" | null`.
      - `SingleThreshold`: `theta_L = theta_U = theta`.
      - `Advance`: the lowered `hi` and `lo = min(theta_L, hi)`, as in `Advance.act`.
      - `Phased`: the row of the active group. Group names: phase2 `["off-peak", "peak"]`, phase3 `["off-peak", "peak", "last off-peak"]`.
    - `"tree"`: `components: [{"replace": bool, "box": dict | null, "features": dict}]`
    - `"fixed"`: `replace: [0/1]*K` for `Constant`; `rule: "replace_failed"` for `ReplaceFailed`.
  - `lane_meta()` → `{"theta_L": [..] | None, "theta_U": [..] | None}`, static thresholds for Single/Opportunistic, otherwise None.

- [ ] **Step 1: Write the failing tests**

```python
def test_tree_reproduces_saved_eval():
    sc = SCENARIOS["gp_K2s_cap1"]
    rec = json.loads(Path("results/rules_ddqn-v2_gp_K2s_cap1_s0.json").read_text())
    m = Method("tree:3:ddqn-v2_gp_K2s_cap1_s0", "t", "tree", ConditionTree(sc, rec["trees"]["3"]["replace_when"]), sc)
    got = evaluate(sc, m, n_episodes=20)
    saved = pd.read_csv("results/tree3-ddqn-v2_gp_K2s_cap1_s0/eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)

def test_rule_explain_reasons():
    sc = SCENARIOS["cpp_A"]
    rule = Opportunistic([0.55, 0.55], [0.7, 0.7])
    m = Method("rule:two", "r", "rule", rule, sc); m.bind(sc)
    obs = np.array([1, 1, 0.72, 0.60], np.float32)      # C1 above theta_U, C2 above theta_L only
    e = m.explain(obs)
    assert e["visit"] and e["reasons"] == ["trigger", "opportunistic"] and e["chosen"] == m.act(obs) == 3

def test_q_explain_top8_keeps_chosen():
    sc = SCENARIOS["gp_K6s"]
    m = Method("run:ddqn-v2_gp_K6s_s0", "d", "dqn", load_learned(RESULTS, "ddqn-v2_gp_K6s_s0"), sc)
    obs, _ = CBMEnv(sc).reset(seed=1)
    e = m.explain(obs)
    assert e["type"] == "q" and len(e["actions"]) == 8 and e["chosen"] in [x["a"] for x in e["actions"]]
    assert e["units"] == "relative"

def test_blind_view_runs_blind_agent_on_calendar_scenario():
    sc = SCENARIOS["gp_K2s_cal4"]
    agent = load_learned(RESULTS, "ddqn-v2_gp_K2s_cal4_blind_s0")
    m = Method("run:ddqn-v2_gp_K2s_cal4_blind_s0", "b", "dqn", agent, sc, view=blind_view(2))
    got = evaluate(sc, m, n_episodes=10)
    saved = pd.read_csv("results/ddqn-v2_gp_K2s_cal4_blind_s0/eval.csv").head(10)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)
```

- [ ] **Step 2: Run to make sure it fails.** `$PY -m pytest tests/test_simulator_adapters.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement `simulator/adapters.py`** with the interface above.
- [ ] **Step 4: Run to make sure it passes.** Same command → PASS.
- [ ] **Step 5: Checkpoint.** Files: `simulator/adapters.py tests/test_simulator_adapters.py`. Message: `Add method adapters with explain data`

---

### Task 4: Method keys, catalog and compatibility

**Files:**
- Modify: `simulator/registry.py`
- Test: `tests/test_simulator_registry.py` (add)

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `build_method(key: str, sc: Scenario, results: Path = RESULTS, upload_dir: Path | None = None) -> Method`
    - Raises `KeyError` for an unknown or missing source, `ValueError` for an incompatible model, `DPCacheCold` from Task 2.
    - Learned models with obs dim `2K` on a scenario with a visible calendar, the same `c_D_profile` and `show_calendar=False` in their training scenario get `view=blind_view(K)`.
    - `trained_on` = the training scenario name when it differs from `sc.name`.
  - `compatibility(train_sc: Scenario, sc: Scenario) -> tuple[bool, str | None, bool]` → `(ok, reason, needs_blind_view)`
    - ok when `obs_dim` and `len(actions)` match, or in the blind case above;
    - tabular also requires no cap and no calendar on `sc`;
    - `reason` ∈ {None, "obs_dim", "actions", "tabular_plain_only"}.
  - `method_catalog(sc: Scenario, results: Path = RESULTS, uploads: dict[str, dict] | None = None) -> list[dict]`
    - entry: `{"key", "label", "group", "kind", "compatible", "reason", "trained_on", "seed", "saved_cost", "algo", "tag"}`
    - `group` ∈ {"optimal", "paper", "rules", "trees", "learned", "uploaded"}
    - `saved_cost` = mean `cost_rate` of the run's `eval.csv` when the run was trained on `sc`, else None. Cached per folder with `functools.lru_cache`.
    - "optimal" appears only for K = 2. "rules" lists every `rule-*` record in `headroom_<sc>.json`, every `heuristic_cd_opportunistic_f*_<sc>.json`, and for an E12 scenario (`<base>_<pert>`) also `rule:blind@<base>`.
  - `resolve_key(key: str, sc: Scenario, results: Path = RESULTS) -> bool`: source exists and is compatible. Does not build DP.
  - Labels (exact):
    - `dp:finite` "Optimum (DP)"; `dp:stationary` "Optimum, stationary (DP)";
    - `paper:e` "Paper e · replace failed" (a: "do nothing", b: "replace C1", c: "replace C2", d: "replace all");
    - `rule:two` "Tuned rule · two-level"; `rule:blind` "Tuned rule" (+ " · calendar-blind" on calendar scenarios); `rule:single` "Tuned rule · single threshold"; `rule:phase2` "Tuned rule · peak/off-peak"; `rule:phase3` "Tuned rule · 3 calendar groups"; `rule:advance` "Tuned rule · with advance";
    - `rule:blind@gp_K4` "Tuned rule · tuned on gp_K4"; `rule:cd-f150` "Tuned rule · failure penalty 150";
    - `tree:3:ddqn-v2_gp_K2s_cap1_s0` "Tree depth 3 ← DDQN-v2 s0"; `tree:3:dp_gp_K2s_cap1_s0` "Tree depth 3 ← optimum";
    - runs: `"{algo}{-tag if tag != 'base'} · s{seed}"`, e.g. "DDQN-v2 · s0", "DDQN · s0", "Multi-Critic DDQN-v2 · f150 · s0", "Q-learning · 5 bins · s1".

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run to make sure they fail.** `$PY -m pytest tests/test_simulator_registry.py -v` → new tests FAIL.
- [ ] **Step 3: Implement `build_method`, `compatibility`, `method_catalog`, `resolve_key` in `simulator/registry.py`.**
- [ ] **Step 4: Run to make sure they pass.** Same command → all PASS.
- [ ] **Step 5: Checkpoint.** Files: `simulator/registry.py tests/test_simulator_registry.py`. Message: `Add method keys and compatibility to the registry`

---

### Task 5: Tabular save/load and the warm-up command

**Files:**
- Modify: `agents/tabular.py` (add methods only)
- Create: `simulator/warm.py`
- Test: `tests/test_tabular_io.py`

**Interfaces:**
- Produces:
  - `TabularAgent.save(path)`: writes `np.savez_compressed(path, Q=self.Q, n_bins=…, algo=…, seed=…)`.
  - `TabularAgent.load(path)`: sets `self.Q`; asserts the shape matches.
  - `registry.load_learned` for a tabular folder: `TabularAgent(SCENARIOS[sc], TabularConfig(algo, n_bins, seed=seed))` then `.load(q_table.npz)`.
  - `python -m simulator.warm [--dp] [--tabular] [--workers N]` (no flag = both):
    - DP for the K=2 scenarios that any preset uses (Task 8's `presets.dp_scenarios()`) when not cached.
    - Retrains every tabular folder in `results/` (`(mc|sarsa|qlearning)_b<bins>_<sc>_s<seed>`) with `TabularConfig(algo, n_bins=bins, episodes=5000, seed=seed)`. Saves `q_table.npz` into that folder and compares 1000 episodes with its `eval.csv`.
    - Uses `ProcessPoolExecutor(max_workers=N or max(1, os.cpu_count() - 4))`.
    - Prints one line per job and a final table. Exits 1 if any reproduction differs.

- [ ] **Step 1: Write the failing test**

```python
def test_tabular_retrain_save_load_reproduces(tmp_path):
    sc = SCENARIOS["cpp_A"]
    a = TabularAgent(sc, TabularConfig(algo="qlearning", n_bins=5, episodes=5000, seed=1)); a.train()
    a.save(tmp_path / "q_table.npz")
    b = TabularAgent(sc, TabularConfig(algo="qlearning", n_bins=5, seed=1)); b.load(tmp_path / "q_table.npz")
    got = evaluate(sc, b, n_episodes=20)
    saved = pd.read_csv("results/qlearning_b5_cpp_A_s1/eval.csv").head(20)
    np.testing.assert_allclose(got["cost_rate"], saved["cost_rate"], atol=1e-9)
```

- [ ] **Step 2: Run to make sure it fails.** `$PY -m pytest tests/test_tabular_io.py -v` → FAIL (`save` missing).
- [ ] **Step 3: Add `save`/`load` to `agents/tabular.py`; write `simulator/warm.py`.** The `--dp` branch calls `presets.dp_scenarios()`, which exists from Task 8. Until then, guard it with a clear message. Rerun warm after Task 8.
- [ ] **Step 4: Run the test, then `$PY -m simulator.warm --tabular`.** Expected:
  - the test PASSes;
  - warm writes `q_table.npz` into every tabular run folder and prints `all reproduced`.
- [ ] **Step 5: Checkpoint.** Files: `agents/tabular.py simulator/warm.py tests/test_tabular_io.py`. Message: `Save tabular Q tables; add simulator warm-up`. Do not include the `q_table.npz` files; the user decides about those.

---

### Task 6: Lockstep live episode

**Files:**
- Create: `simulator/engine.py`
- Test: `tests/test_simulator_engine.py`

**Interfaces:**
- Consumes: `Method` (Task 3), `build_method` (Task 4).
- Produces:
  - `class SharedPath`: `K`; `load(times, incs)`; `sample_path(rng, tau)` returns the loaded arrays (ignores `rng`).
  - `scenario_info(sc) -> dict`:
    - `{"name", "K", "tau", "n_steps", "H", "c_I", "c_D", "c_R", "delta", "joint_discount"}`;
    - `"calendar"`: the multipliers per position, or `[]`;
    - `"show_calendar", "cap", "forced_repair"`;
    - `"process"`: "cpp" | "gamma"; `"shared"`: bool.
  - `run_lockstep(sc: Scenario, methods: list[Method], seed: int, frames: int = 20) -> dict`. Episode JSON (the contract with the frontend):
    ```
    {"scenario": scenario_info, "seed": int,
     "lanes": [{"key", "label", "kind", "trained_on", "meta": lane_meta()}],
     "steps": [ {"j": int,
                 "path": null | {"t": [float], "cum": [[float]*K], "shock": [null|"shared"|int]},   # cum in d/δ units, t in (0, tau]
                 "lanes": [{"level": [float]*K, "failed": [bool]*K, "action": int, "replace": [0/1]*K,
                            "post": [float]*K, "ran": bool, "t_fail": float|null, "end": [float]*K,
                            "cost": {"I": float, "D": float, "R": float}, "failure": 0|1, "n_rep": int,
                            "explain": dict}]} ],
     "totals": [ {same keys as cbm.metrics.run_episode} ]}
    ```
- Algorithm (the part the signature does not determine):
  - `rng = seeding.np_random(seed)[0]`. Each line gets `env = CBMEnv(sc.with_(process=shared))`, `bind`/`reset` as in `run_episode`.
  - Per interval j:
    1. obs of every line;
    2. `explain` then `act`;
    3. a line runs when no component is failed after its replacement, with forced repair applied;
    4. if any line runs: `times, incs = sc.process.sample_path(rng, sc.tau)`, then `shared.load(...)`; else `path = null` and no draw;
    5. `env.step(action)` for every line;
    6. `t_fail = tau - info["downtime_raw"]` when `info["cost_vec"][2] == 1`.
  - Gamma paths are downsampled to `frames` points (every `len(t)//frames`-th, always keeping the last). CPP keeps every event. `shock` is `"shared"` when `sc.process.shared` is set and every component got the same positive increment, else the index of the component hit (gamma: `null`).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("key", ["rule:blind", "paper:e", "run:ddqn-v2_cpp_A_s0", "paper:a"])
@pytest.mark.parametrize("seed", [10_000, 10_007])
def test_single_line_equals_run_episode(key, seed):
    sc = SCENARIOS["cpp_A"]
    ep = run_lockstep(sc, [build_method(key, sc)], seed)
    ref = run_episode(CBMEnv(sc), build_method(key, sc), seed)
    assert ep["totals"][0]["cost_rate"] == pytest.approx(ref["cost_rate"], abs=1e-9)
    assert len(ep["steps"]) == sc.n_steps

def test_all_lines_down_draws_no_path():
    sc = SCENARIOS["cpp_A"]
    ep = run_lockstep(sc, [build_method("paper:a", sc)], 10_000)
    assert any(s["path"] is None for s in ep["steps"])          # once failed, "do nothing" never runs again
    assert all(not l["ran"] for s in ep["steps"] if s["path"] is None for l in s["lanes"])

def test_lines_share_the_path():
    sc = SCENARIOS["gp_K2"]
    ep = run_lockstep(sc, [build_method(k, sc) for k in ("rule:blind", "run:ddqn-v2_gp_K2_s0")], 10_001)
    s = ep["steps"][0]
    for lane in s["lanes"]:
        if lane["ran"] and lane["t_fail"] is None:
            np.testing.assert_allclose(lane["end"], np.array(lane["post"]) + np.array(s["path"]["cum"][-1]), atol=1e-9)
    assert len(s["path"]["t"]) <= 21
```

- [ ] **Step 2: Run to make sure they fail.** `$PY -m pytest tests/test_simulator_engine.py -v` → FAIL.
- [ ] **Step 3: Implement `SharedPath`, `scenario_info`, `run_lockstep`.**
- [ ] **Step 4: Run to make sure they pass.** Same command → PASS.
- [ ] **Step 5: Checkpoint.** Files: `simulator/engine.py tests/test_simulator_engine.py`. Message: `Add lockstep episode engine`

---

### Task 7: Batch evaluation stream and statistics

**Files:**
- Modify: `simulator/engine.py`
- Test: `tests/test_simulator_engine.py` (add)

**Interfaces:**
- Produces:
  - `summarize_costs(x: np.ndarray) -> dict`: `{"n", "mean", "sd", "ci95", "p95", "p99", "cvar5"}`
    - `ci95 = 1.96 * sd / sqrt(n)` (sd with ddof=1);
    - `cvar5` = mean of the `ceil(0.05 n)` largest values.
  - `paired_gap(x: np.ndarray, ref: np.ndarray) -> dict`: `{"gap", "gap_pct", "ci95_pct", "within_0_5", "within_1"}`
    - `gap_pct = 100 * mean(x - ref) / mean(ref)`;
    - `within_q` is true when `[gap_pct ± ci95_pct]` lies inside `±q`.
  - `batch_stream(sc_name: str, keys: list[str], n: int, *, results: Path = RESULTS, upload_dir: Path | None = None, ref: str | None = None, seed0: int = 10_000, chunk: int = 25, workers: int | None = None, record_q: bool = False, stop: threading.Event | None = None) -> Iterator[dict]`. Messages:
    - `{"type": "start", "keys": keys, "n": n}`
    - `{"type": "progress", "key": str, "done": int, "rows": [{"seed", "cost_rate", "tc_I", "tc_D", "tc_R", "n_system_failures", "n_replacements", "downtime_raw", ("q_pred", "realised")}]}`
    - `{"type": "done", "stats": {key: summarize_costs}, "gaps": {key: paired_gap vs ref (default keys[0])}, "qbias": {key: {"predicted": float, "realised": float}} (only with record_q)}`
    - `{"type": "cancelled"}` when `stop` is set.
  - Worker function `_batch_chunk(results, upload_dir, sc_name, key, start, count, record_q) -> list[dict]`:
    - module-level, so it pickles under spawn;
    - builds the method once per process (`functools.lru_cache` on a helper);
    - each episode goes through `cbm.metrics.run_episode`.
    - With `record_q`, for dqn/multicritic it records the mean predicted cost of the chosen action along the episode (`q_pred`). `realised` = `-(tc_D + tc_R) / n_steps / (1 - gamma)`, as in `scripts/q_overestimation.py`.
  - Pool: `ProcessPoolExecutor(max_workers=workers or min(12, os.cpu_count() - 2), initializer=_init_worker)`, where `_init_worker` sets `torch.set_num_threads(1)`. Results are yielded with `as_completed`. On `stop`: `shutdown(cancel_futures=True)`.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run to make sure they fail.** `$PY -m pytest tests/test_simulator_engine.py -v` → new tests FAIL.
- [ ] **Step 3: Implement `summarize_costs`, `paired_gap`, `batch_stream`, `_batch_chunk`, `_init_worker`.**
- [ ] **Step 4: Run to make sure they pass.** Same command → PASS.
- [ ] **Step 5: Checkpoint.** Files: `simulator/engine.py tests/test_simulator_engine.py`. Message: `Add batch evaluation stream`

---

### Task 8: Presets and reference values

**Files:**
- Create: `simulator/presets.py`, `simulator/references.py`
- Test: `tests/test_simulator_presets.py`

**Interfaces:**
- Consumes: `resolve_key` (Task 4).
- Produces:
  - `PRESETS: list[dict]`. Each entry:
    - `{"id", "group": "scene" | "experiment" | "info", "hotkey": "1" | "2" | "3" | None, "title": {"en", "ko"}, "question": {"en", "ko"}, "scenarios": [str], "scenario": str, "methods": [template], "options": {...}, "panels": [str]}`
    - `options` keys: `explain` (bool), `pause_on_decision` (bool), `focus` (template | None), `mode` ("live" | "batch"), `factor_pills` (bool, E11).
    - `panels` ⊆ {"pareto", "qbias", "tail", "acquisition"}.
    - In method templates, `{sc}` = the current scenario and `{base}` = the base of an E12 scenario (`gp_K4` / `gp_K6s`). `"a|b"` takes the first alternative that resolves.
  - `preset(pid: str) -> dict`
  - `methods_for(p: dict, scenario: str, results: Path = RESULTS) -> list[str]`: expands templates, keeps resolvable keys, keeps the order, at most 6.
  - `public_presets() -> list[dict]`: JSON for `/api/presets`.
  - `dp_scenarios() -> list[str]`: every K=2 scenario in any preset whose methods include `dp:*`.
  - `references.README_TABLE`: README "Cost rate by scenario" values. Key = scenario; value = `{"dp:finite": 5.061, "rule:blind": 5.066, "ddqn": (5.217, 0.174), "ddqn-v2": (5.072, 0.005)}` for all five rows. Note: "README · mean ± SD over 5 seeds".
  - `references.reference_values(results: Path, sc: Scenario, keys: list[str]) -> dict[str, dict]`: `{"saved": float | None, "saved_from": str | None, "report": float | None, "report_note": str | None}`
    - `saved_from` = the `eval.csv` folder: `run:` → its folder, or `cross-<method>_<sc>_s<seed>` when `trained_on` differs;
    - `dp:*` → `dp-<kind>_<sc>_s0`; `rule:<n>` → `rule-<n>_<sc>_s0`; `rule:blind@<base>` → `cross-rule_<sc>_s0`;
    - `tree:<d>:<method>_<sc>_s<seed>` → `tree<d>-<method>_<sc>_s<seed>`;
    - `paper:*` → `report` = `paper` column of `results/e0_validation.csv`, note "Paper value; a–d in the validation exclude the first replacement round".
- Preset table (exact content; titles EN, then KO):

| id | hotkey | scenarios (first = default) | methods | options / panels |
|---|---|---|---|---|
| `scene1` "Same shocks, side by side" / "같은 충격, 나란히" | 1 | cpp_A | dp:finite, rule:blind, run:ddqn-v2_{sc}_s0, run:ddqn_{sc}_s0, paper:e | |
| `scene2` "Where RL wins: production calendar" / "RL이 앞서는 조건: production calendar" | 2 | gp_K2s_cal8 | dp:finite, rule:blind, rule:phase2, run:ddqn-v2_{sc}_s0 | |
| `scene3` "Why did it replace?" / "왜 교체했나?" | 3 | gp_K2s_cal8 | as scene2 | explain, pause_on_decision, focus run:ddqn-v2_{sc}_s0 |
| `e0` Paper baselines | | cpp_A, cpp_B, gp_K2 | paper:a … paper:e | |
| `e1` Tuned threshold rules (E1–E2) | | cpp_A, cpp_B, gp_K2, gp_K4, gp_K6s | rule:single, rule:two, paper:e | |
| `e3` Tabular agents (E3, E18) | | cpp_A | dp:finite, run:qlearning_b5_{sc}_s1, run:sarsa_b5_{sc}_s1, run:mc_b5_{sc}_s1, run:qlearning_b10_{sc}_s1, run:qlearning_b20_{sc}_s1 | |
| `e4` DQN vs DDQN (E4) | | cpp_A, cpp_B, gp_K2 | run:dqn_{sc}_s0, run:ddqn_{sc}_s0, run:dqn_{sc}_s1, run:ddqn_{sc}_s1 | |
| `e5` Cost vs failures (E5, E8) | | gp_K4_fr | run:mcddqn-f0-r0-v2_{sc}_s0, run:mcddqn-f150-r0-v2_{sc}_s0, run:mcddqn-f1000-r0-v2_{sc}_s0, rule:cd-f0, rule:cd-f150, rule:cd-f1000 | pareto |
| `e6` Training refinements (E6) | | cpp_A, gp_K4 | rule:blind, run:ddqn-ab-base_{sc}_s0, run:ddqn-ab-ctr_{sc}_s0, run:ddqn-ab-duel_{sc}_s0, run:ddqn-ab-lr_{sc}_s0, run:ddqn-ab-all_{sc}_s0 | |
| `e7` Main comparison (E7) | | cpp_A, cpp_B, gp_K2, gp_K4, gp_K6s | dp:finite, rule:blind, run:ddqn_{sc}_s0\|run:ddqn-base_{sc}_s0, run:ddqn-v2_{sc}_s0 | |
| `e9` Six components (E9) | | gp_K6s | rule:blind, rule:single, run:ddqn-base_{sc}_s0, run:ddqn-v2_{sc}_s0, run:ddqn-v2L_{sc}_s0 | |
| `e10` Exact optimum (E10) | | cpp_A, cpp_B, gp_K2 | dp:finite, dp:stationary, rule:blind, run:ddqn-v2_{sc}_s0 | |
| `e11` Condition sweep (E11) | | all 64 `f2_*`; default = the cell with the largest single-threshold gap in `results/sweep_k2.csv` | dp:finite, rule:single, rule:two | factor_pills |
| `e12` Wrong degradation model (E12) | | gp_K4_rate130 first, then all `gp_K4_*` and `gp_K6s_*` of `cbm.variants.PERTURBATIONS` | rule:blind@{base}, run:ddqn-v2_{base}_s0, rule:blind | |
| `e13` Production calendar (E13) | | gp_K2s_cal4, gp_K2s_cal2, gp_K2s_cal8, gp_K6s_cal2, gp_K6s_cal4, gp_K6s_cal8 | dp:finite, rule:blind, rule:phase2, run:ddqn-v2_{sc}_s0, run:ddqn-v2_{sc}_blind_s0 | |
| `e14` Replacement cap (E14) | | gp_K2s_cap1, cpp_B_cap1, gp_K2_cap1, gp_K6s_cap1, gp_K6s_cap2, gp_K6s_cap3 | dp:finite, rule:blind, rule:advance, run:ddqn-v2_{sc}_s0 | |
| `e15` Rules read off policies (E15) | | gp_K2s_cap1, cpp_A, gp_K2_cap1, gp_K2s_cal4, gp_K6s, gp_K6s_cap2, gp_K6s_cal4 | run:ddqn-v2_{sc}_s0, tree:1:ddqn-v2_{sc}_s0, tree:3:ddqn-v2_{sc}_s0, dp:finite, tree:3:dp_{sc}_s0 | |
| `e16` Cost of obtaining a policy (E16) | | — | — | group info, panels acquisition |
| `e17` Q overestimation (E17) | | cpp_A, cpp_B, gp_K2 | run:dqn_{sc}_s0, run:ddqn_{sc}_s0, run:dqn_{sc}_s1, run:ddqn_{sc}_s1 | mode batch, qbias |
| `e19` Parity and tail (Marcel A) | | cpp_A, cpp_B, gp_K2, gp_K4, gp_K6s, cpp_B_cap1, gp_K2_cap1, gp_K2s, gp_K2s_cap1, gp_K2s_cal2, gp_K2s_cal4, gp_K2s_cal8, gp_K6s_cal2, gp_K6s_cal4, gp_K6s_cal8, gp_K6s_cap1, gp_K6s_cap2, gp_K6s_cap3 | dp:finite, rule:blind, run:ddqn-v2_{sc}_s0 | mode batch, tail |

  Write the one-line questions from the experiment's question in `README.md` / `docs/experiment-log.md`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_preset_resolves_on_every_scenario():
    for p in PRESETS:
        if p["group"] == "info":
            continue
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

def test_references():
    r = reference_values(RESULTS, SCENARIOS["cpp_A"], ["dp:finite", "run:ddqn-v2_cpp_A_s0", "paper:e"])
    assert r["dp:finite"]["report"] == 5.061 and r["dp:finite"]["saved"] == pytest.approx(5.061, abs=5e-4)
    assert r["run:ddqn-v2_cpp_A_s0"]["report"] == 5.072 and r["run:ddqn-v2_cpp_A_s0"]["saved_from"] == "ddqn-v2_cpp_A_s0"
    assert r["paper:e"]["report"] == 6.43
```

- [ ] **Step 2: Run to make sure they fail.** `$PY -m pytest tests/test_simulator_presets.py -v` → FAIL.
- [ ] **Step 3: Implement `simulator/presets.py` and `simulator/references.py`.**
- [ ] **Step 4: Run to make sure they pass, then `$PY -m simulator.warm --dp`.** Expected: PASS; warm caches about 74 DP solutions in about 10–15 min.
- [ ] **Step 5: Checkpoint.** Files: `simulator/presets.py simulator/references.py tests/test_simulator_presets.py`. Message: `Add experiment presets and reference values`

---

### Task 9: FastAPI server and CLI

**Files:**
- Create: `simulator/server.py`, `simulator/__main__.py`
- Modify: `requirements.txt` (+ `fastapi`, `uvicorn`, `httpx`, `python-multipart`)
- Test: `tests/test_simulator_api.py`

**Interfaces:**
- Consumes: Tasks 2–8.
- Produces: `create_app(results: Path = Path("results"), upload_root: Path | None = None) -> FastAPI` with these routes:

| Route | Body / params | Response |
|---|---|---|
| `GET /api/presets` | | `public_presets()` |
| `GET /api/scenarios` | | `[scenario_info]` for every scenario in any preset |
| `GET /api/methods` | `scenario` | `method_catalog(...)` incl. uploads |
| `POST /api/episode` | `{"scenario", "methods": [key], "seed": 10000}` | episode JSON + `"refs": reference_values` |
| `WS /api/batch` | first message `{"scenario", "methods", "n", "ref"?, "record_q"?}`; client message `{"type": "cancel"}` | `batch_stream` messages; `done` gets `"refs"` |
| `POST /api/upload` | multipart `q_pt`, `config_json` | catalog entry with `key = upload:<uuid8>` |
| `POST /api/dp/solve` | `{"scenario"}` | `{"state": "running" \| "done"}`; one background thread per scenario |
| `GET /api/dp/status` | `scenario` | `{"state": "cold" \| "running" \| "done" \| "error", "elapsed": float}` |
| `GET /api/pareto/{scenario}` | | `{"rules": rows of heuristic_pareto_<sc>.csv, "agents": rows of pareto_<sc>-v2.csv}` |
| `GET /api/info/acquisition` | | rows of `results/acquisition_cost.csv` |
| `GET /` | | `simulator/web/index.html`; `StaticFiles` for the rest of `web/` |

- Errors:
  - 400 `{"error": "unknown_scenario" | "unknown_method", "detail"}`;
  - 409 `{"error": "dp_cache_cold", "scenario"}`;
  - 422 `{"error": "incompatible" | "bad_upload", "detail"}`.
- Uploads are stored under `upload_root or Path(tempfile.gettempdir()) / "drl4im-sim-uploads" / <id>`. A model is accepted when `load_learned` works and its training scenario exists in `SCENARIOS`.
- The episode route runs `run_lockstep` in `run_in_threadpool`. The batch WebSocket runs `batch_stream` in a thread and forwards messages through an `asyncio.Queue`. On disconnect or cancel it sets `stop`.
- `python -m simulator [--host 127.0.0.1] [--port 8765] [--results results] [--no-browser]`: `uvicorn.run(create_app(...))`, opens `http://127.0.0.1:8765/` after 1 s unless `--no-browser`.

- [ ] **Step 1: Install dependencies.** `$PY -m pip install fastapi uvicorn httpx python-multipart`, then add the four to `requirements.txt`.
- [ ] **Step 2: Write the failing tests** (`TestClient(create_app(upload_root=tmp_path))`; `DRL4IM_SIM_CACHE` set to an empty tmp dir)

```python
def test_presets_and_methods(client):
    assert {p["id"] for p in client.get("/api/presets").json()} >= {"scene1", "scene2", "scene3", "e19"}
    keys = {m["key"] for m in client.get("/api/methods", params={"scenario": "cpp_A"}).json()}
    assert "run:ddqn-v2_cpp_A_s0" in keys

def test_episode_and_cold_dp(client):
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["rule:blind", "paper:e"], "seed": 10000})
    assert r.status_code == 200 and len(r.json()["steps"]) == 100 and "refs" in r.json()
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["dp:finite"]})
    assert r.status_code == 409 and r.json()["error"] == "dp_cache_cold"
    assert client.get("/api/dp/status", params={"scenario": "cpp_A"}).json()["state"] == "cold"

def test_upload_good_and_bad(client):
    d = Path("results/ddqn-v2_gp_K4_s0")
    ok = client.post("/api/upload", files={"q_pt": open(d / "q.pt", "rb"), "config_json": open(d / "config.json", "rb")})
    assert ok.status_code == 200 and ok.json()["key"].startswith("upload:")
    bad_cfg = json.loads((d / "config.json").read_text()); bad_cfg["scenario"] = "gp_K6s"
    bad = client.post("/api/upload", files={"q_pt": open(d / "q.pt", "rb"),
                                            "config_json": ("config.json", json.dumps(bad_cfg))})
    assert bad.status_code == 422 and bad.json()["error"] == "bad_upload"

def test_batch_cancel_then_rerun(client):
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["rule:blind", "paper:e"], "n": 400})
        assert ws.receive_json()["type"] == "start"
        ws.send_json({"type": "cancel"})
        while (m := ws.receive_json())["type"] not in ("cancelled", "done"):
            pass
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["rule:blind"], "n": 25})
        while (m := ws.receive_json())["type"] != "done":
            pass
        assert m["stats"]["rule:blind"]["n"] == 25 and "refs" in m
```

- [ ] **Step 3: Run to make sure they fail.** `$PY -m pytest tests/test_simulator_api.py -v` → FAIL.
- [ ] **Step 4: Implement `simulator/server.py` and `simulator/__main__.py`.**
- [ ] **Step 5: Run to make sure they pass; then a smoke run.** `$PY -m pytest tests/test_simulator_api.py -v` → PASS. Then `$PY -m simulator --no-browser` in the background: `curl -s 127.0.0.1:8765/api/presets` returns JSON. Stop the server.
- [ ] **Step 6: Checkpoint.** Files: `simulator/server.py simulator/__main__.py requirements.txt tests/test_simulator_api.py`. Message: `Add simulator web server`

---

### Task 10: Web shell, design tokens, i18n, method picker, screenshots

**Files:**
- Create:
  - `simulator/web/index.html`, `css/tokens.css`, `css/app.css`
  - `js/app.js`, `js/api.js`, `js/url.js`, `js/i18n.js`
  - `js/components/Header.js`, `PresetMenu.js`, `MethodsDrawer.js`, `Toast.js`
  - `simulator/web/vendor/**`
  - `simulator/shoot.py`
  - `simulator/web/tests/i18n.test.mjs`, `url.test.mjs`

**Interfaces:**
- Consumes: the API of Task 9.
- Produces:
  - Vendoring, done in the scratchpad: `npm pack preact@10 htm@3 three@0.17x echarts@5 @fontsource-variable/inter @fontsource-variable/jetbrains-mono pretendard`, then extract only:
    - `preact.module.js`, `hooks.module.js`, `htm.module.js`;
    - `three.module.js` + `three.core.js` if the version splits it;
    - `addons/controls/OrbitControls.js`, `addons/renderers/CSS2DRenderer.js`, `addons/geometries/RoundedBoxGeometry.js`;
    - `addons/postprocessing/{EffectComposer,RenderPass,ShaderPass,MaskPass,Pass,UnrealBloomPass,OutputPass}.js` + the shaders they import;
    - `echarts.esm.min.js`;
    - woff2 files (Inter variable latin, JetBrains Mono variable latin, `PretendardVariable.woff2`);
    - `vendor/LICENSES.md` listing each package, version and license.
  - Import map in `index.html`: `preact`, `preact/hooks`, `htm`, `three`, `three/addons/`, `echarts` → files under `./vendor/`.
  - `api.js`:
    - `getPresets()`, `getScenarios()`, `getMethods(sc)`, `postEpisode({scenario, methods, seed})`, `uploadModel(qFile, cfgFile)`, `solveDP(sc)`, `dpStatus(sc)`, `getPareto(sc)`, `getAcquisition()`;
    - `openBatch(params, onMessage) -> {cancel()}`.
    - `postEpisode` throws `ApiError {status, body}` on non-200.
  - `url.js` (pure):
    - `readState(search: string) -> Partial<State>` and `writeState(state) -> string`;
    - keys `preset`, `sc`, `m` (comma-separated method keys), `seed`, `t`, `theme` (dark|light), `lang` (en|ko), `mode` (live|batch), `explain` (0|1), `autoplay` (0|1).
  - `i18n.js` (pure): `STRINGS = {en: {...}, ko: {...}}`, `t(lang, key, vars?)`. Missing keys fall back to English.
  - App state (in `app.js`, `useReducer`):
    `{lang, theme, presets, presetId, scenario, scenarioInfo, catalog, methods: [key], mode, seed, episode, t, playing, speed, explainOpen, pauseOnDecision, focusLane, batch, dpWait}`.
  - Layout (1920×1080): grid `header 64px / main (3D 62% | right column 38%) / bottom timeline 180px`.
    - The right column holds the KPI tiles and the charts.
    - Methods drawer and Explain panel are 420 px side sheets.
    - Also works at 1440×900.
  - Tokens: `--bg`, `--panel`, `--panel-2`, `--border`, `--text`, `--text-2`, `--accent`, `--ok`, `--warn`, `--fail`, `--lane-1` … `--lane-6`, `--cost-I`, `--cost-D`, `--cost-R` for `[data-theme=dark]` and `[data-theme=light]`.
    Read the **dataviz** skill (palette and contrast rules) before choosing `--lane-*` and `--cost-*`, and run its validator on both themes.
  - Methods drawer:
    - groups optimal / paper / rules / trees / learned / uploaded;
    - a search box over learned runs, with columns algorithm, tag, trained on, seed, saved cost;
    - incompatible rows disabled, with the reason in a tooltip; a "trained on X" chip;
    - a counter "n / 6"; the "Open model file…" button takes two file inputs (q.pt, config.json).
  - DP cold handling: on a 409 from `postEpisode`, show a progress sheet "Solving the exact optimum for {sc} (about 90 s)…". It calls `solveDP`, polls `dpStatus` every second, and retries when done.
  - `shoot.py`: `python -m simulator.shoot --out <dir> [--url-set smoke|full]`. It starts the server (`--no-browser`), runs Edge headless for each URL, and writes PNGs:
    - `msedge.exe` from `Program Files (x86)/Microsoft/Edge/Application`, falling back to Chrome;
    - flags `--headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --hide-scrollbars --window-size=1920,1080 --virtual-time-budget=15000 --screenshot=<png>`.

- [ ] **Step 1: Write the failing node tests**

```js
// i18n.test.mjs
import { STRINGS } from "../js/i18n.js";
test("every English key has a Korean string", () => {
  for (const k of Object.keys(STRINGS.en)) assert.ok(STRINGS.ko[k], k);
});
test("no Korean inside formulas", () => {
  for (const [k, v] of Object.entries(STRINGS.ko)) if (k.startsWith("formula.")) assert.ok(!/[가-힣]/.test(v), k);
});
// url.test.mjs
test("state round-trips through the URL", () => {
  const s = { preset: "scene2", scenario: "gp_K2s_cal8", methods: ["dp:finite", "rule:blind"], seed: 10003,
              theme: "light", lang: "ko", mode: "live", explainOpen: true };
  assert.deepEqual(readState(writeState(s)), s);
});
```

- [ ] **Step 2: Run to make sure they fail.** `node --test simulator/web/tests/` → FAIL (modules missing).
- [ ] **Step 3: Vendor the libraries, write tokens/layout/header/preset menu/methods drawer/api/url/i18n, write `shoot.py`.**
  - The header shows the product name **"Maintenance Twin"** with subtitle "DRL4IM · condition-based maintenance".
  - It holds the experiment selector (scenes first, then E0–E19), the scenario selector (only the preset's scenarios), the Live|Batch segmented control, EN|KO, and the theme toggle.
  - E11 shows six factor pills (`cbm.variants.FACTORS`, low/high labels from `LEVELS`) instead of a scenario list.
- [ ] **Step 4: Run node tests and take smoke screenshots.**
  - `node --test simulator/web/tests/` → PASS.
  - `$PY -m simulator.shoot --out <scratchpad>/shots --url-set smoke` writes `scene1_dark_en.png` and `scene1_light_ko.png`.
  - Read both PNGs. Check that the header, the drawer button and the empty 3D/chart areas are laid out, nothing overflows, and the Korean text renders in Pretendard.
  - `grep -rn "https://" simulator/web --include=*.js --include=*.html --include=*.css` → no runtime URLs (licence comments are fine).
- [ ] **Step 5: Checkpoint.** Files: `simulator/web simulator/shoot.py`. Message: `Add simulator web shell`

---

### Task 11: Playback model and the 3D factory floor

**Files:**
- Create: `simulator/web/js/player.js`, `simulator/web/js/scene3d.js`, `simulator/web/tests/player.test.mjs`
- Modify: `simulator/web/js/app.js` (wire playback)

**Interfaces:**
- Consumes: the episode JSON (Task 6).
- Produces:
  - `player.js` (pure, no imports from vendor):
    - Time `t ∈ [0, n_steps]`. In interval `j`: `u = t - j`; `u < DECISION = 0.15` is the replacement phase; afterwards the process time is `s = (u - DECISION) / (1 - DECISION) * tau`.
    - `export const DECISION = 0.15`
    - `levelsAt(ep, lane, t) -> {levels: number[], failed: boolean[], down: boolean, phase: "decide" | "run"}`:
      - "decide" → `level`, moving linearly to `post` over the phase;
      - "run" → `post + cum(s)` (step-interpolated for CPP, linear for gamma);
      - frozen at `end` once `s >= t_fail`; at `post` when `!ran`.
    - `costsUpTo(ep, lane, t) -> {I, D, R, total, failures, replacements, downtimeH, costRate}`:
      - an interval's cost counts fully once `u >= 1`;
      - I and R count at the decision;
      - D grows linearly with `s`;
      - `costRate = total / (t * tau)` (0 at t = 0).
    - `eventsBetween(ep, t0, t1) -> [{type: "inspection" | "replace" | "fail" | "shock", lane: number | null, comp: number | null, j, at}]`
    - `nextDecision(ep, t, laneFilter?) -> number | null`: the next integer `j > t` where a filtered lane replaces anything.
  - `scene3d.js`:
    - `createFactory(host: HTMLElement, {theme}) -> {setEpisode(ep, colors: string[]), render(t: number, events: object[]), setTheme(theme), focusLane(i | null), onLaneClick(cb), resize(), dispose()}`
    - Look:
      - one line per lane, spaced 3.2 units: a rounded platform, a belt with a scrolling texture that stops while `down`;
      - K glass modules in series, with an inner fill of height `level`; colour ramp `--ok` → `--warn` → `--fail` at 0 / 0.6 / 1;
      - θ_L / θ_U rings from `lane.meta` or the step's explain `theta_*`;
      - a beacon (ok/fail) and CSS2D labels (lane colour chip + label on the left, live cost on the right).
    - Events:
      - shock: emissive pulse + ripple ring; `"shared"` hits every module of every line;
      - replace: the module drops and rises with a white flash and a CSS2D "−{c_R}" label;
      - fail: red pulsing module + red beacon;
      - inspection: a translucent light plane sweeping across all lines.
    - Rendering: `UnrealBloomPass` strength 0.6 (dark) / 0.15 (light). Camera fov 35 at (−6, 9, 14) looking at the centre. OrbitControls with limited polar angle and distance. Clicking a line raycasts it and tweens the camera to it.
  - `app.js`:
    - a `requestAnimationFrame` clock: `t += dt * speed` (speed ∈ {0.5, 1, 2, 4, 8, 16} intervals per second, default 2);
    - calls `scene.render(t, eventsBetween(prev, t))`;
    - transport buttons: ⏮ ◀ ▶/❚❚ ▶ step, and a scrub bar;
    - `pauseOnDecision` stops at `nextDecision`;
    - honours the `t` and `autoplay` URL params.

- [ ] **Step 1: Write the failing node tests** against a hand-made episode: 1 lane, K = 1, tau = 10, two steps. Step 0 runs with `post = [0.2]`, path `t = [5, 10]`, `cum = [[0.1], [0.3]]`, no failure. Step 1 replaces with `t_fail = 4`.

```js
test("level follows post + cum and freezes at failure", () => {
  assert.ok(Math.abs(levelsAt(ep, 0, 0.15 + 0.85 * 0.6).levels[0] - 0.3) < 1e-12);   // s = 6 -> after the event at 5 (process "cpp")
  assert.equal(levelsAt(ep, 0, 1.15 + 0.85 * 0.9).down, true);          // s = 9 > t_fail = 4
});
test("costs accrue: I and R at the decision, D linearly", () => {
  const c = costsUpTo(ep, 0, 2);
  assert.equal(c.total, ep.totals[0].tc_I + ep.totals[0].tc_D + ep.totals[0].tc_R);
});
test("nextDecision finds the replacement", () => assert.equal(nextDecision(ep, 0.5), 1));
```

- [ ] **Step 2: Run to make sure they fail.** `node --test simulator/web/tests/` → FAIL.
- [ ] **Step 3: Implement `player.js`, then `scene3d.js` and the playback wiring.**
- [ ] **Step 4: Run the node tests and take screenshots.**
  - `node --test simulator/web/tests/` → PASS.
  - `$PY -m simulator.shoot --out <scratchpad>/shots --url-set smoke` with URLs `?preset=scene1&t=37.6&autoplay=0` (dark and light) and `?preset=e9&t=50&autoplay=0`.
  - Read the PNGs. Check that the lines, modules, fills, labels and beacons are visible and readable at 1920×1080, and that six components fit on screen.
- [ ] **Step 5: Checkpoint.** Files: `simulator/web/js/player.js simulator/web/js/scene3d.js simulator/web/js/app.js simulator/web/tests/player.test.mjs`. Message: `Add 3D factory floor and playback`

---

### Task 12: Charts, explain panel, batch view

**Files:**
- Create:
  - `simulator/web/js/charts.js`
  - `simulator/web/js/components/KpiPanel.js`, `Timeline.js`, `ExplainPanel.js`, `BatchView.js`, `InfoCard.js`
- Modify: `simulator/web/js/app.js`, `simulator/web/js/i18n.js`, `simulator/web/css/app.css`

**Interfaces:**
- Consumes: `player.js` (Task 11), `api.openBatch` (Task 10), episode/batch JSON (Tasks 6–9).
- Produces (each chart is an ECharts instance that is created once and updated with `setOption(..., {lazyUpdate: true})`; colours come from the CSS tokens):
  - `KpiPanel`: one tile per lane with
    - the cost rate so far (≥ 28 px, JetBrains Mono, tabular figures);
    - Δ% vs lane 1;
    - failures, replacements, downtime h.
  - `charts.liveCost(el)`: cumulative cost per lane over j = 0..n_steps, with a cursor at t.
  - `charts.breakdown(el)`: stacked horizontal bars I/D/R per lane.
  - `Timeline`:
    - one row per lane over 0..n_steps;
    - ▲ markers at replacements (with component numbers), red spans for downtime;
    - peak calendar bands shaded when `scenario.calendar` is set;
    - a cursor; clicking seeks.
  - `ExplainPanel` (focus lane, or tabs per lane):
    - `q` / `dp`: horizontal bars over action labels ("Do nothing", "Replace C1", "Replace C1+C3"), chosen highlighted, units note, stacked per objective for Multi-Critic;
    - `rule`: bullet gauges per component (level, θ_L, θ_U) and the fired sentence, e.g.
      "C1 ≥ θ_U (0.70) → visit; C2 ≥ θ_L (0.55) → replaced too";
    - `tree`: the matching box per component in words;
    - `fixed`: one sentence.
  - `BatchView` (mode batch; N ∈ {100, 300, 1000}; Run/Cancel):
    - convergence: running mean ± CI band per method over episodes;
    - distribution: box plot per method with P95, P99 and worst-5% markers;
    - gap: % vs reference with CI whiskers and ±0.5 % / ±1 % bands;
    - reference markers: saved `eval.csv` ◆ and README/log ◇;
    - a numbers table;
    - the `qbias` panel (predicted vs realised bars, E17);
    - the `pareto` scatter (`getPareto`: the rules front plus the batch points, E5/E8).
  - `InfoCard`: the E16 table from `getAcquisition()`.
- Read the **dataviz** skill before writing `charts.js` (marks, axes, legends, tooltips). Every legend item must say exactly what it stands for (e.g. "◆ saved eval.csv of this run", "◇ README: mean of 5 seeds").

- [ ] **Step 1: Write the failing node test** for the action labeller and the rule sentence, both pure functions in `charts.js`: `actionLabel(vec, lang)` and `ruleSentence(explain, lang)`.

```js
test("action labels", () => {
  assert.equal(actionLabel([0, 0], "en"), "Do nothing");
  assert.equal(actionLabel([1, 0, 1], "en"), "Replace C1+C3");
});
test("rule sentence", () => {
  const e = { levels: [0.72, 0.6], failed: [false, false], theta_L: [0.55, 0.55], theta_U: [0.7, 0.7],
              visit: true, reasons: ["trigger", "opportunistic"] };
  assert.equal(ruleSentence(e, "en"), "C1 ≥ θ_U (0.70) → visit; C2 ≥ θ_L (0.55) → replaced too");
});
```

- [ ] **Step 2: Run to make sure it fails.** `node --test simulator/web/tests/` → FAIL.
- [ ] **Step 3: Implement the charts and panels, and add their EN/KO strings.**
- [ ] **Step 4: Run the node tests and take screenshots.**
  - `node --test simulator/web/tests/` → PASS.
  - Shots:
    - `?preset=scene3&t=20&autoplay=0&explain=1` (dark/en, light/ko);
    - `?preset=scene1&mode=batch` after a 100-episode batch (add `--wait-batch` support to `shoot.py`: virtual-time-budget 60000);
    - `?preset=e5&mode=batch`.
  - Read them. Check legibility, legends, no overlaps, both themes.
- [ ] **Step 5: Checkpoint.** Files: `simulator/web simulator/shoot.py`. Message: `Add live charts, explain panel and batch view`

---

### Task 13: Presenter controls, README, end-to-end verification

**Files:**
- Modify: `simulator/web/js/app.js`, `simulator/web/js/components/Header.js`, `simulator/shoot.py`, `README.md`

**Interfaces:**
- Produces:
  - Keys: Space play/pause; ←/→ step one interval; Shift+←/→ ±10; 1/2/3 scenes; E explain; B Live/Batch; T theme; L language; F fullscreen; M methods drawer; ? key help overlay.
  - Scene 3 sets `pauseOnDecision` and the focus on the DDQN-v2 lane, and opens Explain.
  - `shoot.py --url-set full`: each preset's default view in dark/en, plus scenes 1–3 in light/ko.
  - README section **"Interactive simulator"**:
    - setup (`pip install -r requirements.txt`, `python -m simulator.warm` once, about 15 min);
    - running (`python -m simulator`);
    - the keys table, the presets list, and a note that Live mode uses common random numbers while Batch reproduces the report's test episodes.

- [ ] **Step 1: Implement the key handling, scene wiring and help overlay; add the README section.**
- [ ] **Step 2: Run the full verification.**
  - `$PY -m pytest` → all tests pass (the old 41 plus the new ones).
  - `node --test simulator/web/tests/` → PASS.
  - `$PY -m simulator.warm` → `all reproduced`, DP cache complete.
  - `$PY -m simulator.shoot --out <scratchpad>/shots --url-set full`. Read every PNG.
  - In the browser (the user, or Edge headless with `--wait-batch`), Batch N = 1000 on scene 1 must show:
    - Optimum (DP) 5.061;
    - Tuned rule 5.066;
    - DDQN-v2 · s0 = the mean of `results/ddqn-v2_cpp_A_s0/eval.csv`, and ◆ equal to the batch mean.
  - Offline check: with Wi-Fi off (the user), the page loads fully. Automated proxy: the `grep` for `https://` in Task 10.
- [ ] **Step 3: Checkpoint.** Files: `simulator/ README.md`. Message: `Add presenter controls and simulator README`
