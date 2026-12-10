# Maintenance Twin: interactive simulator for the DRL4IM project (design)

## Context

The project's results (DDQN ≈ tuned rule ≈ exact optimum; RL ahead only where the rule lacks the
production calendar) exist only as tables and a few static figures. For the **final presentation live
demo**, the user wants an interactive simulation that shows these results happening: machines
degrading, policies deciding at every inspection, and KPIs updating in real time. Several methods run side by side, chosen from
trained model files, tuned heuristics and the other baselines.

The user stated these requirements:
- visualisation with real-time metric charts;
- an industrial-grade, premium, clean UI; Three.js suggested; **English by default, Korean toggle**;
- **dark "control room" theme by default, light theme toggle** (for a washed-out projector);
- methods chosen with a multi-select, including picking trained model files;
- the scenes to show: (1) the same shocks hit every method side by side, on **cpp_A**; (2) the condition where
  RL wins (production calendar); (3) why the agent replaced a component;
- **no parameter sliders**;
- **every experiment covered in the project must have a simulation view**;
- demo length not fixed yet, so the app is flexible: one-key presets plus free exploration.

The how (stack, layout, 3D concept) was handed to me; those calls are marked *(my call)*. A builder
review checked the design against the code. Its corrections are folded in below.

## Approaches considered

1. **Python server + no-build web UI (chosen, my call).** FastAPI runs the real `cbm/`, `policies/`,
   `agents/` code and the saved `q.pt` files. The UI is Preact + htm + Three.js + ECharts as ES modules,
   vendored into the repo: works offline at the venue, no npm and no `node_modules` in OneDrive, one command.
2. Python server + React/Vite: same backend, richer tooling, but a build step and ~200 MB of
   `node_modules` inside the OneDrive folder.
3. Precomputed replay (static JSON + page): zero compute risk, but no live choice of model files.
   Dropped: it fails the "select model files" requirement.
Streamlit/Dash were dropped: they look generic and handle lockstep animation poorly.

## What the user sees

```
┌ Maintenance Twin ─ [Experiment ▾ E13 Production calendar] [gp_K2s_cal8] ─ ⏮ ◀ ▶ ❚❚ 4× ─ Live|Batch ─ EN|KO ─ ◐ ┐
│ ┌──────────── 3D factory floor (Three.js) ───────────┐ ┌──── Live KPIs (ECharts) ───────┐ │
│ │ Line 1 ■ DP optimum     [▓▓▓░][▓░░░]  ● RUNNING    │ │ cumulative cost per line       │ │
│ │ Line 2 ■ DDQN-v2 · s0   [▓▓░░][▓▓▓░]  ● RUNNING    │ │ cost breakdown (I / D / R)     │ │
│ │ Line 3 ■ Rule (blind)   [░░░░][▓▓▓▓]  ✖ DOWN       │ │ KPI tiles: cost rate, failures,│ │
│ │ inspection sweep passes over all lines at once     │ │ replacements, downtime         │ │
│ └────────────────────────────────────────────────────┘ └────────────────────────────────┘ │
│ Timeline: ▕off-peak▏▕ peak ▏ per-line ▲ replacement  ▬ downtime     │ Methods ▸ │ Explain ▸   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **3D factory floor (my call):** one production line per method. Each line holds K component modules in series
  (glass shell, inner fill = d/δ, teal → amber → red), a status beacon, and a conveyor that stops while
  the machine is down.
  - Compound Poisson shocks are discrete events. An own shock pulses the same component on every line at the same
    instant; a shared shock (cpp_B) is a wave across every module.
  - Gamma scenarios have no discrete shocks. The fill rises continuously, with a glow proportional to the
    frame's increment.
  - A replacement swaps the module out and in with a cost label. An inspection is a light sweep across all lines.
  - Rule methods show their thresholds θ_L/θ_U as rings.
  - OrbitControls with limits; click a line to focus it. Text labels use CSS2DRenderer.
- **Live mode:** one episode, all lines in **lockstep on common random numbers**. One degradation path is
  sampled per interval and applied to every line that is running. Play, pause, step and scrub; speed 0.5×–16×;
  "pause at decisions".
- **Batch mode:** N episodes on the report's test seeds (10000+i, the same as `cbm.metrics.evaluate`). It streams:
  - the running mean ± 95% CI per method;
  - then the distribution, with the tail metrics P95, P99 and the mean of the worst 5% (Marcel's experiment A / E19);
  - the paired gap to the reference with ±0.5% / ±1% equivalence bands;
  - **reference markers**: the saved `eval.csv` mean of exactly that run, plus the README/log value
    (e.g. the 5-seed DDQN mean) as a secondary marker.
- **Explain panel** (scene 3), for the decision at the current inspection:
  - DQN/DDQN: Q for every allowed action (top 8 when there are 64), chosen action highlighted, in cost units;
    labelled "relative" for centred runs;
  - Multi-Critic: the same, stacked per objective (`critic_values`);
  - threshold rules: level vs θ_L/θ_U per component and the sentence that fired. Phased rules show the active
    peak/off-peak set;
  - DP: expected cost-to-go per action;
  - tree (E15): the condition that fired per component;
  - tabular: the Q row of the discretised state.
- **Methods drawer (multi-select, at most 6 lines):**
  - Optimal: DP finite, DP stationary (K = 2).
  - Rules: paper a–e, tuned single, two-level, phase2/3, advance, extracted trees.
  - Learned: every `results/*/q.pt` (and tabular `q_table.npz`), as a searchable table with algorithm, tag,
    trained-on scenario, seed and saved test cost. **"Open model file…"** uploads a `q.pt` + `config.json` from anywhere.
  - Compatibility: models with the wrong obs dim or action count are disabled. Models from another scenario with
    matching dims get a "trained on X" chip (E12). Calendar-blind runs (`*_cal4_blind`) are allowed on the
    matching calendar scenario: that line gets the observation without the calendar one-hot.
- **Presenter keys:** Space play/pause, ←/→ step, 1/2/3 demo scenes, E explain, B batch, T theme, L language,
  F fullscreen.

## Experiment presets (every simulatable experiment)

Each preset sets the scenario, default methods, a one-line question (EN/KO) and the reference numbers.
Rules are the retuned ones in `headroom_*.json` (the README's numbers) unless noted.

| Preset | Scenario(s) | Default methods |
|---|---|---|
| **Scene 1** same shocks | `cpp_A` | DP finite (5.061), rule-blind (5.066), DDQN-v2 s0, DDQN base s0, paper e |
| **Scene 2** calendar | `gp_K2s_cal8` | DP finite, rule-blind (+3.0%), rule-phase2 (+0.57%), DDQN-v2 s0 |
| **Scene 3** why | scene 2 + Explain open, pause at decisions | |
| E0 paper baselines | cpp_A / cpp_B / gp_K2 | paper a–e. Reference = paper values from `e0_validation.csv`, with a note that a–d there exclude the first replacement round |
| E1–E2 tuned rules | 5 main scenarios | rule-single, rule-two, paper e |
| E3/E18 tabular | cpp_A | MC / SARSA / Q-learning (5/10/20 bins), DP |
| E4 DQN vs DDQN | cpp_A / cpp_B / gp_K2 (no DQN runs on gp_K4) | dqn, ddqn (base) |
| E5/E8 multi-objective | gp_K4_fr | mcddqn-v2 f0/f150/f1000 + the rule tuned for the same penalty (`heuristic_cd_opportunistic_f<f>_gp_K4_fr.json`); extra scatter of cost vs failures with the rules' front |
| E6 training refinements | cpp_A / gp_K4 | ddqn-ab-base/ctr/duel/lr/all |
| E7 main table | 5 main scenarios | DP (K=2), rule, DDQN base, DDQN-v2 |
| E9 six components | gp_K6s | rule, DDQN base, DDQN-v2, DDQN-v2L |
| E10 exact optimum | cpp_A / cpp_B / gp_K2 | DP finite/stationary, rule, DDQN-v2 |
| E11 condition sweep | f2_xxxxxx (six on/off factor pills; not sliders) | DP, rule-single, rule-two |
| E12 wrong model | gp_K4 / gp_K6s × 9 perturbations | rule tuned on the base, DDQN-v2 trained on the base, rule retuned on the perturbed machine |
| E13 calendar | gp_K2s_cal2/4/8, gp_K6s_cal2/4/8 | DP (K=2), rule-blind, phase2/3, DDQN-v2; DDQN blind on cal4 only (the only runs) |
| E14 cap | *_cap1/2/3 | DP, rule-blind, rule-advance, DDQN-v2 |
| E15 rule extraction | scenarios with `rules_*.json` | tree depth 1–4 from DP or DDQN vs its source |
| E17 Q overestimation | cpp_A / cpp_B / gp_K2 | dqn vs ddqn base; Batch adds "predicted Q vs realised value" bars (method of `scripts/q_overestimation.py`) |
| E19 parity & tail (Marcel A) | the 18 scenarios of Marcel's analysis | DDQN-v2 vs best reference; Batch tail metrics + equivalence bands |

E16 (cost of obtaining a policy) is not a simulation. It appears only as an info card with `acquisition_cost.csv`.
Marcel's B/C/E/F are not in this repo and are out of scope.

## Architecture

```
simulator/                    new package at the repo root
  __main__.py                 python -m simulator [--port 8765] [--no-browser]
  server.py                   FastAPI: REST + one WebSocket for batch progress; serves web/
  engine.py                   lockstep live episode, batch evaluation
  adapters.py                 uniform Method: act(obs) + explain(obs) for every policy kind
  registry.py                 discovers methods in results/, compatibility, uploads
  presets.py                  the table above (EN/KO strings live in web/i18n.js)
  warm.py                     python -m simulator.warm: precompute DP caches, tabular Q tables
  web/  index.html  app.js  scene3d.js  charts.js  i18n.js  styles.css
        vendor/  preact, preact/hooks, htm, three.module.js + OrbitControls + CSS2DRenderer,
                 echarts.esm.min.js, fonts (Inter, JetBrains Mono, Pretendard for KO)
tests/test_simulator_engine.py, test_simulator_registry.py, test_simulator_api.py
```

### Reuse, not rewrite
- **Environment:** `CBMEnv.step` stays the single source of truth for costs, caps, forced repair and the calendar.
  - Lockstep swaps only the path source: each line runs `CBMEnv(sc.with_(process=SharedPath(sc.process)))`.
    `SharedPath` has `.K` and `sample_path` returns the path the engine sampled for this interval with
    `sc.process.sample_path(rng, tau)`.
  - The engine samples a path only if at least one line is running. Its `rng` is seeded like `env.reset(seed)`
    (nothing else in `step` draws from `np_random`), so a single line reproduces `run_episode` exactly.
- **Animation data:** per interval, the shared cumulative path (gamma downsampled to ~20 frames; CPP keeps
  its exact events, with shared-shock rows flagged), plus each line's start levels, action, failure time and cost vector.
  The client draws level(t) = start + cum(t), frozen at failure. The whole episode is computed up front
  (< 1 s) and animated client-side, so playback cannot stall.
- **Learned runs:** `scripts.train_dqn.load_agent` when `config.json` exists.
  - The 70 base runs (`dqn_*`, `ddqn_*`, `mcddqn-f<f>-r<r>_*`) have only `q.pt`. The registry infers their config:
    `double` from the prefix, `DQNConfig` defaults, `multicritic` and `w = (c_D, 1, f, r)` from the name.
  - It verifies the inferred config against the run's saved `eval.csv` (test + `warm`). Nothing is written into `results/`.
- **Rules:**
  - tuned: `scripts.extract_rules.rule_from_record` on `headroom_<sc>.json`;
  - E5/E8: `Opportunistic` from `heuristic_cd_opportunistic_f<f>_gp_K4_fr.json` (`params`);
  - paper: `policies.fixed.paper_baselines`.
- **Trees:** rebuilt from the `replace_when` boxes in `rules_*.json` with `extract_rules.features`. This matches
  `compile_tree` exactly (checked by the builder review).
- **DP:** `cbm.dp.DPPolicy`. Its `q_values` give the explain data.
  - `GridModel.__init__` always runs the 60–90 s `_simulate`. So the cache stores **W in float64** (no near-tie flips),
    and a cached model is rebuilt without `_simulate`: `GridModel.__new__`, set n/K/m/S/base/nodes/failed/down,
    call `_actions()`. No change to `cbm/dp.py`.
  - The cache lives outside OneDrive (`~/.cache/drl4im-sim`, overridable by env var). `simulator.warm` fills it
    in parallel for every K = 2 scenario the presets use (≈ 10 named + 64 `f2_*`). Otherwise it is solved on
    demand with a progress indicator.
- **Multi-Critic:** `critic_values`.
- **Q for explain:** `agent.q(obs)` × `reward_scale`.
- **Tabular:** Q tables were never saved. Add `save`/`load` to `agents/tabular.py`. `simulator.warm` retrains the
  `mc/sarsa/qlearning_b{5,10,20}_cpp_A_s*` runs with their original config and writes `q_table.npz` into each
  run folder. It checks the retrained policy against the saved `eval.csv`.
- **Batch:** `cbm.metrics.run_episode` with seeds 10000+i, the methods split across a process pool. Progress goes
  out over the WebSocket every ~25 episodes. It can be cancelled.
- **Reproduction standard (my call):** episode rows identical to the saved `eval.csv`. Batch means are shown to 3 decimals.

### API (my call)
- `GET /api/presets`, `GET /api/scenarios`, `GET /api/methods?scenario=` (with compatibility)
- `POST /api/episode {scenario, methods[], seed}` → full lockstep episode + explain data per decision
- `WS /api/batch {scenario, methods[], n}` → streamed progress, final stats, reference values
- `POST /api/upload` (q.pt + config.json) → a temporary method id

### Look (my call, within the user's choices)
- **Design tokens** for dark (graphite #0E1116, panels #161B22) and light themes; one categorical palette for
  methods, validated with the dataviz skill. Status colours stay separate from method colours.
- **Fonts:** Inter for UI, JetBrains Mono for numbers (tabular figures), Pretendard for Korean.
- **Layout:** for 1920×1080 at projector distance (min 14 px text, KPI numbers ≥ 28 px). Also usable at 1440×900.
- **Korean:** NN/algorithm terms stay in English (FC, network, Q, DDQN…), as in the explainer page.

## Out of scope / anti-goals
- No parameter sliders.
- No training in the UI (only loading saved models).
- No hosting; it runs on the presenter's PC.
- The research code's behaviour must not change. The only edit there is tabular save/load.
- The demo must not depend on the network: every asset is local.

## Build order (each step ends testable)
1. `engine.py`, `adapters.py`, `registry.py` + tests (lockstep = run_episode for one line; rows = saved eval.csv;
   config inference for base runs)
2. `warm.py`, tabular save/load, DP cache (float64, rebuilt without `_simulate`)
3. `server.py` + API tests (FastAPI TestClient; add fastapi, uvicorn, httpx to requirements.txt and the venv
   `C:\Users\hani0\.venvs\drl4im`)
4. Web shell: tokens, layout, header controls, i18n, Methods drawer, presets
5. `scene3d.js` (factory floor, animation timeline driven by the episode data)
6. `charts.js` (live KPIs, timeline, batch convergence/distribution/tail/gap, multi-objective scatter, Q panels).
   Read the dataviz skill before the chart code.
7. Presenter keys, the three demo scenes, README section "Interactive simulator"

After approval:
1. Save this design as `docs/superpowers/specs/2026-12-10-interactive-simulator-design.md`.
2. Write the implementation plan (writing-plans skill).
3. The user runs git. Commit messages are short English one-liners without a Co-Authored-By line.

## Verification
- `pytest tests/test_simulator_*.py`:
  - a single lockstep line equals `run_episode` totals (several policies × seeds);
  - batch with 50 episodes equals the first 50 rows of the saved `eval.csv` for ddqn-v2, a base `ddqn_*`
    (inferred config), an `mcddqn-f150` base run, rule-blind, dp-finite (from cache), a tree, a tabular run;
  - registry compatibility rules (incl. the blind-calendar view);
  - API smoke tests.
- `python -m simulator.warm` finishes; the tabular retrain matches the saved `eval.csv`.
- `python -m simulator`, then headless Edge screenshots (`msedge --headless --screenshot`, WebGL via
  SwiftShader) of scenes 1–3 and Batch, in both themes and both languages. Read them back and check the layout.
- By hand in the browser:
  - each preset loads;
  - Batch with N = 1000 on scene 1 (cpp_A) gives optimum 5.061, rule 5.066, and the DDQN-v2 s0 value of its
    `eval.csv` (README 5.072 is the 5-seed mean);
  - the app works with the network off.
