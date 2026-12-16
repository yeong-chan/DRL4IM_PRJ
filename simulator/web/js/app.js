// Maintenance Twin: app state, data loading and the page layout.
import { render } from "preact";
import { useEffect, useMemo, useReducer, useRef, useState } from "preact/hooks";
import { html } from "./html.js";
import * as api from "./api.js";
import { readState, writeState } from "./url.js";
import { t } from "./i18n.js";
import { Icon } from "./icons.js";
import { FactorPills, Header, scenarioFacts, Segmented } from "./components/Header.js";
import { presetParts } from "./components/PresetMenu.js";
import { MethodsDrawer } from "./components/MethodsDrawer.js";
import { DpSheet, Toasts } from "./components/Toast.js";
import { SPEEDS, Transport } from "./components/Transport.js";
import { eventsBetween, fineStep, nextDecision } from "./player.js";
import { breakdownOption, Chart, Legend, liveCostOption, tokens } from "./charts.js";
import { KpiPanel } from "./components/KpiPanel.js";
import { Timeline, timelineLegend } from "./components/Timeline.js";
import { ExplainPanel } from "./components/ExplainPanel.js";
import { BatchView } from "./components/BatchView.js";
import { InfoCard } from "./components/InfoCard.js";
import { KeyHelp } from "./components/KeyHelp.js";
import { FloorGuide } from "./components/FloorGuide.js";
import { isTextField, keyCommand } from "./keys.js";

const URL0 = readState(location.search);
// ui=methods|presets|keys|guide opens that panel at load (for screenshots of the layout).
const DEBUG_UI = new URLSearchParams(location.search).get("ui");
// run=1 starts a batch as soon as the methods are known (n=100|300|1000), for screenshots; not kept in the URL.
const AUTORUN = new URLSearchParams(location.search).get("run") === "1";
const AUTORUN_N = Number(new URLSearchParams(location.search).get("n")) || 100;
const SEED0 = 10000;

function init() {
  return {
    lang: URL0.lang || "en",
    theme: URL0.theme || "dark",
    ready: false,
    offline: false,
    presets: [],
    scenarios: {},            // name -> scenario_info
    presetId: null,
    scenario: null,
    catalog: [],
    methods: null,            // method keys, one line each; null until the preset's defaults arrive
    focusKey: null,
    focusLane: null,
    focusZoom: false,         // the camera zooms onto the focused line only when the user clicked it
    mode: URL0.mode || "live",
    seed: URL0.seed ?? SEED0,
    episode: null,
    loading: false,
    retry: 0,
    t: URL0.t ?? 0,
    playing: URL0.autoplay ?? true,
    speed: 0.5,
    explainOpen: URL0.explainOpen ?? false,
    costView: URL0.costView || "gap",   // cumulative cost: gap to line 1, or the totals
    costHidden: [],           // method keys whose line the cost chart leaves out
    pauseOnDecision: false,
    batch: null,
    dpWait: null,
    drawerOpen: DEBUG_UI === "methods",
    helpOpen: DEBUG_UI === "keys",
    guideOpen: DEBUG_UI === "guide",
    debugUi: DEBUG_UI,
    toasts: [],
  };
}

const focusIndex = (methods, key) => {
  const i = methods && key ? methods.indexOf(key) : -1;
  return i >= 0 ? i : null;
};

function reducer(s, a) {
  switch (a.type) {
    case "set":
      return { ...s, ...a.patch };
    case "presetMethods": {   // defaults for (preset, scenario) arrived; keep a selection the user already made
      if (a.presetId !== s.presetId || a.scenario !== s.scenario) return s;
      const methods = s.methods ?? a.methods;
      return { ...s, methods, focusKey: a.focus, focusLane: focusIndex(methods, a.focus), focusZoom: false };
    }
    case "methods":
      return { ...s, methods: a.methods, focusLane: focusIndex(a.methods, s.focusKey), focusZoom: false, drawerOpen: false, batch: null };
    case "batchMsg": {           // one server message of the running batch; stale ones are dropped
      const b = s.batch;
      const m = a.m;
      if (!b || b.id !== a.id) return s;
      if (m.type === "progress") return { ...s, batch: { ...b, rows: { ...b.rows, [m.key]: b.rows[m.key].concat(m.rows) } } };
      if (m.type === "done") return { ...s, batch: { ...b, status: "done", done: m } };
      if (m.type === "cancelled") return { ...s, batch: { ...b, status: "cancelled" } };
      if (m.type === "error") return { ...s, batch: { ...b, status: "error", error: m.detail || m.error } };
      return s;
    }
    case "retry":
      return { ...s, retry: s.retry + 1 };
    case "toast":
      return { ...s, toasts: [...s.toasts.filter((x) => x.text !== a.toast.text), a.toast].slice(-4) };
    case "untoast":
      return { ...s, toasts: s.toasts.filter((x) => x.id !== a.id) };
    default:
      return s;
  }
}

function presetPatch(p, scenario) {
  return {
    presetId: p.id, scenario: scenario ?? p.scenario, methods: null, focusKey: null, focusLane: null, focusZoom: false,
    episode: null, t: 0, batch: null, mode: p.options.mode, explainOpen: p.options.explain,
    pauseOnDecision: p.options.pause_on_decision, costHidden: [], seed: p.options.seed ?? SEED0,
  };
}

let toastSeq = 0;
let batchSeq = 0;

function App() {
  const [s, dispatch] = useReducer(reducer, undefined, init);
  const set = (patch) => dispatch({ type: "set", patch });
  const toast = (kind, text) => dispatch({ type: "toast", toast: { id: ++toastSeq, kind, text } });
  const errorText = (e) => {
    const code = e.body?.error;
    const key = code && t(s.lang, `error.${code}`) !== `error.${code}` ? `error.${code}` : "error.generic";
    return t(s.lang, key, { detail: e.body?.detail || e.message });
  };
  const episodes = useRef(new Map());
  const episodeReq = useRef(0);
  const dpTimer = useRef(null);
  // Playback clock lives outside the render cycle: the 3D floor is drawn every frame, the panels get t at ~10 Hz.
  const clock = useRef({ t: s.t, playing: s.playing, speed: s.speed, pauseOnDecision: s.pauseOnDecision,
                         focusLane: s.focusLane, pushed: null, last: 0, lastPush: 0 });
  const epRef = useRef(null);
  const sceneRef = useRef(null);
  const batchConn = useRef(null);
  const autoran = useRef(false);
  const keyRef = useRef(null);
  epRef.current = s.episode;
  Object.assign(clock.current, { playing: s.playing, speed: s.speed, pauseOnDecision: s.pauseOnDecision, focusLane: s.focusLane });
  if (s.t !== clock.current.pushed) clock.current.t = s.t;

  useEffect(() => {
    let raf = 0;
    let prev = clock.current.t;
    const loop = (now) => {
      const c = clock.current;
      const ep = epRef.current;
      const dt = c.last ? Math.min(0.1, (now - c.last) / 1000) : 0;
      c.last = now;
      if (ep) {
        const n = ep.steps.length;
        if (c.t > n) c.t = n;
        if (c.playing) {
          let nt = c.t + dt * c.speed;
          let stop = false;
          if (c.pauseOnDecision) {
            const nd = nextDecision(ep, c.t, c.focusLane != null ? [c.focusLane] : null);
            if (nd != null && nt >= nd) { nt = nd; stop = true; }
          }
          if (nt >= n) { nt = n; stop = true; }
          c.t = nt;
          if (stop) {
            c.playing = false;
            c.pushed = nt;
            dispatch({ type: "set", patch: { playing: false, t: nt } });
          } else if (now - c.lastPush > 100) {
            c.lastPush = now;
            c.pushed = c.t;
            dispatch({ type: "set", patch: { t: c.t } });
          }
        }
        const events = c.t > prev && c.t - prev < 1 ? eventsBetween(ep, prev, c.t) : [];
        prev = c.t;
        if (sceneRef.current) sceneRef.current.render(c.t, events, c.playing);
      } else if (sceneRef.current) {
        sceneRef.current.render(0, []);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  // Boot: presets and scenario facts, then the preset from the URL (or scene 1).
  useEffect(() => {
    (async () => {
      try {
        const [presets, list] = await Promise.all([api.getPresets(), api.getScenarios()]);
        const scenarios = Object.fromEntries(list.map((x) => [x.name, x]));
        const p = presets.find((x) => x.id === URL0.preset) || presets[0];
        const sc = URL0.scenario && p.scenarios.includes(URL0.scenario) ? URL0.scenario : p.scenario;
        const patch = { presets, scenarios, ready: true, ...presetPatch(p, sc) };
        if (URL0.mode) patch.mode = URL0.mode;
        if (URL0.explainOpen !== undefined) patch.explainOpen = URL0.explainOpen;
        if (URL0.t !== undefined) patch.t = URL0.t;
        if (URL0.seed !== undefined) patch.seed = URL0.seed;
        if (URL0.methods) patch.methods = URL0.methods;
        set(patch);
      } catch (e) {
        set({ offline: true });
      }
    })();
  }, []);

  // Theme and language on the document root (CSS tokens and the Korean font switch on these).
  useEffect(() => {
    document.documentElement.dataset.theme = s.theme;
    document.documentElement.lang = s.lang;
  }, [s.theme, s.lang]);

  // The URL mirrors the view, so any scene can be bookmarked.
  useEffect(() => {
    if (!s.ready) return;
    const q = writeState({
      preset: s.presetId, scenario: s.scenario || undefined, methods: s.methods || undefined,
      seed: s.seed !== SEED0 ? s.seed : undefined, theme: s.theme, lang: s.lang, mode: s.mode,
      explainOpen: s.explainOpen || undefined, costView: s.costView !== "gap" ? s.costView : undefined,
    });
    history.replaceState(null, "", location.pathname + q);
  }, [s.ready, s.presetId, s.scenario, s.methods, s.seed, s.theme, s.lang, s.mode, s.explainOpen, s.costView]);

  // Catalog and default methods for the current preset and scenario.
  useEffect(() => {
    if (!s.ready || !s.scenario) return undefined;
    let live = true;
    api.getMethods(s.scenario).then((catalog) => live && set({ catalog })).catch((e) => live && toast("error", errorText(e)));
    api.getPresetMethods(s.presetId, s.scenario)
      .then((r) => live && dispatch({ type: "presetMethods", presetId: s.presetId, scenario: s.scenario, ...r }))
      .catch((e) => live && toast("error", errorText(e)));
    return () => { live = false; };
  }, [s.ready, s.presetId, s.scenario, s.retry]);

  // The live episode: every selected method on the same shocks.
  useEffect(() => {
    if (!s.ready || !s.scenario || !s.methods || !s.methods.length) return;
    const key = `${s.scenario}|${s.methods.join(",")}|${s.seed}`;
    const id = ++episodeReq.current;
    if (episodes.current.has(key)) {
      set({ episode: episodes.current.get(key), loading: false });
      return;
    }
    set({ loading: true });
    api.postEpisode({ scenario: s.scenario, methods: s.methods, seed: s.seed })
      .then((ep) => {
        episodes.current.set(key, ep);
        if (id === episodeReq.current) set({ episode: ep, loading: false });
      })
      .catch((e) => {
        if (id !== episodeReq.current) return;
        set({ loading: false });
        if (e.status === 409) startDp(e.body.scenario || s.scenario);
        else toast("error", errorText(e));
      });
  }, [s.ready, s.scenario, s.methods, s.seed, s.retry]);

  useEffect(() => () => clearInterval(dpTimer.current), []);

  // A batch belongs to one scenario and method list: leaving them closes its connection (the server stops).
  useEffect(() => () => { if (batchConn.current) batchConn.current.close(); batchConn.current = null; }, [s.scenario, s.methods]);

  useEffect(() => {
    if (AUTORUN && !autoran.current && s.mode === "batch" && s.methods?.length) {
      autoran.current = true;
      a.runBatch(AUTORUN_N);
    }
  }, [s.mode, s.methods]);

  // Exact optimum not cached: solve it in the background, show progress, then run the episode again.
  async function startDp(sc) {
    clearInterval(dpTimer.current);
    set({ dpWait: { scenario: sc, elapsed: 0 } });
    const fail = (detail) => {
      clearInterval(dpTimer.current);
      set({ dpWait: null });
      toast("error", t(s.lang, "dp.failed", { detail }));
    };
    try {
      await api.solveDP(sc);
    } catch (e) {
      fail(e.body?.detail || e.message);
      return;
    }
    dpTimer.current = setInterval(async () => {
      try {
        const st = await api.dpStatus(sc);
        if (st.state === "done") {
          clearInterval(dpTimer.current);
          set({ dpWait: null });
          dispatch({ type: "retry" });
        } else if (st.state === "running") {
          set({ dpWait: { scenario: sc, elapsed: st.elapsed } });
        } else {
          fail(st.detail || st.state);
        }
      } catch (e) {
        fail(e.body?.detail || e.message);
      }
    }, 1000);
  }

  const a = {
    choosePreset(id) {
      const p = s.presets.find((x) => x.id === id);
      if (p && id !== s.presetId) set(presetPatch(p));
    },
    chooseScenario(sc) {
      if (sc !== s.scenario) set({ scenario: sc, methods: null, focusKey: null, focusLane: null, focusZoom: false, episode: null, t: 0, batch: null });
    },
    setMode: (mode) => set({ mode }),
    setLang(lang) {
      document.documentElement.lang = lang;
      set({ lang });
    },
    toggleTheme() {
      const theme = s.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = theme;    // before the 3D floor re-reads the colour tokens
      set({ theme });
    },
    togglePlay() {
      const n = s.episode ? s.episode.steps.length : 0;
      if (!n) return;
      if (!s.playing && clock.current.t >= n) set({ t: 0, playing: true });
      else set({ playing: !s.playing, t: clock.current.t });
    },
    seek(x) {
      const n = s.episode ? s.episode.steps.length : 0;
      set({ t: Math.max(0, Math.min(n, x)) });
    },
    step(dir, by = 1) {
      const n = s.episode ? s.episode.steps.length : 0;
      const c = clock.current.t;
      const onTick = Math.abs(c - Math.round(c)) < 1e-6;
      const x = dir > 0 ? Math.floor(c + 1e-6) + by : onTick ? Math.round(c) - by : Math.floor(c) - (by - 1);
      set({ playing: false, t: Math.max(0, Math.min(n, x)) });
    },
    /** One animation frame (player.FRAME) back or ahead; pauses like the inspection steps. */
    frame(dir) {
      const n = s.episode ? s.episode.steps.length : 0;
      if (n) set({ playing: false, t: fineStep(clock.current.t, dir, n) });
    },
    toStart: () => set({ t: 0 }),
    cycleSpeed: () => set({ speed: SPEEDS[(SPEEDS.indexOf(s.speed) + 1) % SPEEDS.length] }),
    togglePauseOnDecision: () => set({ pauseOnDecision: !s.pauseOnDecision }),
    // A click zooms onto the line; a second click on it (or a click beside the lines) goes back to the overview.
    clickLane: (i) => set(i == null || (i === s.focusLane && s.focusZoom) ? { focusLane: null, focusZoom: false }
      : { focusLane: i, focusZoom: true }),
    openDrawer: () => set({ drawerOpen: true }),
    closeDrawer: () => set({ drawerOpen: false }),
    applyMethods: (methods) => dispatch({ type: "methods", methods }),
    toggleExplain: () => set({ explainOpen: !s.explainOpen }),
    setCostView: (costView) => set({ costView }),
    toggleCostLine: (key) => set({ costHidden: s.costHidden.includes(key) ? s.costHidden.filter((k) => k !== key) : [...s.costHidden, key] }),
    toggleHelp: () => set({ helpOpen: !s.helpOpen, guideOpen: false }),
    toggleGuide: () => set({ guideOpen: !s.guideOpen, helpOpen: false }),
    toggleFullscreen() {
      if (document.fullscreenElement) document.exitFullscreen?.();
      else document.documentElement.requestFullscreen?.().catch(() => {});
    },
    runBatch(n) {
      if (!s.methods?.length) return;
      if (batchConn.current) batchConn.current.close();
      const id = ++batchSeq;
      const keys = s.methods.slice();
      const preset = s.presets.find((p) => p.id === s.presetId);
      set({ batch: { id, status: "running", n, keys, rows: Object.fromEntries(keys.map((k) => [k, []])), done: null, error: null } });
      batchConn.current = api.openBatch({ scenario: s.scenario, methods: keys, n, ref: keys[0],
                                          record_q: (preset?.panels || []).includes("qbias") },
                                        (m) => dispatch({ type: "batchMsg", id, m }));
    },
    cancelBatch() {
      if (batchConn.current) batchConn.current.cancel();
    },
    async uploaded() {
      const catalog = await api.getMethods(s.scenario);
      set({ catalog });
      return catalog;
    },
  };

  // Presenter keys (see keys.js); the handler is refreshed every render so it sees the current state.
  keyRef.current = (e) => {
    const inField = isTextField(e.target);
    const c = keyCommand({ key: e.key, shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey, inField });
    if (!c || !s.ready) return;
    const preset = s.presets.find((p) => p.id === s.presetId);
    const live = s.mode === "live" && preset?.group !== "info";
    const run = {
      play: () => live && a.togglePlay(),
      step: () => live && a.step(Math.sign(c.arg), Math.abs(c.arg)),
      frame: () => live && a.frame(c.arg),
      guide: () => live && a.toggleGuide(),
      scene: () => { const p = s.presets.find((x) => x.hotkey === c.arg); if (p) a.choosePreset(p.id); },
      explain: () => live && a.toggleExplain(),
      batch: () => preset?.group !== "info" && a.setMode(s.mode === "live" ? "batch" : "live"),
      theme: a.toggleTheme,
      lang: () => a.setLang(s.lang === "en" ? "ko" : "en"),
      fullscreen: a.toggleFullscreen,
      methods: () => preset?.group !== "info" && set({ drawerOpen: !s.drawerOpen }),
      help: a.toggleHelp,
      close: () => { if (s.helpOpen || s.guideOpen) set({ helpOpen: false, guideOpen: false }); else return false; return true; },
    }[c.cmd];
    if (c.cmd === "close") {
      if (run()) e.preventDefault();
      return;
    }
    if (c.cmd === "play" || c.cmd === "step" || c.cmd === "frame") e.preventDefault();      // no page scroll, no focused-button click
    run();
  };
  useEffect(() => {
    const onKey = (e) => keyRef.current && keyRef.current(e);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const labelOf = useMemo(() => {
    const map = new Map(s.catalog.map((c) => [c.key, c.label]));
    (s.episode?.lanes || []).forEach((l) => map.set(l.key, l.label));
    return (k) => map.get(k) || k;
  }, [s.catalog, s.episode]);

  if (s.offline) {
    return html`<div class="boot"><div class="boot-card is-error"><${Icon} name="alert" size=${22} />
      <span>${t(s.lang, "app.offline")}</span></div></div>`;
  }
  if (!s.ready) return html`<div class="boot"><div class="boot-card"><span class="spinner" />${t(s.lang, "app.loading")}</div></div>`;

  const preset = s.presets.find((p) => p.id === s.presetId);
  const info = s.scenarios[s.scenario];
  const isInfo = preset.group === "info";
  return html`<div class=${`shell mode-${s.mode}`}>
    <${Header} s=${s} a=${a} />
    <main class="main">
      ${isInfo ? html`<${InfoCard} lang=${s.lang} theme=${s.theme}><${QuestionCard} preset=${preset} lang=${s.lang} /></${InfoCard}>`
        : s.mode === "batch" ? html`<${BatchView} s=${s} a=${a} preset=${preset} labelOf=${labelOf}>
            <${QuestionCard} preset=${preset} lang=${s.lang}>
              ${preset.options.factor_pills && html`<${FactorPills} pills=${preset.options.factor_pills}
                scenario=${s.scenario} lang=${s.lang} onChoose=${a.chooseScenario} />`}
            </${QuestionCard}></${BatchView}>`
        : html`
          <section class="stage" aria-label=${t(s.lang, "panel.floor")}>
            <${Stage3D} s=${s} sceneRef=${sceneRef} onLaneClick=${a.clickLane} />
            <div class="stage-overlay">
              <${QuestionCard} preset=${preset} lang=${s.lang}>
                ${preset.options.factor_pills && html`<${FactorPills} pills=${preset.options.factor_pills}
                  scenario=${s.scenario} lang=${s.lang} onChoose=${a.chooseScenario} />`}
              </${QuestionCard}>
              <div class="facts">${scenarioFacts(info, s.lang).map((f) => html`<span class="fact">${f}</span>`)}</div>
            </div>
            ${s.loading && html`<div class="stage-loading"><span class="spinner" />${t(s.lang, "episode.loading")}</div>`}
            ${s.episode && html`<div class="stage-bottom"><${Transport} s=${s} a=${a} n=${s.episode.steps.length} /></div>`}
            ${s.episode && html`<div class="stage-tools">
              <button class=${`icon-btn ${s.guideOpen ? "is-on" : ""}`} title=${`${t(s.lang, "keys.guide")} (G)`}
                aria-label=${t(s.lang, "keys.guide")} aria-pressed=${s.guideOpen} onClick=${a.toggleGuide}>
                <${Icon} name="cube" size=${16} /></button>
              <button class="icon-btn" title=${t(s.lang, "stage.resetView")}
                aria-label=${t(s.lang, "stage.resetView")} onClick=${() => sceneRef.current?.resetView()}>
                <${Icon} name="recenter" size=${16} /></button>
            </div>`}
          </section>
          <${Side} s=${s} a=${a} />`}
    </main>
    ${!isInfo && s.mode === "live" && html`<footer class="bottom">
      <${Panel} title=${t(s.lang, "panel.timeline")} cls="panel-timeline"
        actions=${s.episode && html`<span class="panel-actions">${timelineLegend(s.episode, s.lang)}<span class="hint">${t(s.lang, "timeline.hint")}</span></span>`}>
        ${s.episode ? html`<${Timeline} ep=${s.episode} now=${s.t} lang=${s.lang} theme=${s.theme} onSeek=${a.seek} />`
          : html`<div class="empty">${t(s.lang, "panel.empty")}</div>`}
      </${Panel}>
    </footer>`}
    <${MethodsDrawer} open=${s.drawerOpen} catalog=${s.catalog} selected=${s.methods} scenario=${s.scenario}
      lang=${s.lang} onApply=${a.applyMethods} onClose=${a.closeDrawer} onUploaded=${a.uploaded} onToast=${toast} />
    ${s.dpWait && html`<${DpSheet} wait=${s.dpWait} lang=${s.lang} />`}
    <${Toasts} toasts=${s.toasts} onClose=${(id) => dispatch({ type: "untoast", id })} />
    ${s.helpOpen && html`<${KeyHelp} lang=${s.lang} onClose=${a.toggleHelp} />`}
    ${s.guideOpen && !isInfo && s.mode === "live" && html`<${FloorGuide} lang=${s.lang} onClose=${a.toggleGuide} />`}
  </div>`;
}

/** Pixels the overlays take from the stage: the question card at the top, the player bar at the bottom. */
function stageSafeArea(host) {
  const stage = host.parentElement;
  const box = stage.getBoundingClientRect();
  const over = stage.querySelector(".stage-overlay");
  const bar = stage.querySelector(".stage-bottom");
  return {
    top: over ? over.getBoundingClientRect().bottom - box.top : 0,
    bottom: bar ? box.bottom - bar.getBoundingClientRect().top : 0,
  };
}

/** Hosts the Three.js floor; loaded lazily so the rest of the page works even without WebGL. */
function Stage3D({ s, sceneRef, onLaneClick }) {
  const host = useRef(null);
  const click = useRef(onLaneClick);
  click.current = onLaneClick;
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(null);
  useEffect(() => {
    let gone = false;
    let scene = null;
    import("./scene3d.js").then(({ createFactory }) => {
      if (gone) return;
      try {
        scene = createFactory(host.current, { theme: s.theme, safeArea: () => stageSafeArea(host.current) });
      } catch (e) {
        setFailed(String(e.message || e));
        return;
      }
      scene.onLaneClick((i) => click.current(i));
      sceneRef.current = scene;
      setReady(true);
    }).catch((e) => setFailed(String(e.message || e)));
    return () => {
      gone = true;
      sceneRef.current = null;
      if (scene) scene.dispose();
    };
  }, []);
  useEffect(() => { if (ready) sceneRef.current.setTheme(s.theme); }, [ready, s.theme]);
  useEffect(() => { if (ready) sceneRef.current.setEpisode(s.episode); }, [ready, s.episode]);
  useEffect(() => { if (ready) sceneRef.current.focusLane(s.focusLane, 650, s.focusZoom); }, [ready, s.focusLane, s.focusZoom]);
  return html`<div class="stage-canvas" ref=${host}>
    ${failed && html`<div class="stage-fail"><${Icon} name="alert" />${t(s.lang, "stage.noWebgl", { detail: failed })}</div>`}
  </div>`;
}

export function Panel({ title, cls = "", actions, children }) {
  return html`<section class=${`panel ${cls}`}>
    <div class="panel-head"><h2 class="panel-title">${title}</h2>${actions}</div>
    <div class="panel-body">${children}</div>
  </section>`;
}

function QuestionCard({ preset, lang, children }) {
  const parts = presetParts(preset, lang);
  return html`<div class="question-card">
    <div class="question-head"><span class="tag">${parts.tag}</span><span class="question-title">${parts.name}</span></div>
    <p class="question-text">${preset.question[lang] || preset.question.en}</p>
    ${children}
  </div>`;
}

/** The column beside the floor: live KPIs, then Explain (when open) and the cumulative cost, or cost and breakdown. */
function Side({ s, a }) {
  const ep = s.episode;
  const lang = s.lang;
  const hidden = ep ? ep.lanes.map((l, i) => (s.costHidden.includes(l.key) ? i : -1)).filter((i) => i >= 0) : [];
  const hiddenKey = hidden.join(",");
  const cost = useMemo(() => (ep ? liveCostOption(ep, s.t, lang, s.costView, hidden) : null),
                       [ep, s.t, lang, s.theme, s.costView, hiddenKey]);
  const parts = useMemo(() => (ep && !s.explainOpen ? breakdownOption(ep, s.t, lang) : null), [ep, s.t, lang, s.theme, s.explainOpen]);
  const tk = tokens();
  const explainBtn = html`<button class=${`chip-btn ${s.explainOpen ? "is-on" : ""}`} onClick=${a.toggleExplain}
    aria-pressed=${s.explainOpen} title=${t(lang, "explain.toggleHint")}><${Icon} name="info" size=${15} />${t(lang, "panel.explain")}</button>`;
  const empty = html`<div class="empty">${t(lang, "panel.empty")}</div>`;
  return html`<aside class=${`side ${s.explainOpen ? "is-explain" : ""}`}>
    <${Panel} title=${t(lang, "panel.kpi")} cls="panel-kpi" actions=${explainBtn}>
      ${ep ? html`<${KpiPanel} ep=${ep} now=${s.t} lang=${lang} />` : empty}
    </${Panel}>
    ${s.explainOpen && html`<${Panel} title=${t(lang, "panel.explain")} cls="panel-explain">
      ${ep ? html`<${ExplainPanel} ep=${ep} now=${s.t} lang=${lang} focusLane=${s.focusLane} />` : empty}
    </${Panel}>`}
    <${Panel} title=${t(lang, "panel.cost")} cls="panel-cost" actions=${html`<${Segmented} cls="is-small" value=${s.costView}
      label=${t(lang, "panel.cost")} onChange=${a.setCostView}
      options=${["gap", "total"].map((v) => ({ value: v, label: t(lang, `cost.${v}`), title: t(lang, `cost.${v}Hint`) }))} />`}>
      ${ep && html`<${Legend} onToggle=${(i) => a.toggleCostLine(ep.lanes[i].key)} hint=${t(lang, "cost.toggleHint")}
        items=${ep.lanes.map((l, i) => ({ key: "line", color: tk.lanes[i % 6], text: `${i + 1}  ${l.label}`, off: hidden.includes(i) }))} />`}
      <div class="chart-wrap">${cost ? html`<${Chart} option=${cost} label=${t(lang, "panel.cost")} />` : empty}</div>
    </${Panel}>
    ${!s.explainOpen && html`<${Panel} title=${t(lang, "panel.breakdown")} cls="panel-breakdown"
      actions=${html`<${Legend} cls="is-inline" items=${["I", "D", "R"].map((k) => ({ key: "rect", color: tk[`cost${k}`], text: t(lang, `chart.${k}`) }))} />`}>
      ${parts ? html`<${Chart} option=${parts} label=${t(lang, "panel.breakdown")} />` : empty}
    </${Panel}>`}
  </aside>`;
}

render(html`<${App} />`, document.getElementById("app"));
