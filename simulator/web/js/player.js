// Playback model: what every line looks like at playback time t, from the episode JSON (simulator/engine.py).
// Pure functions, no DOM and no vendor imports, so they are unit-tested under node.
//
// Time t runs over [0, n_steps]. In interval j (u = t - j), u < DECISION is the inspection and replacement
// phase; afterwards the process time is s = (u - DECISION) / (1 - DECISION) * tau.

export const DECISION = 0.15;
/** One animation frame for frame-by-frame stepping: 1/20 of an interval, so the inspection phase is exactly
 *  3 frames and the run 17. */
export const FRAME = 0.05;

/** The next grid point (multiples of FRAME) after t in direction dir (+1 / -1), kept inside [0, n]. */
export function fineStep(t, dir, n) {
  const k = t / FRAME;
  const near = Math.round(k);
  const on = Math.abs(k - near) < 1e-6;
  const next = dir > 0 ? (on ? near : Math.floor(k)) + 1 : (on ? near : Math.ceil(k)) - 1;
  return Math.max(0, Math.min(n, Number((next * FRAME).toFixed(10))));
}

/** Interval index, position u in it, process time s and phase for playback time t. */
export function locate(ep, t) {
  const n = ep.steps.length;
  const tt = Math.max(0, Math.min(Number.isFinite(t) ? t : 0, n));
  let j = Math.floor(tt);
  let u = tt - j;
  if (j >= n) {
    j = n - 1;
    u = 1;
  }
  const s = u < DECISION ? 0 : ((u - DECISION) / (1 - DECISION)) * ep.scenario.tau;
  return { j, u, s, phase: u < DECISION ? "decide" : "run", t: tt };
}

const atOf = (j, s, tau) => j + DECISION + (1 - DECISION) * (s / tau);

/** Cumulative degradation of component k by process time s: a step function for compound Poisson,
 *  linear between the frames (from 0 at s = 0) for gamma. */
export function cumAt(path, s, k, process) {
  if (!path || !path.t.length || s <= 0) return 0;
  const T = path.t;
  const C = path.cum;
  if (process === "cpp") {
    let v = 0;
    for (let i = 0; i < T.length && T[i] <= s; i++) v = C[i][k];
    return v;
  }
  let t0 = 0;
  let c0 = 0;
  for (let i = 0; i < T.length; i++) {
    if (s <= T[i]) return T[i] > t0 ? c0 + ((s - t0) / (T[i] - t0)) * (C[i][k] - c0) : C[i][k];
    t0 = T[i];
    c0 = C[i][k];
  }
  return c0;
}

/** Levels (d / delta) of one line at t, which components are failed, whether the line is down, whether it stands
 *  in a replacement stop (E23: down for the first stop units after a replacement, not failed), and the phase. */
export function levelsAt(ep, lane, t) {
  const { j, u, s, phase } = locate(ep, t);
  const L = ep.steps[j].lanes[lane];
  if (phase === "decide") {
    const p = u / DECISION;
    const levels = L.level.map((x, k) => x + (L.post[k] - x) * p);
    const failed = levels.map((x) => x >= 1);
    return { levels, failed, down: failed.some(Boolean), phase };
  }
  if (!L.ran) {
    return { levels: L.post.slice(), failed: L.post.map((x) => x >= 1), down: true, phase };
  }
  if (L.t_fail != null && s >= L.t_fail) {
    return { levels: L.end.slice(), failed: L.end.map((x) => x >= 1), down: true, phase };
  }
  const path = ep.steps[j].path;
  const proc = ep.scenario.process;
  const stop = L.stop || 0;   // E23: a line that replaced stands still first, then meets the shocks after its stop
  const levels = L.post.map((x, k) => Math.min(x + (s > stop ? cumAt(path, s, k, proc) - cumAt(path, stop, k, proc) : 0),
    0.9999));
  return { levels, failed: levels.map(() => false), down: false, stopped: s < stop, phase };
}

/** Costs of one line up to t. An interval's inspection and replacement costs count at its decision,
 *  downtime cost grows linearly over the down part of the interval. */
export function costsUpTo(ep, lane, t) {
  const tau = ep.scenario.tau;
  const here = locate(ep, t);
  let I = 0;
  let D = 0;
  let R = 0;
  let failures = 0;
  let replacements = 0;
  let downtimeH = 0;
  for (let j = 0; j < ep.steps.length; j++) {
    const u = here.t - j;
    if (u < DECISION) break;
    const L = ep.steps[j].lanes[lane];
    const tf = L.t_fail ?? 0;
    const stopH = L.stop || 0;   // replacement stop (E23): downtime too
    const downH = L.t_fail != null ? tau - L.t_fail + stopH : !L.ran ? tau : stopH;
    I += L.cost.I;
    R += L.cost.R;
    replacements += L.n_rep;
    if (u >= 1) {
      D += L.cost.D;
      downtimeH += downH;
      failures += L.failure;
      continue;
    }
    const s = ((u - DECISION) / (1 - DECISION)) * tau;
    // downtime so far: the replacement stop at the start, then the time since a failure (all of it when the line stood)
    const sofar = !L.ran ? s : Math.min(s, stopH) + (L.t_fail != null ? Math.max(0, s - L.t_fail) : 0);
    const frac = downH > 0 ? Math.min(1, sofar / downH) : 1;
    D += L.cost.D * frac;
    downtimeH += downH * frac;
    if (L.failure && s >= tf) failures += L.failure;
  }
  const total = I + D + R;
  return { I, D, R, total, failures, replacements, downtimeH, costRate: here.t > 0 ? total / (here.t * tau) : 0 };
}

/** Events with t0 < at <= t1, in time order: inspections, replacements, shocks (compound Poisson only)
 *  and failures. lane null means every line; comp null with shared = true is a shock to every component. */
export function eventsBetween(ep, t0, t1) {
  const out = [];
  if (!(t1 > t0)) return out;
  const tau = ep.scenario.tau;
  const last = Math.min(ep.steps.length - 1, Math.floor(t1));
  for (let j = Math.max(0, Math.floor(t0)); j <= last; j++) {
    const st = ep.steps[j];
    const push = (e) => { if (e.at > t0 && e.at <= t1) out.push({ j, ...e }); };
    push({ type: "inspection", lane: null, comp: null, at: j });
    st.lanes.forEach((L, i) => L.replace.forEach((r, k) => {
      if (r) push({ type: "replace", lane: i, comp: k, at: j });   // with the inspection, as the fill empties
    }));
    const timed = [];
    if (st.path && ep.scenario.process === "cpp") {
      st.path.t.forEach((s, e) => {
        const hit = st.path.shock[e];
        timed.push({ type: "shock", lane: null, comp: hit === "shared" ? null : hit, shared: hit === "shared", s, ord: 0 });
      });
    }
    st.lanes.forEach((L, i) => {
      if (!L.ran || !L.failure || L.t_fail == null) return;
      L.end.forEach((x, k) => { if (x >= 1 && L.post[k] < 1) timed.push({ type: "fail", lane: i, comp: k, s: L.t_fail, ord: 1 }); });
    });
    timed.sort((a, b) => a.s - b.s || a.ord - b.ord);
    for (const e of timed) {
      push({ type: e.type, lane: e.lane, comp: e.comp, shared: e.shared || false, at: atOf(j, e.s, tau) });
    }
  }
  return out;
}

/** What a module being replaced shows in one frame. decide: the component is replaced in the current decision
 *  phase, at p = u / DECISION; first: it carries the visit's cost label; dropA and popA: the real-time drop and
 *  label started by the replacement event at the inspection (0 = just started, 1 = over).
 *  - Playing, the real-time drop is the only one, so a replacement sinks once at every speed.
 *  - Paused, stepped or scrubbed, a module in the decision phase holds the pose of the playback time once the
 *    real-time drop is over, and the cost label holds still above it (held).
 *  drop: 0 = in place, 1 = lowest; label: null or { rise, opacity, held }. */
export function replaceFx({ playing, decide, p, first, dropA, popA }) {
  const live = dropA < 1;
  const drop = live ? Math.sin(Math.PI * dropA) : !playing && decide ? Math.sin(Math.PI * p) : 0;
  let label = null;
  if (!playing && decide && first) label = { rise: 0.3 * p, opacity: 1, held: true };
  else if (popA < 1) label = { rise: popA, opacity: Math.max(0, 1 - popA * popA), held: false };
  return { drop, live, label };
}

/** One frame of a module's replacement effects. m = { dropA, popA, held } is its real-time state (the replace
 *  event sets dropA and popA to 0); dt is the frame's real time in seconds. The drop lasts 1/1.5 s, the label
 *  1/0.7 s. When play resumes on a pose held at the last paused frame, the drop and label carry on from that pose,
 *  so nothing jumps; at p = 0 the drop already ran when playback reached the inspection, so it is not repeated.
 *  Returns what replaceFx shows. */
export function stepReplace(m, { dt, playing, decide, p, first }) {
  m.dropA = Math.min(1, m.dropA + dt * 1.5);
  m.popA = Math.min(1, m.popA + dt * 0.7);
  if (playing && m.held) {
    if (m.held.p > 0 && m.dropA >= 1) m.dropA = m.held.p;
    if (m.held.first) m.popA = 0.3 * m.held.p;
  }
  m.held = !playing && decide ? { p, first } : null;
  return replaceFx({ playing, decide, p, first, dropA: m.dropA, popA: m.popA });
}

/** The next interval j > t at which one of the given lines (all when lanes is null) replaces something. */
export function nextDecision(ep, t, lanes = null) {
  const keep = lanes == null ? () => true : (i) => [].concat(lanes).includes(i);
  for (let j = Math.floor(t) + 1; j < ep.steps.length; j++) {
    if (ep.steps[j].lanes.some((L, i) => keep(i) && L.replace.some(Boolean))) return j;
  }
  return null;
}
