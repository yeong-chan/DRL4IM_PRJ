import test from "node:test";
import assert from "node:assert/strict";
import { DECISION, FRAME, costsUpTo, eventsBetween, fineStep, levelsAt, nextDecision, replaceFx, stepReplace } from "../js/player.js";

// 1 lane, K = 1, tau = 10, two intervals. Interval 0 runs from post 0.2 with shocks at 5 and 9.5;
// interval 1 replaces the component and fails at t_fail = 4.
const ep = {
  scenario: { name: "toy", K: 1, tau: 10, n_steps: 2, H: 20, c_I: 5, c_R: [40], process: "cpp" },
  lanes: [{ key: "x", label: "x", kind: "rule", meta: {} }],
  steps: [
    { j: 0, path: { t: [5, 9.5], cum: [[0.1], [0.3]], shock: [0, 0] },
      lanes: [{ level: [0.2], failed: [false], action: 0, replace: [0], post: [0.2], ran: true, t_fail: null,
                end: [0.5], cost: { I: 5, D: 0, R: 0 }, failure: 0, n_rep: 0, explain: null }] },
    { j: 1, path: { t: [4, 8], cum: [[1.2], [1.5]], shock: [0, 0] },
      lanes: [{ level: [0.5], failed: [false], action: 1, replace: [1], post: [0], ran: true, t_fail: 4,
                end: [1.2], cost: { I: 5, D: 30, R: 40 }, failure: 1, n_rep: 1, explain: null }] },
  ],
  totals: [{ cost_rate: 4, tc_I: 10, tc_D: 30, tc_R: 40, n_system_failures: 1, n_replacements: 1, downtime_raw: 6 }],
};

const at = (j, s) => j + DECISION + (1 - DECISION) * (s / 10);

test("level follows post + cum and freezes at failure", () => {
  assert.ok(Math.abs(levelsAt(ep, 0, 0.15 + 0.85 * 0.6).levels[0] - 0.3) < 1e-12);   // s = 6 -> after the event at 5
  assert.equal(levelsAt(ep, 0, 1.15 + 0.85 * 0.9).down, true);                         // s = 9 > t_fail = 4
  assert.ok(Math.abs(levelsAt(ep, 0, at(0, 4.9)).levels[0] - 0.2) < 1e-12);           // before the first shock
  assert.deepEqual(levelsAt(ep, 0, at(1, 9)).levels, [1.2]);                           // frozen at `end`
  assert.equal(levelsAt(ep, 0, at(1, 3)).down, false);
});

test("the decision phase moves the level from `level` to `post`", () => {
  const mid = levelsAt(ep, 0, 1 + DECISION / 2);
  assert.equal(mid.phase, "decide");
  assert.ok(Math.abs(mid.levels[0] - 0.25) < 1e-12);
  assert.equal(levelsAt(ep, 0, 0.5).phase, "run");
});

test("costs accrue: I and R at the decision, D linearly", () => {
  const c = costsUpTo(ep, 0, 2);
  assert.equal(c.total, ep.totals[0].tc_I + ep.totals[0].tc_D + ep.totals[0].tc_R);
  assert.equal(c.failures, 1);
  assert.equal(c.replacements, 1);
  assert.ok(Math.abs(c.costRate - ep.totals[0].cost_rate) < 1e-12);
  const half = costsUpTo(ep, 0, at(1, 7));                     // 3 of the 6 down hours
  assert.ok(Math.abs(half.D - 15) < 1e-9 && half.I === 10 && half.R === 40);
  assert.ok(Math.abs(half.downtimeH - 3) < 1e-9);
  assert.equal(costsUpTo(ep, 0, 0).costRate, 0);
});

test("nextDecision finds the replacement", () => {
  assert.equal(nextDecision(ep, 0.5), 1);
  assert.equal(nextDecision(ep, 1), null);
  assert.equal(nextDecision(ep, 0.5, [1]), null);              // filtered to a lane that does not exist
});

test("events: inspections, replacements, shocks and failures in time order", () => {
  const ev = eventsBetween(ep, 0.99, 2);
  assert.deepEqual(ev.map((e) => e.type), ["inspection", "replace", "shock", "fail", "shock"]);
  assert.ok(ev.every((e, i) => i === 0 || ev[i - 1].at <= e.at));
  assert.equal(ev.find((e) => e.type === "fail").at, at(1, 4));
  assert.equal(eventsBetween(ep, 0.2, 0.3).length, 0);
});

test("a replacement event comes at the inspection itself", () => {
  assert.equal(eventsBetween(ep, 0.99, 2).find((e) => e.type === "replace").at, 1);
  assert.equal(eventsBetween(ep, 0.99, 1).filter((e) => e.type === "replace").length, 1);   // pausing on the decision
  assert.equal(eventsBetween(ep, 1, 1.1).filter((e) => e.type === "replace").length, 0);    // resuming does not repeat it
});

// One replaced module as scene3d.js updates it, driven by the playback clock as in app.js (speed in intervals
// per second, playback stops at the episode's end) for `seconds` of real time: what it shows at each frame.
function playDrops(speed, { t0 = 0.9, pauseAt = null, pauseFor = 0, dt = 1 / 240, seconds = 2 } = {}) {
  const m = { dropA: 1, popA: 1, held: null };
  let t = t0;
  let playing = true;
  let paused = 0;
  const out = [];
  for (let now = 0; now < seconds + pauseFor; now += dt) {
    const prev = t;
    if (!playing && (paused += dt) >= pauseFor) playing = true;   // the key press; this frame already moves t
    if (playing) {
      t = Math.min(2, t + dt * speed);
      if (pauseAt != null && prev < pauseAt && t >= pauseAt) { t = pauseAt; playing = false; }
    }
    for (const e of eventsBetween(ep, prev, t)) if (e.type === "replace") { m.dropA = 0; m.popA = 0; }
    const u = t - Math.floor(t);
    const decide = Math.floor(t) === 1 && u < DECISION;
    out.push(stepReplace(m, { dt, playing, decide, p: decide ? u / DECISION : 1, first: decide }));
  }
  return out;
}

const dips = (frames) => frames.filter((f, i) => i > 0 && i < frames.length - 1
  && f.drop > 0.5 && f.drop >= frames[i - 1].drop && f.drop > frames[i + 1].drop).length;

test("a replaced module sinks once at every playback speed", () => {
  for (const speed of [0.5, 1, 2, 4, 16]) assert.equal(dips(playDrops(speed)), 1, `speed ${speed}`);
});

test("pausing on the decision: the module sinks once, and once only when play resumes", () => {
  const f = playDrops(0.5, { pauseAt: 1, pauseFor: 2 });
  assert.equal(dips(f), 1);
  assert.ok(f.some((x) => x.label && x.label.held));            // the cost label holds still while paused
  const labels = f.map((x) => (x.label ? 1 : 0)).join("").replace(/1+/g, "1").replace(/0/g, "");
  assert.equal(labels, "1");                                     // and is on screen in one stretch, not twice
});

test("paused inside the decision phase, the module holds the pose of the playback time", () => {
  const fx = replaceFx({ playing: false, decide: true, p: 0.5, first: true, dropA: 1, popA: 1 });
  assert.equal(fx.drop, 1);
  assert.deepEqual(fx.label, { rise: 0.15, opacity: 1, held: true });
  const live = replaceFx({ playing: false, decide: true, p: 0.5, first: true, dropA: 0.25, popA: 1 });
  assert.ok(Math.abs(live.drop - Math.sin(Math.PI * 0.25)) < 1e-12);   // a running real-time drop wins
  const play = replaceFx({ playing: true, decide: true, p: 0.5, first: true, dropA: 1, popA: 1 });
  assert.equal(play.drop, 0);                                          // playing: the real-time drop only
  assert.equal(play.label, null);
});

test("resuming from a held pose carries the drop and the label on without a jump", () => {
  const m = { dropA: 1, popA: 1, held: null };
  const pose = { decide: true, p: 1 / 3, first: true };
  const before = stepReplace(m, { dt: 0.02, playing: false, ...pose });
  const after = stepReplace(m, { dt: 0.02, playing: true, ...pose, p: 1 / 3 + 0.05 });   // t moved on this frame
  assert.ok(Math.abs(after.drop - before.drop) < 0.1, `${before.drop} -> ${after.drop}`);
  assert.ok(Math.abs(after.label.rise - before.label.rise) < 0.05);
  const atStart = { dropA: 1, popA: 1, held: null };                  // held at p = 0: the drop already ran
  stepReplace(atStart, { dt: 0.02, playing: false, decide: true, p: 0, first: true });
  assert.equal(stepReplace(atStart, { dt: 0.02, playing: true, decide: true, p: 0.2, first: true }).drop, 0);
});

import { readFileSync } from "node:fs";
const fixture = (name) => JSON.parse(readFileSync(new URL(`./fixtures/episode_${name}.json`, import.meta.url)));

for (const name of ["cpp_B", "gp_K2s_cal8"]) {
  test(`the playback adds up to the engine's totals (${name})`, () => {
    const real = fixture(name);
    const n = real.scenario.n_steps;
    real.totals.forEach((tot, i) => {
      const c = costsUpTo(real, i, n);
      assert.ok(Math.abs(c.total - (tot.tc_I + tot.tc_D + tot.tc_R)) < 1e-6, `${name} lane ${i} total`);
      assert.ok(Math.abs(c.costRate - tot.cost_rate) < 1e-9);
      assert.equal(c.failures, tot.n_system_failures);
      assert.equal(c.replacements, tot.n_replacements);
      assert.ok(Math.abs(c.downtimeH - tot.downtime_raw) < 1e-6);
    });
  });

  test(`levels at the end of each interval match the engine (${name})`, () => {
    const real = fixture(name);
    real.steps.forEach((st, j) => st.lanes.forEach((L, i) => {
      const got = levelsAt(real, i, j + 0.999999).levels;
      got.forEach((x, k) => assert.ok(Math.abs(x - Math.min(L.end[k], L.end[k] >= 1 ? L.end[k] : 0.9999)) < 2e-3,
        `${name} j=${j} lane ${i} comp ${k}: ${x} vs ${L.end[k]}`));
    }));
  });
}

test("frame steps walk a fixed grid of 1/20 interval that lands on the end of the inspection phase", () => {
  assert.equal(FRAME, 0.05);
  assert.ok(Math.abs(DECISION / FRAME - Math.round(DECISION / FRAME)) < 1e-9);   // 3 frames of inspection, then the run
  let x = 0;
  for (let i = 0; i < 3; i++) x = fineStep(x, 1, 2);
  assert.equal(x, DECISION);
  for (let i = 0; i < 17; i++) x = fineStep(x, 1, 2);
  assert.equal(x, 1);                                                             // no drift after 20 steps
});

test("a frame step from between two grid points goes to the nearer one in that direction", () => {
  assert.equal(fineStep(0.37, 1, 2), 0.4);
  assert.equal(fineStep(0.37, -1, 2), 0.35);
  assert.equal(fineStep(0.4, -1, 2), 0.35);
  assert.equal(fineStep(0.15000000001, -1, 2), 0.1);   // float noise on a grid point counts as on it
  assert.equal(fineStep(0.14999999999, 1, 2), 0.2);
});

test("frame steps stay inside the episode", () => {
  assert.equal(fineStep(0, -1, 2), 0);
  assert.equal(fineStep(2, 1, 2), 2);
  assert.equal(fineStep(1.98, 1, 2), 2);
});
