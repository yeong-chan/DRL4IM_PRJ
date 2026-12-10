import { test } from "node:test";
import assert from "node:assert/strict";
import { actionLabel, explainLane, qRows, ruleSentence, treeSentence } from "../js/explain.js";

test("action labels", () => {
  assert.equal(actionLabel([0, 0], "en"), "Do nothing");
  assert.equal(actionLabel([1, 0, 1], "en"), "Replace C1+C3");
  assert.equal(actionLabel([0, 1], "ko"), "C2 교체");
  assert.equal(actionLabel([0, 0, 0], "ko"), "조치 없음");
});

test("rule sentence", () => {
  const e = { levels: [0.72, 0.6], failed: [false, false], theta_L: [0.55, 0.55], theta_U: [0.7, 0.7],
              visit: true, reasons: ["trigger", "opportunistic"] };
  assert.equal(ruleSentence(e, "en"), "C1 ≥ θ_U (0.70) → visit; C2 ≥ θ_L (0.55) → replaced too");
  assert.equal(ruleSentence(e, "ko"), "C1 ≥ θ_U (0.70) → 방문; C2 ≥ θ_L (0.55) → 함께 교체");
});

test("rule sentence without a visit names the highest level against its θ_U", () => {
  const e = { levels: [0.31, 0.52], failed: [false, false], theta_L: [0.4, 0.4], theta_U: [0.6, 0.6],
              visit: false, reasons: [null, null] };
  assert.equal(ruleSentence(e, "en"), "every level below θ_U (C2: 0.52 < 0.60) → no visit");
});

test("rule sentence for failed and capped components", () => {
  const e = { levels: [1, 0.66, 0.2], failed: [true, false, false], theta_L: [0.5, 0.5, 0.5],
              theta_U: [0.8, 0.8, 0.8], visit: true, reasons: ["failed", "capped", null] };
  assert.equal(ruleSentence(e, "en"), "C1 failed → visit; C2 ≥ θ_L (0.50) → kept: replacement cap");
});

test("tree sentence names the matching box in words", () => {
  const c = { replace: true, box: { own: [0.62, null], others_max: [null, 0.4], others_failed: [0.5, 1.5] },
              features: { own: 0.7, own_failed: 0, others_max: 0.3, others_failed: 1 } };
  assert.equal(treeSentence(c, 0, "en"), "C1: own level > 0.62, highest other level ≤ 0.40, failed others = 1 → replace");
  const peak = { replace: true, box: { peak: [0.5, null], to_switch: [null, 2.5] }, features: { peak: 1, to_switch: 2 } };
  assert.equal(treeSentence(peak, 1, "en"), "C2: peak, intervals to the switch ≤ 2 → replace");
  assert.equal(treeSentence({ replace: false, box: null, features: { own: 0.2, own_failed: 0 } }, 1, "en"),
               "C2: no replace region matches → keep");
  assert.equal(treeSentence({ replace: true, box: null, features: { own: 1, own_failed: 1 } }, 0, "en"),
               "C1: failed → replace");
  assert.equal(treeSentence({ replace: false, box: { own: [0.5, null] }, features: { own: 0.6, own_failed: 0 } }, 2, "en"),
               "C3: own level > 0.50 → kept: replacement cap");
});

test("Q rows: extra expected cost of each action against the chosen one, split per objective", () => {
  const e = { type: "q", chosen: 2, units: "cost",
              actions: [{ a: 2, vec: [0, 1], cost: 10.5 }, { a: 0, vec: [0, 0], cost: 12 }, { a: 3, vec: [1, 1], cost: 15.25 }],
              per_objective: { downtime: [4, 7, 2], replacement_cost: [6.5, 5, 13.25] } };
  assert.deepEqual(qRows(e, "en"), [
    { a: 2, label: "Replace C2", cost: 10.5, extra: 0, chosen: true, parts: { downtime: 0, replacement_cost: 0 } },
    { a: 0, label: "Do nothing", cost: 12, extra: 1.5, chosen: false, parts: { downtime: 3, replacement_cost: -1.5 } },
    { a: 3, label: "Replace C1+C2", cost: 15.25, extra: 4.75, chosen: false, parts: { downtime: -2, replacement_cost: 6.75 } },
  ]);
  delete e.per_objective;
  assert.equal(qRows(e, "en")[1].parts, null);
});

test("explainLane falls back when the picked tab no longer exists", () => {
  const lanes = [{ kind: "dp" }, { kind: "rule" }, { kind: "dqn" }, { kind: "dqn" }];
  assert.equal(explainLane(3, lanes, null), 3);
  assert.equal(explainLane(null, lanes, null), 2);          // first learned line
  assert.equal(explainLane(null, lanes, 1), 1);             // the focused line
  const fewer = lanes.slice(0, 2);                          // methods removed while tab 4 was picked
  assert.equal(explainLane(3, fewer, null), 0);
  assert.equal(explainLane(3, fewer, 3), 0);                // a stale focus too
});
