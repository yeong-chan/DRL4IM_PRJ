import test from "node:test";
import assert from "node:assert/strict";
import { DECISION, costsUpTo, levelsAt } from "../js/player.js";

// E23: one lane, K = 1, tau = 10. Interval 0 replaces the component and stops the line for 4 units;
// shocks at 2 (during the stop) and 6 (after it). The line meets only the second one.
const ep = {
  scenario: { name: "toy_rt4", K: 1, tau: 10, n_steps: 1, H: 10, c_I: 5, c_R: [40], process: "cpp" },
  lanes: [{ key: "x", label: "x", kind: "rule", meta: {} }],
  steps: [
    { j: 0, path: { t: [2, 6], cum: [[0.1], [0.3]], shock: [0, 0] },
      lanes: [{ level: [0.8], failed: [false], action: 1, replace: [1], post: [0], ran: true, stop: 4, t_fail: null,
                end: [0.2], cost: { I: 5, D: 20, R: 40 }, failure: 0, n_rep: 1, explain: null }] },
  ],
  totals: [{ cost_rate: 6.5, tc_I: 5, tc_D: 20, tc_R: 40, n_system_failures: 0, n_replacements: 1, downtime_raw: 4 }],
};
const at = (s) => DECISION + (1 - DECISION) * (s / 10);

test("a stopped line stands still, then meets only the shocks after its stop", () => {
  assert.deepEqual(levelsAt(ep, 0, at(3)).levels, [0]);                       // the shock at 2 hits a stopped line
  assert.ok(Math.abs(levelsAt(ep, 0, at(5)).levels[0]) < 1e-12);
  assert.ok(Math.abs(levelsAt(ep, 0, at(7)).levels[0] - 0.2) < 1e-12);        // = end
});

test("the line shows the stop as its own state, not as down", () => {
  const during = levelsAt(ep, 0, at(3));
  assert.equal(during.stopped, true);
  assert.equal(during.down, false);
  assert.equal(levelsAt(ep, 0, at(5)).stopped, false);
});

test("the stop counts as downtime, in the first hours of the interval", () => {
  const mid = costsUpTo(ep, 0, at(2));
  assert.ok(Math.abs(mid.downtimeH - 2) < 1e-9 && Math.abs(mid.D - 10) < 1e-9);
  const after = costsUpTo(ep, 0, at(6));
  assert.ok(Math.abs(after.downtimeH - 4) < 1e-9 && Math.abs(after.D - 20) < 1e-9);
  const c = costsUpTo(ep, 0, 1);
  assert.equal(c.downtimeH, 4);
  assert.equal(c.D, 20);
});
