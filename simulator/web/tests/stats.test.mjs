import { test } from "node:test";
import assert from "node:assert/strict";
import { boxStats, labelGroups, niceAxis, pairedGap, paretoFront, runningStats } from "../js/stats.js";

const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);

test("box statistics use numpy's linear percentiles and the worst-5% mean", () => {
  const x = Array.from({ length: 20 }, (_, i) => 20 - i);      // unsorted on purpose
  const b = boxStats(x);
  for (const [k, v] of Object.entries({ min: 1, p5: 1.95, q1: 5.75, median: 10.5, q3: 15.25, p95: 19.05, p99: 19.81, max: 20, cvar5: 20, mean: 10.5 }))
    close(b[k], v);
  close(boxStats([3, 1, 2, 10]).cvar5, 10);
});

test("running mean with a 95% interval (sample SD)", () => {
  const r = runningStats([2, 4, 6]);
  assert.deepEqual(r.mean, [2, 3, 4]);
  close(r.ci95[0], 0);
  close(r.ci95[1], 1.96, 1e-12);
  close(r.ci95[2], 1.96 * 2 / Math.sqrt(3), 1e-12);
});

test("Pareto front keeps the points nothing beats on both cost and failures", () => {
  const pts = [{ x: 1, y: 5 }, { x: 2, y: 3 }, { x: 3, y: 4 }, { x: 4, y: 1 }, { x: 2.5, y: 3 }];
  assert.deepEqual(paretoFront(pts), [{ x: 1, y: 5 }, { x: 2, y: 3 }, { x: 4, y: 1 }]);
});

test("paired gap uses only the episodes both methods have finished, matched by seed", () => {
  const x = [{ seed: 1, cost_rate: 10 }, { seed: 2, cost_rate: 12 }];
  const ref = [{ seed: 2, cost_rate: 10 }, { seed: 1, cost_rate: 10 }, { seed: 3, cost_rate: 9 }];
  const g = pairedGap(x, ref);
  assert.equal(g.n, 2);
  close(g.gap_pct, 10);
  close(g.ci95_pct, 1.96 * Math.SQRT2 / Math.SQRT2 / 10 * 100, 1e-9);
  assert.equal(g.within_1, false);
  const same = pairedGap(ref, ref);
  assert.deepEqual([same.gap_pct, same.ci95_pct, same.within_0_5], [0, 0, true]);
  assert.equal(pairedGap(x, [{ seed: 9, cost_rate: 1 }]), null);
});

test("a gap axis has round steps, zero on a tick and a little room past the data", () => {
  assert.deepEqual(niceAxis(-90, 1300), { min: -500, max: 1500, interval: 500 });
  assert.deepEqual(niceAxis(0, 37), { min: 0, max: 40, interval: 10 });
  assert.deepEqual(niceAxis(-12, 0), { min: -15, max: 0, interval: 5 });
  assert.deepEqual(niceAxis(-0.5, 0.9), { min: -1, max: 1, interval: 0.5 });
  assert.deepEqual(niceAxis(-0.03, 0.31), { min: -0.1, max: 0.4, interval: 0.1 });
  assert.deepEqual(niceAxis(0, 0), { min: -1, max: 1, interval: 1 });
});

test("lines that end up together share one label, numbered in line order", () => {
  const g = labelGroups([0, 0, 0.1, 50, null, 49.5], 1);
  assert.deepEqual(g.map((x) => x.lanes), [[0, 1, 2], [3, 5]]);
  close(g[0].y, 0.1 / 3);
  close(g[1].y, 49.75);
  assert.deepEqual(labelGroups([3, null], 1), [{ lanes: [0], y: 3 }]);
  assert.deepEqual(labelGroups([null], 1), []);
});
