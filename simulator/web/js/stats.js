// Batch statistics computed in the page (the server sends the episode rows as they finish).

/** numpy.percentile with linear interpolation; xs sorted ascending. */
export function percentile(xs, q) {
  if (!xs.length) return NaN;
  const h = (xs.length - 1) * q / 100;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, xs.length - 1);
  return xs[lo] + (h - lo) * (xs[hi] - xs[lo]);
}

/** Five-number box (whiskers at P5 and P95) plus P99 and the mean of the worst 5% (engine.summarize_costs). */
export function boxStats(values) {
  const xs = [...values].sort((a, b) => a - b);
  const k = Math.max(1, Math.ceil(0.05 * xs.length));
  const tail = xs.slice(-k);
  return {
    n: xs.length, min: xs[0], max: xs[xs.length - 1], mean: xs.reduce((s, x) => s + x, 0) / xs.length,
    p5: percentile(xs, 5), q1: percentile(xs, 25), median: percentile(xs, 50), q3: percentile(xs, 75),
    p95: percentile(xs, 95), p99: percentile(xs, 99), cvar5: tail.reduce((s, x) => s + x, 0) / tail.length,
  };
}

/** Mean after each episode, with its 95% half-width 1.96 * SD / sqrt(i) (sample SD; 0 for one episode). */
export function runningStats(values) {
  const mean = [];
  const ci95 = [];
  let m = 0;
  let m2 = 0;
  values.forEach((x, i) => {                 // Welford
    const n = i + 1;
    const d = x - m;
    m += d / n;
    m2 += d * (x - m);
    mean.push(m);
    ci95.push(n > 1 ? 1.96 * Math.sqrt(m2 / (n - 1)) / Math.sqrt(n) : 0);
  });
  return { mean, ci95 };
}

/** Points no other point beats on both x and y (both minimised), sorted by x. */
export function paretoFront(points) {
  const xs = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  const out = [];
  let best = Infinity;
  for (const p of xs) {
    if (p.y < best) {
      out.push(p);
      best = p.y;
    }
  }
  return out;
}

/** Gap of x to the reference on the episodes both have (matched by seed), as engine.paired_gap computes it:
    mean difference in % of the reference mean, its 95% half-width, and equivalence at +-0.5 % and +-1 %. */
export function pairedGap(rows, refRows) {
  const ref = new Map(refRows.map((r) => [r.seed, r.cost_rate]));
  const d = [];
  let base = 0;
  for (const r of rows) {
    if (!ref.has(r.seed)) continue;
    d.push(r.cost_rate - ref.get(r.seed));
    base += ref.get(r.seed);
  }
  const n = d.length;
  if (!n) return null;
  base /= n;
  const mean = d.reduce((s, x) => s + x, 0) / n;
  const sd = n > 1 ? Math.sqrt(d.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1)) : 0;
  const gap_pct = (100 * mean) / base;
  const ci95_pct = (100 * 1.96 * sd) / Math.sqrt(n) / base;
  return { n, gap: mean, gap_pct, ci95_pct, within_0_5: Math.abs(gap_pct) + ci95_pct <= 0.5, within_1: Math.abs(gap_pct) + ci95_pct <= 1 };
}

/** Value axis that always holds zero: about four round steps (1, 2, 2.5 or 5 x 10^k) over the data plus 6 % room
 *  on the side(s) away from zero, with both ends on a step. A flat range gives -1..1. */
export function niceAxis(lo, hi) {
  const a0 = Math.min(lo, 0);
  const b0 = Math.max(hi, 0);
  if (!(b0 > a0)) return { min: -1, max: 1, interval: 1 };
  const pad = 0.06 * (b0 - a0);
  const a = a0 < 0 ? a0 - pad : 0;
  const b = b0 > 0 ? b0 + pad : 0;
  const raw = (b - a) / 4;
  const m = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * m).find((x) => x >= raw * (1 - 1e-12));
  const at = (k) => Number((k * step).toPrecision(12)) + 0;     // + 0 turns -0 into 0
  return { min: at(Math.floor(a / step)), max: at(Math.ceil(b / step)), interval: Number(step.toPrecision(12)) };
}

/** Lines whose current values chain within tol of each other share one label: [{lanes (ascending), y (mean)}],
 *  lowest y first. null values (hidden lines) are skipped. */
export function labelGroups(values, tol) {
  const pts = values.map((v, i) => ({ i, v })).filter((p) => p.v != null && Number.isFinite(p.v))
    .sort((p, q) => p.v - q.v || p.i - q.i);
  const groups = [];
  let cur = null;
  for (const p of pts) {
    if (cur && p.v - cur.last <= tol) cur.members.push(p);
    else groups.push((cur = { members: [p] }));
    cur.last = p.v;
  }
  return groups.map((g) => ({
    lanes: g.members.map((p) => p.i).sort((x, y) => x - y),
    y: g.members.reduce((s, p) => s + p.v, 0) / g.members.length,
  }));
}
