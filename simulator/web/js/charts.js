// ECharts option builders and the one component that hosts a chart. Each chart is created once and updated
// with setOption(..., {lazyUpdate: true}); colours come from the CSS tokens of the current theme.
import * as echarts from "echarts";
import { useEffect, useRef } from "preact/hooks";
import { html } from "./html.js";
import { t } from "./i18n.js";
import { costsUpTo, DECISION } from "./player.js";
import { actionLabel } from "./explain.js";
import { scenarioLabel } from "./labels.js";
import { boxStats, labelGroups, niceAxis, paretoFront, runningStats } from "./stats.js";

// ------------------------------------------------------------------------------------------- tokens, formats
const tokenCache = new Map();
/** Colours and fonts of the current theme, read from the CSS custom properties. */
export function tokens() {
  const root = document.documentElement;
  const key = `${root.dataset.theme}|${root.lang}`;
  if (tokenCache.has(key)) return tokenCache.get(key);
  const cs = getComputedStyle(root);
  const v = (n) => cs.getPropertyValue(n).trim();
  const tk = {
    text: v("--text"), text2: v("--text-2"), text3: v("--text-3"), grid: v("--grid"), axis: v("--axis"),
    panel: v("--panel"), panel2: v("--panel-2"), panel3: v("--panel-3"), border: v("--border-strong"),
    lanes: [1, 2, 3, 4, 5, 6].map((i) => v(`--lane-${i}`)),
    costI: v("--cost-I"), costD: v("--cost-D"), costR: v("--cost-R"), ok: v("--ok"), fail: v("--fail"),
    fontUi: v("--font-ui"), fontMono: v("--font-mono"), dark: root.dataset.theme !== "light",
  };
  tokenCache.set(key, tk);
  return tk;
}
export const laneColor = (tk, i) => tk.lanes[i % tk.lanes.length];

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = (d) => new Intl.NumberFormat("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "—" : nf(d).format(x));
export const fmtPct = (x, d = 2) => (x == null || Number.isNaN(x) ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : "±"}${nf(d).format(Math.abs(x))} %`);
/** Axis ticks: in full under 10,000, compact on an axis that reaches it. */
export function fmtTick(v, top) {
  if (v === 0) return "0";
  if (top >= 1e6) return `${+(v / 1e6).toFixed(2)}M`;
  if (top >= 1e4) return `${+(v / 1e3).toFixed(1)}K`;
  return nf(Number.isInteger(v) ? 0 : 2).format(v);
}
function niceCeil(x) {
  if (!(x > 0)) return 1;
  const m = 10 ** Math.floor(Math.log10(x));
  for (const f of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (f * m >= x) return f * m;
  return 10 * m;
}
const clip = (s, n = 26) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
export const laneName = (lane, i) => `${i + 1}  ${lane.label}`;

function axisStyle(tk, top, extra = {}) {
  return {
    axisLine: { show: false }, axisTick: { show: false },
    splitLine: { show: true, lineStyle: { color: tk.grid, width: 1, type: "solid" } },
    axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13, formatter: (v) => fmtTick(v, top), hideOverlap: true },
    ...extra,
  };
}
let measureCtx = null;
/** Widest of these strings in the UI font at 14 px (canvas measure; the fallback font if Inter is still loading). */
function textWidth(tk, strs) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  measureCtx.font = `14px ${tk.fontUi}`;
  return Math.ceil(Math.max(0, ...strs.map((x) => measureCtx.measureText(x).width)));
}
/** Category axis whose labels carry the lane swatch: {s0|} 1 Optimum (DP). Every text part gets the width of the
 *  widest one, so the right-aligned labels all start at the same x and the swatches line up on the left. */
function laneAxis(tk, names, extra = {}) {
  const width = textWidth(tk, names.map((x) => clip(x, 24))) + 2;
  const rich = { n: { color: tk.text2, fontSize: 14, fontFamily: tk.fontUi, padding: [0, 0, 0, 6], width, align: "left" } };
  names.forEach((_, i) => { rich[`s${i}`] = { width: 10, height: 10, borderRadius: 3, backgroundColor: laneColor(tk, i), align: "left" }; });
  return {
    type: "category", inverse: true, data: names.map((n, i) => ({ value: String(i), label: n })),
    axisLine: { show: false }, axisTick: { show: false },
    axisLabel: { formatter: (v) => `{s${v}|}{n|${clip(names[+v], 24)}}`, rich, margin: 12, interval: 0 },
    ...extra,
  };
}
function tooltipBase(tk) {
  return {
    backgroundColor: tk.panel, borderColor: tk.border, borderWidth: 1, padding: [8, 10],
    textStyle: { color: tk.text, fontFamily: tk.fontUi, fontSize: 14 }, appendTo: "body",
    extraCssText: `border-radius:10px;box-shadow:0 10px 28px rgba(0,0,0,${tk.dark ? 0.45 : 0.14});`,
  };
}
/** Tooltip body: value first (strong), then the name, keyed with a short stroke of the series colour. */
export function tipHtml(head, rows) {
  const r = rows.map((x) => `<div class="tt-row"><span class="tt-key${x.shape ? ` is-${x.shape}` : ""}" style="background:${x.color}"></span>`
    + `<b class="mono">${esc(x.value)}</b><span>${esc(x.name)}</span></div>`).join("");
  return `${head ? `<div class="tt-head">${esc(head)}</div>` : ""}${r}`;
}

// ------------------------------------------------------------------------------------------- the host component
/** Hosts one ECharts instance: created on mount, resized with its box, updated with every new option. */
export function Chart({ option, onInit, label, cls = "chart-host" }) {
  const el = useRef(null);
  const inst = useRef(null);
  useEffect(() => {
    const c = echarts.init(el.current, null, { renderer: "canvas" });
    inst.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current);
    if (onInit) onInit(c);
    return () => {
      ro.disconnect();
      c.dispose();
      inst.current = null;
    };
  }, []);
  useEffect(() => {
    if (inst.current && option) inst.current.setOption(option, { replaceMerge: ["series"], lazyUpdate: true });
  }, [option]);
  return html`<div class=${cls} ref=${el} role="img" aria-label=${label} />`;
}

/** A legend in HTML (wraps, reads with the page font). keys: line | rect | dot | diamond | hollow | tri | square | band.
 *  With onToggle the items are buttons that hide or show their series (item.off: hidden). */
export function Legend({ items, cls = "", onToggle, hint }) {
  const key = (x) => html`<span class=${`legend-key is-${x.key}`} style=${{ "--c": x.color }} />`;
  return html`<div class=${`legend ${cls}`}>${items.map((x, i) => (onToggle
    ? html`<button class=${`legend-item is-toggle ${x.off ? "is-off" : ""}`} aria-pressed=${!x.off} title=${hint}
        onClick=${() => onToggle(i)}>${key(x)}<span class="legend-text">${x.text}</span></button>`
    : html`<span class="legend-item">${key(x)}${x.text}</span>`))}</div>`;
}

// ------------------------------------------------------------------------------------------- live episode
const cumCache = new WeakMap();
/** Cumulative cost of every line at each whole interval j = 0..n (exactly what costsUpTo gives at t = j). */
export function cumulative(ep) {
  if (cumCache.has(ep)) return cumCache.get(ep);
  const n = ep.steps.length;
  const cum = ep.lanes.map((_, i) => {
    const out = [0];
    let acc = 0;
    for (let j = 0; j < n; j++) {
      const c = ep.steps[j].lanes[i].cost;
      acc += c.I + c.D + c.R;
      out.push(acc);
    }
    return out;
  });
  const top = Math.max(...cum.map((c) => c[n]));
  const res = { cum, top };
  cumCache.set(ep, res);
  return res;
}

/** Cumulative cost of every line up to now. view "gap" draws each line minus line 1 (line 1 is the flat zero),
 *  so lines that pay almost the same stop sitting on top of each other; "total" draws the plain totals. hidden: lane
 *  indices left out (the axis then fits the rest). Lines that end up together share one label with their numbers. */
export function liveCostOption(ep, now, lang, view = "gap", hidden = []) {
  const tk = tokens();
  const n = ep.steps.length;
  const { cum } = cumulative(ep);
  const gap = view === "gap";
  const off = new Set(hidden);
  const shown = ep.lanes.map((_, i) => i).filter((i) => !off.has(i));
  const val = (i, k) => (gap ? cum[i][k] - cum[0][k] : cum[i][k]);
  const ref = gap ? costsUpTo(ep, 0, now).total : 0;
  const cur = ep.lanes.map((_, i) => (off.has(i) ? null : costsUpTo(ep, i, now).total - ref));
  let lo = 0;
  let hi = 0;
  for (const i of shown) for (let k = 0; k <= n; k++) {
    const v = val(i, k);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const y = niceAxis(lo, hi);
  const span = y.max - y.min;
  const signed = (v, d) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${d == null ? fmtTick(Math.abs(v), span) : fmt(Math.abs(v), d)}`;
  const j = Math.min(n, Math.floor(now));
  const series = [];
  for (const i of shown) {
    const data = [];
    for (let k = 0; k <= j; k++) data.push([k, val(i, k)]);
    if (now > j) data.push([now, cur[i]]);
    series.push({
      type: "line", id: `l${i}`, name: `${i + 1}  ${ep.lanes[i].label}`, data, showSymbol: false, animation: false, z: 3 + i,
      lineStyle: { width: 2, color: laneColor(tk, i), cap: "round", join: "round" }, itemStyle: { color: laneColor(tk, i) },
      emphasis: { disabled: true },
    });
    series.push({
      type: "scatter", id: `d${i}`, data: [[now, cur[i]]], symbolSize: 9, animation: false, silent: true, z: 10 + i,
      tooltip: { show: false }, itemStyle: { color: laneColor(tk, i), borderColor: tk.panel, borderWidth: 2 },
    });
  }
  // One label per bunch of lines that end up together (within 4 % of the axis), right of the dots (left near the end
  // of the episode); labels that would still overlap on a short chart are pushed apart vertically.
  const left = now > 0.82 * n;
  series.push({
    type: "scatter", id: "labels", silent: true, animation: false, z: 20, symbolSize: 0, tooltip: { show: false },
    data: labelGroups(cur, 0.04 * span).map((g) => ({ value: [now, g.y], name: g.lanes.map((i) => i + 1).join(" ") })),
    labelLayout: { moveOverlap: "shiftY" },
    label: { show: true, position: left ? "left" : "right", distance: 10, formatter: (p) => p.name, color: tk.text2,
             fontFamily: tk.fontMono, fontSize: 12.5, backgroundColor: tk.panel, borderColor: tk.border, borderWidth: 1,
             borderRadius: 5, padding: [2, 5] },
  });
  series.push({
    type: "line", id: "now", data: [], silent: true, z: 1,
    markLine: { z: 2, symbol: "none", silent: true, animation: false, label: { show: false },  // markLine z defaults to 5: over the lines
                lineStyle: { color: tk.text3, width: 1, type: "solid" }, data: [{ xAxis: now }] },
  });
  if (gap) series.push({
    type: "line", id: "zero", data: [], silent: true, z: 2,
    markLine: { z: 2, symbol: "none", silent: true, animation: false, label: { show: false },
                lineStyle: { color: tk.axis, width: 1, type: "solid" }, data: [{ yAxis: 0 }] },
  });
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 18, top: 10, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: 0, max: n, interval: n / 5, ...axisStyle(tk, n, { splitLine: { show: false } }) },
    yAxis: { type: "value", ...y, ...axisStyle(tk, span),
             axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13, hideOverlap: true,
                          formatter: (v) => (gap ? signed(v) : fmtTick(v, span)) } },
    tooltip: {
      ...tooltipBase(tk), trigger: "axis", axisPointer: { type: "line", lineStyle: { color: tk.axis, width: 1 } },
      formatter: (ps) => {
        const lines = ps.filter((p) => p.seriesType === "line" && p.value);
        if (!lines.length) return "";
        const x = lines[0].value[0];
        const head = t(lang, "chart.interval", { j: fmt(x, Number.isInteger(x) ? 0 : 1) })
          + (gap ? ` · ${t(lang, "cost.gapHead")}` : "");
        return tipHtml(head, lines.map((p) => ({
          color: p.color, name: p.seriesName,
          value: !gap ? fmt(p.value[1], 1) : p.seriesId === "l0" ? t(lang, "kpi.ref") : signed(p.value[1], 1),
        })));
      },
    },
    series,
  };
}

export function breakdownOption(ep, now, lang) {
  const tk = tokens();
  const { top } = cumulative(ep);
  const max = niceCeil(top * 1.02);
  const names = ep.lanes.map((l) => l.label);
  const parts = ep.lanes.map((_, i) => costsUpTo(ep, i, now));
  const keys = [["I", tk.costI], ["D", tk.costD], ["R", tk.costR]];
  const lastOn = parts.map((p) => (p.R > 0 ? "R" : p.D > 0 ? "D" : "I"));
  const series = keys.map(([k, color]) => ({
    type: "bar", name: t(lang, `chart.${k}`), stack: "cost", barMaxWidth: 20, animation: false,
    itemStyle: { color, borderColor: tk.panel, borderWidth: 1 },
    emphasis: { focus: "none", itemStyle: { color } },
    data: parts.map((p, i) => ({ value: p[k], itemStyle: { borderRadius: lastOn[i] === k ? [0, 4, 4, 0] : 0 } })),
    label: k === "R" ? { show: true, position: "right", distance: 8, color: tk.text, fontFamily: tk.fontMono, fontSize: 14,
                         formatter: (p) => fmt(parts[p.dataIndex].total, 0) } : { show: false },
  }));
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 4, right: 58, top: 4, bottom: 4, containLabel: true },
    xAxis: { type: "value", min: 0, max, splitNumber: 4, ...axisStyle(tk, max) },
    yAxis: laneAxis(tk, names.map((x, i) => `${i + 1}  ${x}`)),
    tooltip: {
      ...tooltipBase(tk), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: tk.dark ? "rgba(255,255,255,0.04)" : "rgba(0,0,0,0.04)" } },
      formatter: (ps) => {
        const i = ps[0].dataIndex;
        const p = parts[i];
        return tipHtml(`${i + 1}  ${names[i]}`, [
          ...keys.map(([k, color]) => ({ color, shape: "rect", value: fmt(p[k], 1), name: t(lang, `chart.${k}`) })),
          { color: "transparent", value: fmt(p.total, 1), name: t(lang, "chart.total") },
        ]);
      },
    },
    series,
  };
}

/** Down spans of one line: [x0, x1] in timeline units (decision phase first, as the floor plays it). */
function downSpans(ep, i) {
  const tau = ep.scenario.tau;
  const out = [];
  ep.steps.forEach((st, j) => {
    const L = st.lanes[i];
    const tf = L.t_fail != null ? L.t_fail : !L.ran ? 0 : null;
    if (tf == null) return;
    out.push({ j, x0: j + DECISION + (1 - DECISION) * (tf / tau), x1: j + 1, hours: tau - tf, D: L.cost.D });
  });
  return out;
}

function peakRuns(info, n) {
  const cal = info.calendar || [];
  if (!cal.length || !cal.some((m) => m > 1)) return [];
  const runs = [];
  for (let j = 0; j < n; j++) {
    if (!(cal[j % cal.length] > 1)) continue;
    const last = runs[runs.length - 1];
    if (last && last[1] === j) last[1] = j + 1;
    else runs.push([j, j + 1]);
  }
  return runs;
}

export function timelineOption(ep, now, lang) {
  const tk = tokens();
  const n = ep.steps.length;
  // On short screens the rows are too low for names: the lane number (as on the floor and in the KPIs) is enough.
  const compact = window.innerHeight < 960;
  const names = ep.lanes.map((l, i) => (compact ? `${i + 1}` : `${i + 1}  ${l.label}`));
  const past = (x) => (x <= now ? 1 : 0.32);
  const down = [];
  ep.lanes.forEach((_, i) => downSpans(ep, i).forEach((d) => down.push({ value: [i, d.x0, d.x1], d, lane: i })));
  const reps = [];
  ep.steps.forEach((st, j) => st.lanes.forEach((L, i) => {
    if (!L.replace.some(Boolean)) return;
    const x = j + DECISION / 2;
    // Component numbers only on the latest replacements before the cursor: the rest are in the tooltip.
    reps.push({
      value: [x, String(i)], j, lane: i, vec: L.replace, R: L.cost.R,
      itemStyle: { color: laneColor(tk, i), opacity: past(x) },
      label: { show: x <= now && now - x < 6 },
    });
  }));
  const peak = peakRuns(ep.scenario, n);
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 14, top: 4, bottom: 4, containLabel: true },
    xAxis: { type: "value", min: 0, max: n, interval: 10, ...axisStyle(tk, n, { splitLine: { show: false } }) },
    yAxis: laneAxis(tk, names, { splitLine: { show: true, interval: 0, lineStyle: { color: tk.grid, width: 1 } } }),
    tooltip: {
      ...tooltipBase(tk), trigger: "item",
      formatter: (p) => {
        const d = p.data;
        if (d.d) return tipHtml(`${names[d.lane]}`, [{ color: tk.fail, shape: "rect", value: `${fmt(d.d.hours, 1)} h`,
          name: t(lang, "timeline.downTip", { j: d.d.j, D: fmt(d.d.D, 0) }) }]);
        return tipHtml(`${names[d.lane]}`, [{ color: laneColor(tk, d.lane), shape: "tri", value: actionLabel(d.vec, lang),
          name: t(lang, "timeline.repTip", { j: d.j, R: fmt(d.R, 0) }) }]);
      },
    },
    series: [
      {
        type: "line", data: [], silent: true, z: 1,
        markArea: { silent: true, itemStyle: { color: tk.dark ? "rgba(155,166,178,0.16)" : "rgba(87,96,106,0.12)" },
                    data: peak.map(([a, b]) => [{ xAxis: a }, { xAxis: b }]) },
        markLine: { symbol: "none", silent: true, animation: false, label: { show: false },
                    lineStyle: { color: tk.text, width: 1.5, type: "solid" }, data: [{ xAxis: now }] },
      },
      {
        type: "custom", data: down, z: 3, encode: { x: [1, 2], y: 0 },
        renderItem: (params, api) => {
          const lane = api.value(0);
          const a = api.coord([api.value(1), lane]);
          const b = api.coord([api.value(2), lane]);
          const h = Math.min(10, api.size([0, 1])[1] * 0.42);
          return { type: "rect", shape: { x: a[0], y: a[1] - h / 2, width: Math.max(2, b[0] - a[0]), height: h, r: 2 },
                   style: { fill: tk.fail, opacity: past(api.value(1)) } };
        },
      },
      {
        type: "scatter", data: reps, symbol: "triangle", symbolSize: 10, z: 4,
        itemStyle: { borderColor: tk.panel, borderWidth: 1.5 },
        label: { show: false, position: "right", distance: 3, color: tk.text, fontFamily: tk.fontMono, fontSize: 13,
                 formatter: (p) => p.data.vec.map((v, k) => (v ? k + 1 : null)).filter(Boolean).join("+") },
        labelLayout: { hideOverlap: true },
      },
    ],
  };
}

// ------------------------------------------------------------------------------------------- batch
/** What the batch charts read: per method its labels, costs in arrival order and running statistics. */
export function batchModel(batch, labelOf, refs) {
  const ms = batch.keys.map((key, i) => {
    const rows = batch.rows[key] || [];
    const costs = rows.map((r) => r.cost_rate);
    return { key, i, label: labelOf(key), rows, costs, run: runningStats(costs), box: costs.length ? boxStats(costs) : null,
             ref: refs?.[key] || null };
  });
  return ms;
}

export function convergenceOption(ms, n, lang) {
  const tk = tokens();
  const series = [];
  let lo = Infinity;
  let hi = -Infinity;
  ms.forEach((m) => {
    const c = laneColor(tk, m.i);
    const from = Math.min(9, Math.max(0, m.run.mean.length - 1));
    m.run.mean.forEach((v, k) => {
      if (k < from) return;
      lo = Math.min(lo, v - m.run.ci95[k]);
      hi = Math.max(hi, v + m.run.ci95[k]);
    });
    series.push({   // the 95 % band as one polygon: upper edge forward, lower edge back
      type: "custom", silent: true, clip: true, z: 2, tooltip: { show: false }, data: [[1, m.run.mean[0] ?? 0]],
      renderItem: (params, api) => {
        const up = m.run.mean.map((v, k) => api.coord([k + 1, v + m.run.ci95[k]]));
        const lo = m.run.mean.map((v, k) => api.coord([k + 1, v - m.run.ci95[k]])).reverse();
        return { type: "polygon", shape: { points: up.concat(lo) }, style: { fill: c, opacity: 0.14 } };
      },
    });
    series.push({ type: "line", name: m.label, data: m.run.mean.map((v, k) => [k + 1, v]), symbol: "none",
                  lineStyle: { width: 2, color: c }, itemStyle: { color: c }, z: 5 });
    if (m.ref?.saved != null) {
      lo = Math.min(lo, m.ref.saved);
      hi = Math.max(hi, m.ref.saved);
    }
    if (m.ref?.report != null) {
      lo = Math.min(lo, m.ref.report);
      hi = Math.max(hi, m.ref.report);
    }
  });
  const refs = ms.flatMap((m) => [
    m.ref?.saved != null && { value: [n, m.ref.saved], m, what: "saved", symbol: "diamond", symbolSize: 12,
                               itemStyle: { color: laneColor(tk, m.i), borderColor: tk.panel, borderWidth: 2 } },
    m.ref?.report != null && { value: [n, m.ref.report], m, what: "report", symbol: "diamond", symbolSize: 12,
                                itemStyle: { color: tk.panel, borderColor: laneColor(tk, m.i), borderWidth: 2 } },
  ].filter(Boolean));
  series.push({ type: "scatter", data: refs, z: 8, clip: false, tooltip: { show: true } });
  const pad = Number.isFinite(lo) ? Math.max((hi - lo) * 0.08, 0.01) : 1;
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 22, top: 10, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: 1, max: n, ...axisStyle(tk, n, { splitLine: { show: false } }) },
    yAxis: { type: "value", min: Number.isFinite(lo) ? +(lo - pad).toFixed(3) : 0, max: Number.isFinite(hi) ? +(hi + pad).toFixed(3) : 1,
             splitNumber: 4, ...axisStyle(tk, 1, { axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13, formatter: (v) => fmt(v, 2),
                                                               showMinLabel: false, showMaxLabel: false } }) },
    tooltip: {
      ...tooltipBase(tk), trigger: "axis", axisPointer: { type: "line", lineStyle: { color: tk.axis, width: 1 } },
      formatter: (ps) => {
        const lines = ps.filter((p) => p.seriesType === "line");
        if (!lines.length) return "";
        const k = lines[0].value[0];
        return tipHtml(t(lang, "batch.after", { k }), lines.map((p) => {
          const m = ms[(p.seriesIndex - 1) / 2];
          const ci = m ? m.run.ci95[k - 1] : null;
          return { color: p.color, value: `${fmt(p.value[1])} ± ${fmt(ci)}`, name: p.seriesName };
        }));
      },
    },
    series,
  };
}

export function gapOption(ms, gaps, refKey, lang) {
  const tk = tokens();
  const names = ms.map((m) => `${m.i + 1}  ${m.label}`);
  // Zoom on the methods within 10 % of the reference (the equivalence question); farther ones sit at the edge.
  const have = ms.filter((m) => gaps[m.key] && m.key !== refKey);
  const near = have.filter((m) => Math.abs(gaps[m.key].gap_pct) <= 10);
  let ext = 1.2;
  (near.length ? near : have).forEach((m) => { const g = gaps[m.key]; ext = Math.max(ext, Math.abs(g.gap_pct) + g.ci95_pct); });
  ext = niceCeil(ext * 1.15);
  const inside = [];
  const outside = [];
  ms.forEach((m, row) => {
    const g = gaps[m.key];
    if (!g) return;
    const item = { g, m, row, isRef: m.key === refKey };
    (Math.abs(g.gap_pct) > ext ? outside : inside).push(item);
  });
  const band = (q, alpha) => [{ xAxis: -q, itemStyle: { color: tk.dark ? `rgba(155,166,178,${alpha})` : `rgba(87,96,106,${alpha * 0.8})` } }, { xAxis: q }];
  const clampX = (x) => Math.max(-ext, Math.min(ext, x));
  const tip = (d) => {
    if (d.isRef) return tipHtml(names[d.row], [{ color: laneColor(tk, d.m.i), value: "0", name: t(lang, "batch.reference") }]);
    return tipHtml(names[d.row], [{ color: laneColor(tk, d.m.i), value: `${fmtPct(d.g.gap_pct)} ± ${fmt(d.g.ci95_pct, 2)} %`,
      name: d.g.within_0_5 ? t(lang, "batch.within", { q: "0.5" }) : d.g.within_1 ? t(lang, "batch.within", { q: "1" }) : t(lang, "batch.notWithin") }]);
  };
  const mono = `13px ${tk.fontMono}`;
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 22, top: 10, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: -ext, max: ext, splitNumber: 4,
             ...axisStyle(tk, 1, { splitLine: { show: false }, axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13,
                                                                            formatter: (v) => `${+v.toFixed(2)} %`, showMinLabel: false, showMaxLabel: false } }) },
    yAxis: laneAxis(tk, names),
    tooltip: { ...tooltipBase(tk), trigger: "item", formatter: (p) => (p.data?.g ? tip(p.data) : "") },
    series: [
      { type: "line", data: [], silent: true, z: 1,
        markArea: { silent: true, data: [band(1, 0.08), band(0.5, 0.12)] },
        markLine: { symbol: "none", silent: true, label: { show: false }, lineStyle: { color: tk.axis, width: 1, type: "solid" }, data: [{ xAxis: 0 }] } },
      { type: "custom", z: 3, silent: true, encode: { x: [0, 1], y: 2 },
        data: inside.map((d) => ({ value: [clampX(d.g.gap_pct - d.g.ci95_pct), clampX(d.g.gap_pct + d.g.ci95_pct), String(d.row)], d })),
        renderItem: (params, api) => {
          const d = inside[params.dataIndex];
          const a = api.coord([api.value(0), api.value(2)]);
          const b = api.coord([api.value(1), api.value(2)]);
          const st = { stroke: tk.text2, lineWidth: 2 };
          const label = d.isRef ? t(lang, "batch.reference") : fmtPct(d.g.gap_pct);
          const children = d.isRef ? [] : [
            { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: st },
            { type: "line", shape: { x1: a[0], y1: a[1] - 5, x2: a[0], y2: a[1] + 5 }, style: st },
            { type: "line", shape: { x1: b[0], y1: b[1] - 5, x2: b[0], y2: b[1] + 5 }, style: st },
          ];
          children.push({ type: "text", x: Math.max(a[0], b[0]) + 10, y: b[1],
                          style: { text: label, fill: tk.text2, font: mono, align: "left", verticalAlign: "middle" } });
          return { type: "group", children };
        } },
      { type: "scatter", symbolSize: 11, z: 5,
        data: inside.map((d) => ({ value: [d.g.gap_pct, String(d.row)], ...d,
                                   itemStyle: { color: laneColor(tk, d.m.i), borderColor: tk.panel, borderWidth: 2 } })) },
      { type: "scatter", symbol: "triangle", symbolSize: 13, z: 5,
        data: outside.map((d) => ({ value: [d.g.gap_pct > 0 ? ext : -ext, String(d.row)], ...d, symbolRotate: d.g.gap_pct > 0 ? -90 : 90,
                                    itemStyle: { color: laneColor(tk, d.m.i), borderColor: tk.panel, borderWidth: 1.5 },
                                    label: { position: d.g.gap_pct > 0 ? "left" : "right" } })),
        label: { show: true, distance: 8, color: tk.text2, fontFamily: tk.fontMono, fontSize: 13, formatter: (p) => fmtPct(p.data.g.gap_pct) } },
    ],
  };
}

export function distributionOption(ms, lang) {
  const tk = tokens();
  const names = ms.map((m) => `${m.i + 1}  ${m.label}`);
  let lo = Infinity;
  let hi = -Infinity;
  ms.forEach((m) => { if (m.box) { lo = Math.min(lo, m.box.p5); hi = Math.max(hi, m.box.p99, m.box.cvar5); } });
  const pad = Number.isFinite(lo) ? (hi - lo) * 0.06 : 1;
  const mk = (sym, key) => ms.map((m, row) => (m.box ? { value: [m.box[key], String(row)], m, key, symbol: sym } : { value: [null, String(row)] }));
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 22, top: 10, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: Number.isFinite(lo) ? +(lo - pad).toFixed(2) : 0, max: Number.isFinite(hi) ? +(hi + pad).toFixed(2) : 1,
             splitNumber: 5, ...axisStyle(tk, 1, { axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13, formatter: (v) => fmt(v, 1),
                                                               showMinLabel: false, showMaxLabel: false } }) },
    yAxis: laneAxis(tk, names),
    tooltip: {
      ...tooltipBase(tk), trigger: "item",
      formatter: (p) => {
        const m = p.data.m || ms[p.dataIndex];
        if (!m?.box) return "";
        const b = m.box;
        return tipHtml(`${m.i + 1}  ${m.label}`, [
          ["median", b.median], ["q1", b.q1], ["q3", b.q3], ["p5", b.p5], ["p95", b.p95], ["p99", b.p99], ["cvar5", b.cvar5],
        ].map(([k, v]) => ({ color: k === "p99" || k === "cvar5" ? tk.text2 : laneColor(tk, m.i), value: fmt(v), name: t(lang, `stat.${k}`) })));
      },
    },
    series: [
      { type: "boxplot", boxWidth: [8, 20],
        data: ms.map((m) => (m.box ? { value: [m.box.p5, m.box.q1, m.box.median, m.box.q3, m.box.p95], m,
          itemStyle: { color: `${laneColor(tk, m.i)}33`, borderColor: laneColor(tk, m.i), borderWidth: 2 } } : { value: ["-", "-", "-", "-", "-"] })) },
      { type: "scatter", data: mk("triangle", "p99"), symbol: "triangle", symbolSize: 11, z: 5,
        itemStyle: { color: tk.text2, borderColor: tk.panel, borderWidth: 1.5 } },
      { type: "scatter", data: mk("rect", "cvar5"), symbol: "rect", symbolSize: 9, z: 5,
        itemStyle: { color: tk.text, borderColor: tk.panel, borderWidth: 1.5 } },
    ],
  };
}

export function paretoOption(ms, pareto, lang) {
  const tk = tokens();
  const front = paretoFront((pareto?.rules || []).map((r) => ({ x: r.n_system_failures, y: r.cost_rate, r })));
  const mc = (pareto?.agents || []).map((a) => ({ value: [a.mc_failures, a.mc_cost_rate], a }));
  const pts = ms.filter((m) => m.rows.length).map((m) => {
    const mean = (k) => m.rows.reduce((s, r) => s + r[k], 0) / m.rows.length;
    return { value: [mean("n_system_failures"), mean("cost_rate")], m,
             itemStyle: { color: laneColor(tk, m.i), borderColor: tk.panel, borderWidth: 2 } };
  });
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 44, top: 14, bottom: 26, containLabel: true },
    xAxis: { type: "value", scale: true, name: t(lang, "pareto.x"), nameLocation: "middle", nameGap: 28,
             nameTextStyle: { color: tk.text2, fontSize: 14 }, ...axisStyle(tk, 1, { axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13 } }) },
    yAxis: { type: "value", scale: true, ...axisStyle(tk, 1, { axisLabel: { color: tk.text3, fontFamily: tk.fontMono, fontSize: 13, formatter: (v) => fmt(v, 1) } }) },
    tooltip: {
      ...tooltipBase(tk), trigger: "item",
      formatter: (p) => {
        const d = p.data;
        const v = `${fmt(d.value[1])} · ${fmt(d.value[0], 1)}`;
        if (d.m) return tipHtml(`${d.m.i + 1}  ${d.m.label}`, [{ color: laneColor(tk, d.m.i), value: v, name: t(lang, "pareto.tipBatch") }]);
        if (d.a) return tipHtml(t(lang, "pareto.mcName", { f: d.a.fail_penalty }), [{ color: tk.text2, value: v, name: t(lang, "pareto.tipMc") }]);
        if (d.r) return tipHtml(`${d.r.family} ${d.r.params}`, [{ color: tk.text3, value: v, name: t(lang, "pareto.tipRule") }]);
        return "";
      },
    },
    series: [
      { type: "line", data: front.map((p) => ({ value: [p.x, p.y], r: p.r })), symbol: "circle", symbolSize: 7, z: 2,
        lineStyle: { color: tk.text3, width: 2 }, itemStyle: { color: tk.text3, borderColor: tk.panel, borderWidth: 1.5 } },
      { type: "scatter", data: mc, symbol: "diamond", symbolSize: 12, z: 3,
        itemStyle: { color: tk.panel, borderColor: tk.text2, borderWidth: 2 },
        label: { show: true, position: "right", distance: 6, color: tk.text2, fontFamily: tk.fontMono, fontSize: 13,
                 formatter: (p) => `f=${p.data.a.fail_penalty}` }, labelLayout: { hideOverlap: true } },
      { type: "scatter", data: pts, symbolSize: 12, z: 5 },
    ],
  };
}

export function qbiasOption(items, lang) {
  const tk = tokens();
  const names = items.map((x) => `${x.m.i + 1}  ${x.m.label}`);
  const top = niceCeil(Math.max(1, ...items.flatMap((x) => [x.predicted, x.realised])) * 1.05);
  const bar = (key, color) => ({
    type: "bar", name: t(lang, `qbias.${key}`), barMaxWidth: 16, barGap: "20%",
    itemStyle: { color, borderRadius: [0, 4, 4, 0] },
    data: items.map((x) => x[key]),
    label: { show: true, position: "right", distance: 6, color: tk.text, fontFamily: tk.fontMono, fontSize: 13, formatter: (p) => fmt(p.value, 1) },
  });
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 54, top: 6, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: 0, max: top, splitNumber: 4, ...axisStyle(tk, top) },
    yAxis: laneAxis(tk, names),
    tooltip: { ...tooltipBase(tk), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: "rgba(127,127,127,0.06)" } },
               formatter: (ps) => tipHtml(names[ps[0].dataIndex], ps.map((p) => ({ color: p.color, shape: "rect", value: fmt(p.value, 1), name: p.seriesName }))) },
    series: [bar("predicted", tk.costD), bar("realised", tk.costR)],
  };
}

export function acquisitionOption(rows, lang) {
  const tk = tokens();
  const top = niceCeil(Math.max(...rows.map((r) => r.rule_steps)) * 1.05);
  const bar = (key, name, color) => ({
    type: "bar", name, barMaxWidth: 18, barGap: "20%", itemStyle: { color, borderRadius: [0, 4, 4, 0] },
    data: rows.map((r) => r[key]),
    label: { show: true, position: "right", distance: 6, color: tk.text, fontFamily: tk.fontMono, fontSize: 14, formatter: (p) => fmtTick(p.value, 1e6) },
  });
  return {
    animation: false, textStyle: { fontFamily: tk.fontUi },
    grid: { left: 8, right: 64, top: 6, bottom: 8, containLabel: true },
    xAxis: { type: "value", min: 0, max: top, splitNumber: 4, ...axisStyle(tk, top) },
    yAxis: { type: "category", inverse: true, data: rows.map((r) => scenarioLabel(r.scenario)), axisLine: { show: false }, axisTick: { show: false },
             axisLabel: { color: tk.text2, fontFamily: tk.fontUi, fontSize: 14 } },
    tooltip: { ...tooltipBase(tk), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: "rgba(127,127,127,0.06)" } },
               formatter: (ps) => tipHtml(scenarioLabel(rows[ps[0].dataIndex].scenario), ps.map((p) => ({ color: p.color, shape: "rect", value: fmtTick(p.value, 1e6), name: p.seriesName }))) },
    series: [bar("rule_steps", t(lang, "info.rule"), tk.costD), bar("ddqn_total_steps_one_seed", t(lang, "info.ddqn"), tk.costR)],
  };
}
