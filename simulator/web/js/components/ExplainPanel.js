// Why a line took its action at the current inspection: expected extra cost per action (Q-network, tabular Q, DP),
// level against the thresholds (rules), the matching region (trees), or one sentence (fixed policies).
import { useEffect, useState } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";
import { actionLabel, explainLane, qRows, ruleSentence, treeSentence } from "../explain.js";
import { fmt, Legend, tokens } from "../charts.js";

const OBJ_COLOR = { downtime: "costD", replacement_cost: "costR", system_failure: "costI", n_replacements: "text3" };

export function ExplainPanel({ ep, now, lang, focusLane }) {
  const [pick, setPick] = useState(null);
  useEffect(() => setPick(null), [focusLane, ep]);
  const lane = explainLane(pick, ep.lanes, focusLane);
  const n = ep.steps.length;
  const j = Math.max(0, Math.min(n - 1, Math.floor(now + 1e-9)));
  const L = ep.steps[j].lanes[lane];
  const meta = ep.lanes[lane];
  const ex = L.explain;
  // Forced repair: failed components are replaced even when the policy did not choose them.
  const chosenVec = (ex.actions || []).find((r) => r.a === ex.chosen)?.vec;
  const forced = chosenVec && chosenVec.some((v, k) => !v && L.replace[k]);
  return html`<div class="explain" style=${{ "--lc": `var(--lane-${(lane % 6) + 1})` }}>
    <div class="explain-tabs" role="tablist" aria-label=${t(lang, "explain.pick")}>
      ${ep.lanes.map((l, i) => html`<button role="tab" aria-selected=${i === lane} class=${`explain-tab ${i === lane ? "is-on" : ""}`}
        title=${l.label} onClick=${() => setPick(i)}>
        <span class="lane-swatch" style=${{ background: `var(--lane-${(i % 6) + 1})` }} /><span class="mono">${i + 1}</span></button>`)}
      <span class="explain-lane" title=${meta.label}>${meta.label}</span>
    </div>
    <div class="explain-head">
      <span class="muted">${t(lang, "explain.at", { j })}</span>
      <span class=${`action-chip ${L.replace.some(Boolean) ? "is-replace" : ""}`}>${actionLabel(L.replace, lang)}</span>
      ${forced && html`<span class="muted small explain-forced">${t(lang, "explain.forced", { action: actionLabel(chosenVec, lang) })}</span>`}
    </div>
    <div class="explain-body">${body(ex, ep, meta, lang)}</div>
  </div>`;
}

function body(ex, ep, meta, lang) {
  if (ex.type === "q" || ex.type === "dp") return html`<${QBars} ex=${ex} ep=${ep} meta=${meta} lang=${lang} />`;
  if (ex.type === "rule") return html`<${RuleGauges} ex=${ex} lang=${lang} />`;
  if (ex.type === "tree") {
    const depth = (meta.key.match(/^tree:(\d+):/) || [])[1];
    return html`<p class="explain-note">${t(lang, "explain.tree", { d: depth ?? "?" })}</p>
      <ul class="tree-list">${ex.components.map((c, i) => html`<li class=${c.replace ? "is-replace" : ""}>
        <${Icon} name=${c.replace ? "check" : "x"} size=${15} /><span>${treeSentence(c, i, lang)}</span></li>`)}</ul>`;
  }
  const s = ex.rule === "replace_failed" ? t(lang, "explain.fixedFailed") : t(lang, "explain.fixedConst", { action: actionLabel(ex.replace || [], lang) });
  return html`<p class="explain-sentence">${s}</p>`;
}

function QBars({ ex, ep, meta, lang }) {
  const tk = tokens();
  const rows = qRows(ex, lang);
  const chosen = rows.find((r) => r.chosen);
  const objs = rows[0].parts ? Object.keys(rows[0].parts).filter((k) => rows.some((r) => Math.abs(r.parts[k]) > 1e-9)) : [];
  let pos = 0;
  let neg = 0;
  rows.forEach((r) => {
    if (objs.length) {
      pos = Math.max(pos, objs.reduce((s, k) => s + Math.max(0, r.parts[k]), 0));
      neg = Math.max(neg, objs.reduce((s, k) => s + Math.max(0, -r.parts[k]), 0));
    } else pos = Math.max(pos, r.extra);
  });
  const span = pos + neg || 1;
  const zero = (100 * neg) / span;
  const nAct = 2 ** ep.scenario.K;
  const bins = ex.state_bins && (meta.key.match(/_b(\d+)_/) || [])[1];
  const note = ex.type === "dp" ? t(lang, "explain.unitsDp", { v: fmt(chosen.cost, 1) })
    : ex.units === "relative" ? t(lang, "explain.unitsRelative") : t(lang, "explain.unitsCost", { v: fmt(chosen.cost, 1) });
  return html`
    <p class="explain-note">${t(lang, "explain.extra")}</p>
    <div class="qbars" style=${{ "--zero": `${zero}%` }}>
      ${rows.map((r) => html`<div class=${`qrow ${r.chosen ? "is-chosen" : ""}`}>
        <span class="qlabel" title=${r.label}>${r.chosen && html`<${Icon} name="check" size=${15} />`}${r.label}</span>
        <div class="qtrack">
          ${neg > 0 && html`<span class="qzero" />`}
          ${objs.length ? stacked(r, objs, span, zero, tk) : html`<span class="qbar" style=${{ left: "0%", width: `${(100 * r.extra) / span}%` }} />`}
        </div>
        <span class="qval mono">${r.chosen ? t(lang, "explain.chosen") : `+${fmt(r.extra, 1)}`}</span>
      </div>`)}
    </div>
    ${objs.length > 0 && html`<${Legend} items=${objs.map((k) => ({ key: "rect", color: tk[OBJ_COLOR[k]] || tk.text3, text: t(lang, `obj.${k}`) }))} />
      <p class="explain-note">${t(lang, "explain.objectives")}</p>`}
    <p class="explain-note">${note}${rows.length < nAct ? ` · ${t(lang, "explain.topN", { n: rows.length, m: nAct })}` : ""}</p>
    ${bins && html`<p class="explain-note">${t(lang, "explain.stateBins", { n: bins, bins: ex.state_bins.map((b, i) => `C${i + 1} ${b >= +bins ? t(lang, "explain.binFailed") : b + 1}`).join(", ") })}</p>`}`;
}

/** One action's extra cost split per objective: costs to the right of zero, savings to the left. */
function stacked(r, objs, span, zero, tk) {
  let right = zero;
  let left = zero;
  const out = [];
  objs.forEach((k) => {
    const v = r.parts[k];
    const w = (100 * Math.abs(v)) / span;
    if (w < 0.05) return;
    const x = v >= 0 ? right : left - w;
    if (v >= 0) right += w;
    else left -= w;
    out.push(html`<span class="qseg" style=${{ left: `${x}%`, width: `${w}%`, background: tk[OBJ_COLOR[k]] || tk.text3 }} />`);
  });
  return out;
}

function RuleGauges({ ex, lang }) {
  const state = (i) => (ex.failed[i] ? "fail" : ex.levels[i] >= ex.theta_U[i] ? "serious" : ex.levels[i] >= ex.theta_L[i] ? "warn" : "ok");
  return html`
    ${ex.group && html`<p class="explain-note">${t(lang, "explain.group", { group: t(lang, `group.${ex.group}`) })}</p>`}
    <div class="gauges">${ex.levels.map((lv, i) => {
      const x = ex.failed[i] ? 1 : Math.min(1, lv);
      return html`<div class="gauge-row">
        <span class="g-name mono">C${i + 1}</span>
        <div class="g-track">
          <span class=${`g-fill is-${state(i)}`} style=${{ width: `${100 * x}%` }} />
          <span class="g-tick is-L" style=${{ left: `${100 * ex.theta_L[i]}%` }} title=${`θ_L = ${fmt(ex.theta_L[i], 2)}`} />
          <span class="g-tick is-U" style=${{ left: `${100 * ex.theta_U[i]}%` }} title=${`θ_U = ${fmt(ex.theta_U[i], 2)}`} />
        </div>
        <span class="g-val mono">${ex.failed[i] ? t(lang, "reason.failed") : fmt(lv, 2)}</span>
        <span class=${`g-reason ${ex.reasons[i] ? "is-on" : ""}`}>${t(lang, `reason.${ex.reasons[i] || "none"}`)}</span>
      </div>`;
    })}</div>
    <div class="gauge-legend"><span><i class="g-key is-U" />θ_U</span><span><i class="g-key is-L" />θ_L</span>
      <span class="muted">${t(lang, "explain.levels")}</span></div>
    <p class="explain-sentence">${ruleSentence(ex, lang)}</p>`;
}
