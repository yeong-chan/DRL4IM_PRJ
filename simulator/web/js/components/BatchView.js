// Batch mode: N test episodes per method (seeds 10000+i, as in the report), streamed as they finish.
// Running mean with its interval, the per-episode distribution and tail, the paired gap to line 1 with
// equivalence bands, the numbers, and per preset the Q-bias bars (E17) or the cost-failure scatter (E5/E8).
import { useEffect, useMemo, useState } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";
import * as api from "../api.js";
import { Segmented } from "./Header.js";
import { batchModel, Chart, convergenceOption, distributionOption, fmt, fmtPct, gapOption, Legend, paretoOption,
         qbiasOption, tokens, laneColor } from "../charts.js";
import { pairedGap } from "../stats.js";

export const BATCH_SIZES = [100, 300, 1000];

function noteText(note, lang) {
  if (!note) return "";
  if (note === "README") return t(lang, "batch.noteReadme");
  if (note.startsWith("README")) return t(lang, "batch.noteSeeds");
  return t(lang, "batch.notePaper");
}

export function BatchView({ s, a, preset, labelOf, children }) {
  const lang = s.lang;
  const b = s.batch;
  const [n, setN] = useState(b?.n ?? 1000);
  useEffect(() => { if (b?.n) setN(b.n); }, [b?.id]);
  const panels = preset.panels || [];
  const [pareto, setPareto] = useState(null);
  useEffect(() => {
    if (!panels.includes("pareto")) return undefined;
    let live = true;
    api.getPareto(s.scenario).then((p) => live && setPareto(p)).catch(() => live && setPareto(null));
    return () => { live = false; };
  }, [s.scenario, preset.id]);
  // Reference values: from the batch's last message, or already from the live episode of the same methods.
  const refs = b?.done?.refs || (s.episode?.scenario.name === s.scenario ? s.episode.refs : null);
  const ms = useMemo(() => (b ? batchModel(b, labelOf, refs) : null), [b, labelOf, refs]);
  const gaps = useMemo(() => (ms ? Object.fromEntries(ms.map((m) => [m.key, pairedGap(m.rows, ms[0].rows)])) : {}), [ms]);
  const running = b?.status === "running";
  const doneN = ms ? Math.min(...ms.map((m) => m.rows.length)) : 0;
  const theme = s.theme;
  const opt = useMemo(() => (ms && doneN ? {
    conv: convergenceOption(ms, b.n, lang),
    gap: gapOption(ms, gaps, b.keys[0], lang),
    dist: distributionOption(ms, lang),
  } : null), [ms, gaps, lang, theme]);
  const qitems = useMemo(() => (ms ? ms.filter((m) => m.rows.length && m.rows[0].q_pred != null).map((m) => ({
    m, predicted: m.rows.reduce((x, r) => x + r.q_pred, 0) / m.rows.length,
    realised: m.rows.reduce((x, r) => x + r.realised, 0) / m.rows.length,
  })) : []), [ms]);
  const extra = panels.includes("pareto") ? "pareto" : panels.includes("qbias") ? "qbias" : null;
  const extraOpt = useMemo(() => {
    if (!ms || !doneN) return null;
    if (extra === "pareto") return paretoOption(ms, pareto, lang);
    if (extra === "qbias" && qitems.length) return qbiasOption(qitems, lang);
    return null;
  }, [ms, pareto, qitems, extra, lang, theme]);

  const tk = tokens();
  const status = !b ? t(lang, "batch.idleShort")
    : b.status === "running" ? t(lang, "batch.progress", { done: doneN, n: b.n, m: b.keys.length })
    : b.status === "done" ? t(lang, "batch.done", { n: b.n, m: b.keys.length })
    : b.status === "cancelled" ? t(lang, "batch.cancelled", { done: doneN })
    : t(lang, "batch.error", { detail: b.error || "" });
  const notes = ms ? [...new Set(ms.map((m) => m.ref?.report_note).filter(Boolean).map((x) => noteText(x, lang)))] : [];
  return html`<section class="batch-area">
    <div class="batch-top">
      ${children}
      <div class="panel batch-controls">
        <div class="batch-row">
          <span class="muted">${t(lang, "batch.episodes")}</span>
          <${Segmented} value=${n} label=${t(lang, "batch.episodes")} onChange=${setN}
            options=${BATCH_SIZES.map((x) => ({ value: x, label: html`<span class="mono">${x}</span>` }))} />
          <span class="grow" />
          ${running
            ? html`<button class="btn" onClick=${a.cancelBatch}><${Icon} name="x" size=${16} />${t(lang, "batch.cancel")}</button>`
            : html`<button class="btn is-primary" onClick=${() => a.runBatch(n)} disabled=${!s.methods?.length}>
                <${Icon} name="play" size=${15} fill=${true} />${t(lang, "batch.run", { n })}</button>`}
        </div>
        <div class="progress" aria-hidden="true"><div class=${`progress-bar ${running ? "is-live" : ""}`}
          style=${{ width: `${b ? (100 * doneN) / b.n : 0}%` }} /></div>
        <div class=${`batch-status ${b?.status === "error" ? "is-error" : ""}`} role="status" data-batch=${b?.status || "idle"}>${status}</div>
        ${ms && html`<${Legend} items=${ms.map((m) => ({ key: "line", color: laneColor(tk, m.i), text: `${m.i + 1}  ${m.label}` }))} />`}
      </div>
    </div>
    ${!b ? html`<div class="batch-empty"><${Icon} name="bars" size=${22} /><span>${t(lang, "batch.idle")}</span></div>`
      : html`<div class=${`batch-grid ${extraOpt || extra ? "has-extra" : ""}`}>
        <section class="panel b-conv">
          <div class="panel-head"><h2 class="panel-title">${t(lang, "batch.convergence")}</h2></div>
          <${Legend} items=${[
            { key: "band", color: tk.text3, text: t(lang, "batch.legendMean") },
            { key: "diamond", color: tk.text2, text: t(lang, "batch.legendSaved") },
            ...(notes.length ? [{ key: "hollow", color: tk.text2, text: t(lang, "batch.legendReport", { notes: notes.join(" · ") }) }] : []),
          ]} />
          <div class="panel-body">${opt && html`<${Chart} option=${opt.conv} label=${t(lang, "batch.convergence")} />`}</div>
        </section>
        <section class="panel b-gap">
          <div class="panel-head"><h2 class="panel-title">${t(lang, "batch.gap", { ref: `1  ${ms[0].label}` })}</h2></div>
          <${Legend} items=${[
            { key: "band", color: tk.text3, text: t(lang, "batch.legendBands") },
            { key: "whisker", color: tk.text2, text: t(lang, "batch.legendWhisker") },
          ]} />
          <div class="panel-body">${opt && html`<${Chart} option=${opt.gap} label=${t(lang, "batch.gap", { ref: ms[0].label })} />`}</div>
        </section>
        ${extra && html`<section class="panel b-extra">
          <div class="panel-head"><h2 class="panel-title">${t(lang, `batch.${extra}`)}</h2></div>
          ${extra === "pareto" ? html`<${Legend} items=${[
              { key: "dot", color: tk.text2, text: t(lang, "pareto.legendBatch") },
              { key: "linedot", color: tk.text3, text: t(lang, "pareto.legendFront") },
              { key: "hollow", color: tk.text2, text: t(lang, "pareto.legendMc") },
            ]} />`
            : html`<${Legend} items=${[
              { key: "rect", color: tk.costD, text: t(lang, "qbias.predicted") },
              { key: "rect", color: tk.costR, text: t(lang, "qbias.realised") },
            ]} />`}
          <div class="panel-body">${extraOpt ? html`<${Chart} option=${extraOpt} label=${t(lang, `batch.${extra}`)} />`
            : html`<div class="empty">${t(lang, extra === "qbias" ? "qbias.none" : "panel.empty")}</div>`}</div>
          ${extra === "qbias" && html`<p class="caption">${t(lang, "qbias.caption")}</p>`}
          ${extra === "pareto" && html`<p class="caption">${t(lang, "pareto.caption")}</p>`}
        </section>`}
        <section class="panel b-dist">
          <div class="panel-head"><h2 class="panel-title">${t(lang, "batch.distribution")}</h2></div>
          <${Legend} items=${[
            { key: "box", color: tk.text2, text: t(lang, "batch.legendBox") },
            { key: "tri", color: tk.text2, text: t(lang, "stat.p99") },
            { key: "square", color: tk.text, text: t(lang, "stat.cvar5") },
          ]} />
          <div class="panel-body">${opt && html`<${Chart} option=${opt.dist} label=${t(lang, "batch.distribution")} />`}</div>
        </section>
        <section class="panel b-table">
          <div class="panel-head"><h2 class="panel-title">${t(lang, "batch.table")}</h2></div>
          <div class="panel-body is-scroll"><${NumbersTable} ms=${ms} gaps=${gaps} lang=${lang} /></div>
        </section>
      </div>`}
  </section>`;
}

function NumbersTable({ ms, gaps, lang }) {
  return html`<table class="numbers">
    <thead><tr>
      <th>${t(lang, "col.method")}</th><th class="num">${t(lang, "col.mean")}</th><th class="num col-p">${t(lang, "stat.p95")}</th>
      <th class="num col-p">${t(lang, "stat.p99")}</th><th class="num">${t(lang, "col.cvar5")}</th><th class="num">${t(lang, "col.gap")}</th>
      <th>${t(lang, "col.equiv")}</th><th class="num">${t(lang, "col.saved")}</th><th class="num">${t(lang, "col.report")}</th>
    </tr></thead>
    <tbody>${ms.map((m, row) => {
      const b = m.box;
      const g = gaps[m.key];
      const last = m.run.mean.length - 1;
      const eq = row === 0 ? html`<span class="muted">${t(lang, "batch.reference")}</span>`
        : !g ? "—" : g.within_0_5 ? html`<span class="eq is-yes"><${Icon} name="check" size=${14} />±0.5 %</span>`
        : g.within_1 ? html`<span class="eq is-yes"><${Icon} name="check" size=${14} />±1 %</span>` : html`<span class="eq">${t(lang, "batch.no")}</span>`;
      return html`<tr>
        <td class="n-name"><span class="lane-swatch" style=${{ background: `var(--lane-${(m.i % 6) + 1})` }} />
          <span class="mono muted">${m.i + 1}</span><span title=${m.label}>${m.label}</span></td>
        <td class="num mono">${b ? html`${fmt(m.run.mean[last])}<span class="muted ci"> ± ${fmt(m.run.ci95[last])}</span>` : "—"}</td>
        <td class="num mono col-p">${b ? fmt(b.p95) : "—"}</td>
        <td class="num mono col-p">${b ? fmt(b.p99) : "—"}</td>
        <td class="num mono">${b ? fmt(b.cvar5) : "—"}</td>
        <td class="num mono">${row === 0 ? "—" : g ? html`${fmtPct(g.gap_pct)}<span class="muted ci"> ± ${fmt(g.ci95_pct, 2)}</span>` : "—"}</td>
        <td>${eq}</td>
        <td class="num mono" title=${m.ref?.saved_from || ""}>${m.ref?.saved != null ? fmt(m.ref.saved) : "—"}</td>
        <td class="num mono" title=${m.ref?.report_note || ""}>${m.ref?.report != null ? fmt(m.ref.report) : "—"}</td>
      </tr>`;
    })}</tbody>
  </table>`;
}
