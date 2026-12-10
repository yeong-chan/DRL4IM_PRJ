// Live KPIs: one row per line with the cost rate so far, its gap to line 1, failures, replacements and downtime.
import { html } from "../html.js";
import { t } from "../i18n.js";
import { costsUpTo } from "../player.js";
import { fmt, fmtPct } from "../charts.js";

export function KpiPanel({ ep, now, lang }) {
  const rows = ep.lanes.map((lane, i) => ({ lane, i, c: costsUpTo(ep, i, now) }));
  const started = now >= 1;               // before the first interval ends the rate is mostly the first inspection
  const ref = rows[0].c.costRate;
  return html`<table class="kpi">
    <thead><tr>
      <th class="kpi-name"><span class="sr-only">${t(lang, "kpi.method")}</span></th>
      <th class="num" title=${t(lang, "kpi.costRateHint")}>${t(lang, "kpi.costRate")}</th>
      <th class="num" title=${t(lang, "kpi.vsRefHint")}>${t(lang, "kpi.vsRef")}</th>
      <th class="num">${t(lang, "kpi.failures")}</th>
      <th class="num">${t(lang, "kpi.replacements")}</th>
      <th class="num">${t(lang, "kpi.downtime")}</th>
    </tr></thead>
    <tbody>${rows.map(({ lane, i, c }) => {
      const d = started && i > 0 && ref > 0 ? (100 * (c.costRate - ref)) / ref : null;
      const cls = d == null ? "" : d > 0.05 ? "is-worse" : d < -0.05 ? "is-better" : "";
      return html`<tr>
        <td class="kpi-name"><span class="lane-swatch" style=${{ background: `var(--lane-${(i % 6) + 1})` }} />
          <span class="kpi-idx mono">${i + 1}</span><span class="kpi-label" title=${lane.label}>${lane.label}</span></td>
        <td class="num kpi-rate mono">${started ? fmt(c.costRate) : "—"}</td>
        <td class=${`num kpi-delta mono ${cls}`}>${i === 0 ? html`<span class="muted">${t(lang, "kpi.ref")}</span>` : fmtPct(d, 1)}</td>
        <td class="num mono">${c.failures}</td>
        <td class="num mono">${c.replacements}</td>
        <td class="num mono">${fmt(c.downtimeH, 1)}</td>
      </tr>`;
    })}</tbody>
  </table>`;
}
