// E16 is not a simulation: how many simulated steps tuning a rule and training DDQN took, from acquisition_cost.csv.
import { useEffect, useMemo, useState } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import * as api from "../api.js";
import { scenarioLabel } from "../labels.js";
import { acquisitionOption, Chart, fmt, fmtTick, Legend, tokens } from "../charts.js";

export function InfoCard({ lang, theme, children }) {
  const [rows, setRows] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    api.getAcquisition().then(setRows).catch((e) => setErr(e.body?.detail || e.message));
  }, []);
  const option = useMemo(() => (rows?.length ? acquisitionOption(rows, lang) : null), [rows, lang, theme]);
  const tk = tokens();
  return html`<section class="batch-area">
    <div class="batch-top is-single">${children}</div>
    ${err && html`<div class="batch-empty is-error">${t(lang, "error.generic", { detail: err })}</div>`}
    ${rows && html`<div class="info-grid">
      <section class="panel info-chart">
        <div class="panel-head"><h2 class="panel-title">${t(lang, "info.title")}</h2></div>
        <${Legend} items=${[{ key: "rect", color: tk.costD, text: t(lang, "info.rule") }, { key: "rect", color: tk.costR, text: t(lang, "info.ddqn") }]} />
        <div class="panel-body">${option && html`<${Chart} option=${option} label=${t(lang, "info.title")} />`}</div>
      </section>
      <section class="panel info-table">
        <div class="panel-head"><h2 class="panel-title">${t(lang, "batch.table")}</h2></div>
        <div class="panel-body is-scroll"><table class="numbers">
          <thead><tr>
            <th>${t(lang, "info.scenario")}</th><th class="num">K</th><th class="num">${t(lang, "info.actions")}</th>
            <th class="num">${t(lang, "info.candidates")}</th><th class="num">${t(lang, "info.ruleSteps")}</th>
            <th class="num">${t(lang, "info.ddqnSteps")}</th><th class="num">${t(lang, "info.firstCheck")}</th>
            <th class="num">${t(lang, "info.ratio")}</th><th class="num">${t(lang, "info.ruleCost")}</th>
          </tr></thead>
          <tbody>${rows.map((r) => html`<tr>
            <td class="sc-name" title=${r.scenario}>${scenarioLabel(r.scenario)}</td><td class="num mono">${r.K}</td><td class="num mono">${r.actions}</td>
            <td class="num mono">${fmt(r.rule_candidates, 0)}</td><td class="num mono">${fmtTick(r.rule_steps, 1e6)}</td>
            <td class="num mono">${fmtTick(r.ddqn_total_steps_one_seed, 1e6)}</td>
            <td class="num mono">${r["ddqn_first_check_within_0.5pct"] != null ? fmtTick(r["ddqn_first_check_within_0.5pct"], 1e6) : "—"}
              <span class="muted"> (${r.ddqn_seeds_reaching}/${r.ddqn_seeds})</span></td>
            <td class="num mono">${fmt(100 * r.ddqn_over_rule, 1)} %</td>
            <td class="num mono">${fmt(r.rule_validation_cost_rate)}</td>
          </tr>`)}</tbody>
        </table></div>
        <p class="caption">${t(lang, "info.caption")}</p>
      </section>
    </div>`}
  </section>`;
}
