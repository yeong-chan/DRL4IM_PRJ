// Top bar: brand, experiment and scenario selectors, view mode, methods, language and theme.
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon, Logo } from "../icons.js";
import { scenarioLabel } from "../labels.js";
import { PresetMenu, usePopover } from "./PresetMenu.js";

export const MAX_LINES = 6;

/** Short facts about a scenario, for chips: components, process, shared shocks, calendar, cap. */
export function scenarioFacts(info, lang) {
  if (!info) return [];
  const out = [t(lang, "scenario.K", { K: info.K }), t(lang, `scenario.${info.process}`)];
  if (info.shared) out.push(t(lang, "scenario.shared"));
  if (info.calendar && info.calendar.length) out.push(t(lang, info.show_calendar ? "scenario.cal" : "scenario.calBlind"));
  if (info.cap) out.push(t(lang, "scenario.cap", { cap: info.cap }));
  if (info.forced_repair) out.push(t(lang, "scenario.forced"));
  return out;
}

export function Segmented({ value, options, onChange, label, cls = "" }) {
  return html`<div class=${`segmented ${cls}`} role="radiogroup" aria-label=${label}>
    ${options.map((o) => html`<button role="radio" aria-checked=${o.value === value}
      class=${o.value === value ? "is-on" : ""} title=${o.title || ""}
      onClick=${() => o.value !== value && onChange(o.value)}>${o.label}</button>`)}
  </div>`;
}

function ScenarioSelect({ preset, scenario, scenarios, lang, onChoose }) {
  const { open, setOpen, ref } = usePopover();
  const list = preset.scenarios;
  if (!list.length) return null;
  if (preset.options.factor_pills) {
    return html`<div class="scenario-static" title=${scenario}>
      <span class="eyebrow">${t(lang, "scenario.label")}</span><span class="sc-name">${scenarioLabel(scenario)}</span></div>`;
  }
  if (list.length <= 3) {
    return html`<${Segmented} value=${scenario} label=${t(lang, "scenario.label")} cls="scenario-seg"
      options=${list.map((s) => ({ value: s, label: html`<span class="sc-name">${scenarioLabel(s)}</span>`,
                                   title: [...scenarioFacts(scenarios[s], lang), s].join(" · ") }))}
      onChange=${onChoose} />`;
  }
  const pick = (s) => { setOpen(false); onChoose(s); };
  return html`<div class="menu" ref=${ref}>
    <button class=${`select-btn scenario-btn ${open ? "is-open" : ""}`} onClick=${() => setOpen(!open)}
      aria-haspopup="true" aria-expanded=${open} title=${t(lang, "scenario.choose")}>
      <span class="eyebrow">${t(lang, "scenario.label")}</span>
      <span class="select-title sc-name">${scenarioLabel(scenario)}</span>
      <span class="count">${t(lang, "scenario.count", { n: list.length })}</span>
      <${Icon} name="chevron" size=${16} />
    </button>
    ${open && html`<div class="popover scenario-pop" role="menu">
      ${list.map((s) => html`<button class=${`scenario-item ${s === scenario ? "is-current" : ""}`} onClick=${() => pick(s)} title=${s}>
        <span class="sc-name">${scenarioLabel(s)}</span>
        <span class="scenario-item-facts">${scenarioFacts(scenarios[s], lang).join(" · ")}</span>
        ${s === scenario && html`<${Icon} name="check" size=${16} />`}
      </button>`)}
    </div>`}
  </div>`;
}

export function Header({ s, a, children }) {
  const lang = s.lang;
  const preset = s.presets.find((p) => p.id === s.presetId);
  const n = s.methods ? s.methods.length : 0;
  const isInfo = preset && preset.group === "info";
  return html`<header class="header">
    <div class="brand">
      <${Logo} />
      <div class="brand-text">
        <div class="brand-name">${t(lang, "app.title")}</div>
        <div class="brand-sub">${t(lang, "app.subtitle")}</div>
      </div>
    </div>
    <div class="header-sep" />
    ${preset && html`<${PresetMenu} presets=${s.presets} current=${s.presetId} lang=${lang} onChoose=${a.choosePreset}
      initialOpen=${s.debugUi === "presets"} />`}
    ${preset && html`<${ScenarioSelect} preset=${preset} scenario=${s.scenario} scenarios=${s.scenarios}
      lang=${lang} onChoose=${a.chooseScenario} />`}
    <div class="header-fill">${children}</div>
    ${!isInfo && html`<${Segmented} value=${s.mode} label=${t(lang, "mode.label")}
      options=${[{ value: "live", label: t(lang, "mode.live") }, { value: "batch", label: t(lang, "mode.batch") }]}
      onChange=${a.setMode} />`}
    ${!isInfo && html`<button class="btn methods-btn" onClick=${a.openDrawer} title="${t(lang, "methods.title")} (M)">
      <${Icon} name="layers" />
      <span>${t(lang, "methods.button")}</span>
      <span class="count mono">${t(lang, "methods.count", { n, max: MAX_LINES })}</span>
    </button>`}
    <${Segmented} value=${lang} label=${t(lang, "lang.label")} cls="lang-seg"
      options=${[{ value: "en", label: "EN" }, { value: "ko", label: "KO" }]} onChange=${a.setLang} />
    <button class="icon-btn" onClick=${a.toggleHelp} title=${`${t(lang, "keys.title")} (?)`} aria-label=${t(lang, "keys.title")}>
      <${Icon} name="keyboard" />
    </button>
    <button class="icon-btn" onClick=${a.toggleTheme}
      title=${t(lang, s.theme === "dark" ? "theme.toLight" : "theme.toDark")}
      aria-label=${t(lang, s.theme === "dark" ? "theme.toLight" : "theme.toDark")}>
      <${Icon} name=${s.theme === "dark" ? "sun" : "moon"} />
    </button>
  </header>`;
}

/** E11: six on/off factors pick one of the 64 cells f2_<bits>; shown on the stage, not as a list. */
export function FactorPills({ pills, scenario, lang, onChoose }) {
  const bits = (scenario || "").split("_")[1] || "000000";
  const flip = (i) => onChoose(`f2_${bits.slice(0, i)}${bits[i] === "1" ? "0" : "1"}${bits.slice(i + 1)}`);
  return html`<div class="factor-pills" role="group" aria-label=${t(lang, "factor.title")}>
    ${pills.map((p, i) => {
      const high = bits[i] === "1";
      return html`<button class=${`factor-pill ${high ? "is-high" : ""}`} onClick=${() => flip(i)} aria-pressed=${high}>
        <span class="factor-name">${t(lang, `factor.${p.name}`)}</span>
        <span class="factor-level">
          <span class=${!high ? "is-on" : ""}>${t(lang, "factor.low")} <b class="mono">${p.low}</b></span>
          <span class=${high ? "is-on" : ""}>${t(lang, "factor.high")} <b class="mono">${p.high}</b></span>
        </span>
      </button>`;
    })}
  </div>`;
}
