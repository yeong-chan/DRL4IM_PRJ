// The "?" overlay: every presenter key and what it does.
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";
import { KEY_HELP } from "../keys.js";

export function KeyHelp({ lang, onClose }) {
  return html`<div class="scrim is-center" onClick=${onClose}>
    <div class="sheet-card key-help" role="dialog" aria-modal="true" aria-label=${t(lang, "keys.title")} onClick=${(e) => e.stopPropagation()}>
      <div class="key-help-head">
        <span class="sheet-card-icon"><${Icon} name="keyboard" /></span>
        <span class="sheet-card-title">${t(lang, "keys.title")}</span>
        <button class="icon-btn" onClick=${onClose} aria-label=${t(lang, "keys.close")}><${Icon} name="x" /></button>
      </div>
      <dl class="key-list">${KEY_HELP.map(([keys, what]) => html`
        <dt>${keys.map((x) => html`<kbd>${x}</kbd>`)}</dt><dd>${t(lang, what)}</dd>`)}</dl>
    </div>
  </div>`;
}
