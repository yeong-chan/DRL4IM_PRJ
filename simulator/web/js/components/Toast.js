// Notices (errors, confirmations) and the progress sheet shown while the exact optimum is solved.
import { useEffect } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";
import { scenarioLabel } from "../labels.js";

function ToastItem({ toast, onClose }) {
  useEffect(() => {
    const id = setTimeout(onClose, toast.kind === "error" ? 9000 : 4500);
    return () => clearTimeout(id);
  }, [toast.id]);
  return html`<div class=${`toast is-${toast.kind}`} role=${toast.kind === "error" ? "alert" : "status"}>
    <${Icon} name=${toast.kind === "error" ? "alert" : toast.kind === "ok" ? "check" : "info"} cls="toast-icon" />
    <span class="toast-text">${toast.text}</span>
    <button class="icon-btn is-small" onClick=${onClose} aria-label="Close"><${Icon} name="x" size=${16} /></button>
  </div>`;
}

export function Toasts({ toasts, onClose }) {
  return html`<div class="toasts">${toasts.map((x) => html`<${ToastItem} key=${x.id} toast=${x} onClose=${() => onClose(x.id)} />`)}</div>`;
}

export function DpSheet({ wait, lang }) {
  const frac = Math.min(wait.elapsed / 90, 0.97);
  return html`<div class="scrim is-center">
    <div class="sheet-card" role="dialog" aria-live="polite">
      <div class="sheet-card-icon"><${Icon} name="cpu" size=${22} /></div>
      <div class="sheet-card-title">${t(lang, "dp.solving", { sc: scenarioLabel(wait.scenario) })}</div>
      <div class="progress"><div class="progress-bar" style=${{ width: `${(frac * 100).toFixed(1)}%` }} /></div>
      <div class="sheet-card-meta">
        <span>${t(lang, "dp.note")}</span>
        <span class="mono">${t(lang, "dp.elapsed", { s: Math.round(wait.elapsed) })}</span>
      </div>
    </div>
  </div>`;
}
