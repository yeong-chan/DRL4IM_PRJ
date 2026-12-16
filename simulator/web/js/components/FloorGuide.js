// "How to read the 3D floor": what each object on the stage means. Opened by the cube button next to
// Reset view, or the G key. Each row has a small drawing of the object in the theme's colours. It floats over the
// side panels without a scrim, so the floor it explains stays in view and can keep playing.
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";

const svg = (body) => html`<svg width="36" height="26" viewBox="0 0 36 26" aria-hidden="true">${body}</svg>`;

/** A module outline with a fill of height h (of 18) in colour c, at x. */
const mod = (x, h, c) => html`
  <rect x=${x} y="4" width="8" height="18" rx="1.5" fill="none" stroke="var(--text-3)" />
  <rect x=${x + 1.5} y=${20.5 - h} width="5" height=${h} rx="0.8" fill=${c} />`;

const GLYPHS = {
  line: svg(html`<rect x="3" y="8" width="30" height="10" rx="2" fill="var(--panel-3)" stroke="var(--border-strong)" />
    <rect x="4" y="15" width="28" height="2.2" fill="var(--lane-1)" />`),
  module: svg(html`${mod(3, 5, "var(--ok)")}${mod(14, 10, "var(--warn)")}${mod(25, 16, "var(--fail)")}`),
  thresholds: svg(html`<rect x="12" y="3" width="12" height="20" rx="1.5" fill="none" stroke="var(--text-3)" />
    <rect x="14" y="12" width="8" height="9.5" rx="0.8" fill="var(--warn)" />
    <path d="M8 8h20" stroke="var(--text)" stroke-width="1.4" />
    <path d="M8 14.5h20" stroke="var(--text-2)" stroke-width="1.4" stroke-dasharray="2.2 1.6" />`),
  shock: svg(html`<rect x="13" y="2" width="10" height="16" rx="1.5" fill="none" stroke="var(--text-3)" />
    <rect x="15" y="7" width="6" height="9.5" rx="0.8" fill="var(--warn)" stroke="var(--text)" stroke-width="0.8" />
    <path d="M9 5l2 1.5M27 5l-2 1.5M18 0.5v2" stroke="var(--text-2)" stroke-width="1.3" stroke-linecap="round" />
    <ellipse cx="18" cy="21.5" rx="13" ry="3" fill="none" stroke="var(--text-2)" stroke-width="1.2" />`),
  shared: svg(html`${mod(8, 9, "var(--warn)")}${mod(20, 9, "var(--warn)")}
    <rect x="2.5" y="17" width="31" height="7.5" rx="3.75" fill="none" stroke="var(--text)" stroke-width="1.5" />
    <path d="M12 0.8v2M24 0.8v2" stroke="var(--text-2)" stroke-width="1.3" stroke-linecap="round" />`),
  inspection: svg(html`<rect x="5" y="4" width="11" height="18" rx="1.5" fill="none" stroke="var(--text)" stroke-width="1.5" />
    <rect x="20" y="4" width="11" height="18" rx="1.5" fill="none" stroke="var(--text)" stroke-width="1.5" />
    <rect x="7.5" y="14.5" width="6" height="6" rx="0.8" fill="var(--ok)" />
    <rect x="22.5" y="9.5" width="6" height="11" rx="0.8" fill="var(--warn)" />
    <path d="M3.5 14h15M18.5 9h15" stroke="var(--text)" stroke-width="1.6" stroke-linecap="round" />`),
  replace: svg(html`<rect x="13" y="4" width="10" height="17" rx="1.5" fill="none" stroke="var(--text-3)" />
    <rect x="15" y="18.5" width="6" height="1" fill="var(--ok)" />
    <path d="M7 5v12M4 14l3 3 3-3M29 21V9M26 12l3-3 3 3" fill="none" stroke="var(--text-2)" stroke-width="1.4"
      stroke-linecap="round" stroke-linejoin="round" />`),
  state: svg(html`<circle cx="7" cy="13" r="4.5" fill="var(--ok)" /><circle cx="18" cy="13" r="4.5" fill="var(--warn)" />
    <circle cx="29" cy="13" r="4.5" fill="var(--fail)" />`),
  cost: svg(html`<text x="18" y="17" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="600"
    fill="var(--text)">5.10</text>`),
};

// Each row: its text key and the drawings stacked in the left column (the beacon row also shows the cost box).
const ROWS = [["line"], ["module"], ["thresholds"], ["shock"], ["shared"], ["inspection"], ["replace"], ["state", "cost"]];

/** Strings with \n between lines: a first line without "- " leads, "- " lines are bullets, **text** is bold. */
function rich(text) {
  const inline = (line) => line.split(/\*\*(.+?)\*\*/).map((part, i) => (i % 2 ? html`<strong>${part}</strong>` : part));
  const lines = text.split("\n");
  const lead = lines[0].startsWith("- ") ? null : lines.shift();
  const bullets = lines.map((l) => l.replace(/^- /, ""));
  return html`${lead != null && html`<div class="guide-lead">${inline(lead)}</div>`}${bullets.length > 0 &&
    html`<ul class="guide-bullets">${bullets.map((b) => html`<li>${inline(b)}</li>`)}</ul>`}`;
}

export function FloorGuide({ lang, onClose }) {
  return html`<div class="floor-guide-wrap">
    <div class="sheet-card floor-guide" role="dialog" aria-label=${t(lang, "guide.title")}>
      <div class="key-help-head">
        <span class="sheet-card-icon"><${Icon} name="cube" /></span>
        <span class="sheet-card-title">${t(lang, "guide.title")}</span>
        <button class="icon-btn" onClick=${onClose} aria-label=${t(lang, "keys.close")}><${Icon} name="x" /></button>
      </div>
      <div class="floor-guide-intro">${rich(t(lang, "guide.intro"))}</div>
      <dl class="guide-list">${ROWS.map(([r, ...more]) => html`<dt>${[r, ...more].map((g) => html`<span class="guide-glyph">${GLYPHS[g]}</span>`)}</dt>
        <dd>${rich(t(lang, `guide.${r}`))}</dd>`)}</dl>
    </div>
  </div>`;
}
