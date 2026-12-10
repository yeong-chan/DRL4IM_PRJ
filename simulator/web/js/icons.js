// Inline stroke icons (24 x 24 grid, 1.75 px strokes), so the UI needs no icon font.
import { html } from "./html.js";

const P = {
  chevron: "M6 9l6 6 6-6",
  check: "M5 12.5l4.5 4.5L19 7.5",
  x: "M6 6l12 12M18 6L6 18",
  sun: "M12 4V2M12 22v-2M4.9 4.9L3.5 3.5M20.5 20.5l-1.4-1.4M4 12H2M22 12h-2M4.9 19.1l-1.4 1.4M20.5 3.5l-1.4 1.4M12 17a5 5 0 100-10 5 5 0 000 10z",
  moon: "M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z",
  layers: "M12 3l9 5-9 5-9-5 9-5zM3 13l9 5 9-5M3 17.5l9 5 9-5",
  search: "M11 18a7 7 0 100-14 7 7 0 000 14zM20 20l-4-4",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3",
  up: "M12 19V5M6 11l6-6 6 6",
  info: "M12 21a9 9 0 100-18 9 9 0 000 18zM12 11v5M12 8h.01",
  alert: "M12 3l9.5 16.5h-19L12 3zM12 10v4M12 17h.01",
  cpu: "M7 7h10v10H7zM9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4",
  play: "M8 5.5v13l10.5-6.5L8 5.5z",
  pause: "M8 5h3v14H8zM13 5h3v14h-3z",
  next: "M9 6l6 6-6 6",
  prev: "M15 6l-6 6 6 6",
  first: "M6 5v14M18 6l-7 6 7 6",
  globe: "M12 21a9 9 0 100-18 9 9 0 000 18zM3 12h18M12 3c2.5 2.7 3.7 5.7 3.7 9s-1.2 6.3-3.7 9c-2.5-2.7-3.7-5.7-3.7-9S9.5 5.7 12 3z",
  keyboard: "M3 7h18v10H3zM7 11h.01M11 11h.01M15 11h.01M8 14h8",
  bars: "M5 20V10M12 20V4M19 20v-7",
  cube: "M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zM4 7.5l8 4.5 8-4.5M12 12v9",
  recenter: "M3 12a9 9 0 1 0 2.6-6.4L3 8M3 3v5h5M12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z",
};

export function Icon({ name, size = 18, fill = false, cls = "" }) {
  return html`<svg class=${`icon ${cls}`} width=${size} height=${size} viewBox="0 0 24 24" aria-hidden="true"
    fill=${fill ? "currentColor" : "none"} stroke=${fill ? "none" : "currentColor"} stroke-width="1.75"
    stroke-linecap="round" stroke-linejoin="round"><path d=${P[name]} /></svg>`;
}

/** The product mark: three stacked modules with a sweep line. */
export function Logo({ size = 30 }) {
  return html`<svg class="logo" width=${size} height=${size} viewBox="0 0 32 32" aria-hidden="true">
    <rect x="1" y="1" width="30" height="30" rx="8" fill="var(--panel-3)" stroke="var(--border-strong)" />
    <rect x="7" y="17" width="4.5" height="8" rx="1.5" fill="var(--lane-1)" />
    <rect x="13.75" y="12" width="4.5" height="13" rx="1.5" fill="var(--text-2)" />
    <rect x="20.5" y="8" width="4.5" height="17" rx="1.5" fill="var(--text)" />
    <path d="M6 9.5h20" stroke="var(--text-3)" stroke-width="1.5" stroke-linecap="round" stroke-dasharray="2 2.5" />
  </svg>`;
}
