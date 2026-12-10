// Timeline under the floor: one row per line, replacements and machine-down spans, peak intervals, a cursor.
// Clicking anywhere on the plot jumps there.
import { useMemo, useRef } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Chart, Legend, timelineOption, tokens } from "../charts.js";

export function timelineLegend(ep, lang) {
  const tk = tokens();
  const items = [
    { key: "tri", color: tk.text2, text: t(lang, "timeline.replace") },
    { key: "rect", color: tk.fail, text: t(lang, "timeline.down") },
  ];
  if ((ep.scenario.calendar || []).some((m) => m > 1)) items.push({ key: "shade", color: tk.text2, text: t(lang, "timeline.peak") });
  return html`<${Legend} items=${items} cls="is-inline" />`;
}

export function Timeline({ ep, now, lang, theme, onSeek }) {
  const seek = useRef(onSeek);
  seek.current = onSeek;
  const option = useMemo(() => timelineOption(ep, now, lang), [ep, now, lang, theme]);
  const onInit = (c) => {
    const zr = c.getZr();
    zr.on("click", (e) => {
      const p = [e.offsetX, e.offsetY];
      if (!c.containPixel("grid", p)) return;
      const [x] = c.convertFromPixel("grid", p);
      seek.current(x);
    });
    zr.on("mousemove", (e) => zr.setCursorStyle(c.containPixel("grid", [e.offsetX, e.offsetY]) ? "pointer" : "default"));
  };
  return html`<${Chart} option=${option} onInit=${onInit} label=${t(lang, "panel.timeline")} />`;
}
