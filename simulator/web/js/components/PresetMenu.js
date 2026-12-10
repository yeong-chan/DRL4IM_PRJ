// Experiment selector: demo scenes first, then E0–E19, then the information cards.
import { useEffect, useRef, useState } from "preact/hooks";
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";

/** Open/close state for a popover that closes on Escape and on a click outside `ref`. */
export function usePopover(initial = false) {
  const [open, setOpen] = useState(initial);
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    const onKey = (e) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);
  return { open, setOpen, ref };
}

/** "E13" and "Production calendar" out of "E13 · Production calendar"; scenes become "Scene 1". */
export function presetParts(p, lang) {
  const title = p.title[lang] || p.title.en;
  if (p.group === "scene") return { tag: lang === "ko" ? `장면 ${p.hotkey}` : `Scene ${p.hotkey}`, name: title };
  const i = title.indexOf(" · ");
  return i > 0 ? { tag: title.slice(0, i), name: title.slice(i + 3) } : { tag: "", name: title };
}

export function PresetMenu({ presets, current, lang, onChoose, initialOpen = false }) {
  const { open, setOpen, ref } = usePopover(initialOpen);
  const p = presets.find((x) => x.id === current);
  if (!p) return null;
  const cur = presetParts(p, lang);
  const pick = (id) => { setOpen(false); onChoose(id); };
  const item = (x) => {
    const parts = presetParts(x, lang);
    return html`<button class=${`preset-item ${x.id === current ? "is-current" : ""}`} onClick=${() => pick(x.id)}>
      <span class="preset-item-head">
        <span class="tag">${parts.tag}</span>
        <span class="preset-item-name">${parts.name}</span>
        ${x.hotkey && html`<kbd title=${t(lang, "preset.key", { k: x.hotkey })}>${x.hotkey}</kbd>`}
      </span>
      <span class="preset-item-q">${x.question[lang] || x.question.en}</span>
    </button>`;
  };
  const group = (g, key, cls) => {
    const xs = presets.filter((x) => x.group === g);
    return xs.length ? html`<div class=${`preset-group ${cls}`}>
      <div class="eyebrow">${t(lang, key)}</div>
      <div class="preset-grid">${xs.map(item)}</div>
    </div>` : null;
  };
  return html`<div class="menu" ref=${ref}>
    <button class=${`select-btn preset-btn ${open ? "is-open" : ""}`} onClick=${() => setOpen(!open)}
      aria-haspopup="true" aria-expanded=${open} title=${t(lang, "preset.label")}>
      <span class="tag">${cur.tag}</span>
      <span class="select-title">${cur.name}</span>
      <${Icon} name="chevron" size=${16} />
    </button>
    ${open && html`<div class="popover preset-pop" role="menu">
      ${group("scene", "preset.scenes", "is-scenes")}
      ${group("experiment", "preset.experiments", "is-experiments")}
      ${group("info", "preset.info", "is-info")}
    </div>`}
  </div>`;
}
