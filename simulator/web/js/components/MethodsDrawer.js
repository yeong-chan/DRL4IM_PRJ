// Side sheet for choosing up to six methods (one production line each), including uploaded model files.
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { html } from "../html.js";
import { reasonText, t } from "../i18n.js";
import { Icon } from "../icons.js";
import { scenarioLabel } from "../labels.js";
import { uploadModel } from "../api.js";
import { MAX_LINES } from "./Header.js";

const SIMPLE_GROUPS = ["optimal", "paper", "rules", "trees"];
const fmtCost = (x) => (x == null ? "—" : x.toFixed(3));

function CheckRow({ m, on, full, lang, onToggle }) {
  const disabled = !m.compatible || (!on && full);
  const why = !m.compatible ? reasonText(m.reason, lang) : !on && full ? t(lang, "methods.max", { max: MAX_LINES }) : "";
  return html`<label class=${`m-row ${on ? "is-on" : ""} ${disabled ? "is-disabled" : ""}`} title=${why}>
    <input type="checkbox" class="sr-only" checked=${on} disabled=${disabled} onChange=${() => onToggle(m.key)} />
    <span class="check-box" aria-hidden="true"><${Icon} name="check" size=${13} /></span>
    <span class="m-label">${m.label}</span>
    ${m.trained_on && html`<span class="chip" title=${m.trained_on}>${t(lang, "methods.trainedOn", { sc: scenarioLabel(m.trained_on) })}</span>`}
    ${m.kind === "dp" && m.cached === false && html`<span class="chip is-muted">${t(lang, "methods.dpCold")}</span>`}
    <span class="m-saved mono" title=${t(lang, "methods.savedHint")}>${fmtCost(m.saved_cost)}</span>
  </label>`;
}

function LearnedTable({ rows, draft, full, lang, scenario, onToggle }) {
  if (!rows.length) return html`<div class="m-empty">${t(lang, "methods.noMatch")}</div>`;
  return html`<table class="m-table">
    <thead><tr>
      <th class="col-check" />
      <th>${t(lang, "methods.col.algo")}</th>
      <th>${t(lang, "methods.col.tag")}</th>
      <th>${t(lang, "methods.col.trained")}</th>
      <th class="num">${t(lang, "methods.col.seed")}</th>
      <th class="num" title=${t(lang, "methods.savedHint")}>${t(lang, "methods.col.saved")}</th>
    </tr></thead>
    <tbody>${rows.map((m) => {
      const on = draft.includes(m.key);
      const disabled = !m.compatible || (!on && full);
      const why = !m.compatible ? reasonText(m.reason, lang) : !on && full ? t(lang, "methods.max", { max: MAX_LINES }) : m.key;
      return html`<tr key=${m.key} class=${`${on ? "is-on" : ""} ${disabled ? "is-disabled" : ""}`} title=${why}
        onClick=${() => !disabled && onToggle(m.key)}>
        <td class="col-check"><span class="check-box" aria-hidden="true"><${Icon} name="check" size=${13} /></span></td>
        <td>${m.algo}</td>
        <td><span class="tag-text">${m.tag}</span></td>
        <td>${m.trained_on ? html`<span class="chip" title=${m.trained_on}>${scenarioLabel(m.trained_on)}</span>` : html`<span class="muted">${t(lang, "methods.this")}</span>`}</td>
        <td class="num mono">${m.seed}</td>
        <td class="num mono">${fmtCost(m.saved_cost)}</td>
      </tr>`;
    })}</tbody>
  </table>`;
}

function Upload({ lang, onDone, onToast }) {
  const qRef = useRef(null);
  const cRef = useRef(null);
  const [names, setNames] = useState({ q: null, c: null });
  const [busy, setBusy] = useState(false);
  const go = async () => {
    const q = qRef.current.files[0];
    const c = cRef.current.files[0];
    if (!q || !c) return;
    setBusy(true);
    try {
      const entry = await uploadModel(q, c);
      onToast("ok", t(lang, "methods.upload.ok", { label: entry.label }));
      await onDone(entry);
    } catch (e) {
      onToast("error", t(lang, "methods.upload.bad", { detail: e.body?.detail || e.message }));
    } finally {
      setBusy(false);
    }
  };
  const file = (ref, key, label, accept) => html`<label class="file-input">
    <input type="file" class="sr-only" ref=${ref} accept=${accept}
      onChange=${(e) => setNames((n) => ({ ...n, [key]: e.target.files[0]?.name || null }))} />
    <span class="file-input-label">${label}</span>
    <span class=${`file-input-name mono ${names[key] ? "" : "muted"}`}>${names[key] || "—"}</span>
  </label>`;
  return html`<div class="upload">
    <div class="eyebrow">${t(lang, "methods.upload.title")}</div>
    ${file(qRef, "q", t(lang, "methods.upload.q"), ".pt")}
    ${file(cRef, "c", t(lang, "methods.upload.cfg"), ".json,application/json")}
    <button class="btn is-primary" disabled=${busy || !names.q || !names.c} onClick=${go}>
      <${Icon} name="upload" size=${16} />${busy ? t(lang, "methods.upload.busy") : t(lang, "methods.upload.go")}
    </button>
  </div>`;
}

export function MethodsDrawer({ open, catalog, selected, scenario, lang, onApply, onClose, onUploaded, onToast }) {
  const [draft, setDraft] = useState(selected || []);
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  useEffect(() => {
    if (open) setDraft(selected || []);
  }, [open, selected]);
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);
  const byKey = useMemo(() => Object.fromEntries(catalog.map((m) => [m.key, m])), [catalog]);
  const learned = useMemo(() => catalog.filter((m) => m.group === "learned"), [catalog]);
  if (!open) return null;

  const full = draft.length >= MAX_LINES;
  const toggle = (key) => setDraft((d) => (d.includes(key) ? d.filter((k) => k !== key) : d.length < MAX_LINES ? [...d, key] : d));
  const moveUp = (i) => setDraft((d) => { const x = [...d]; [x[i - 1], x[i]] = [x[i], x[i - 1]]; return x; });
  const nBad = learned.filter((m) => !m.compatible).length;
  const ql = query.trim().toLowerCase();
  const rows = learned
    .filter((m) => (showAll || m.compatible)
      && (!ql || `${m.label} ${m.algo} ${m.tag} ${m.trained_on || scenario} ${scenarioLabel(m.trained_on || scenario)} s${m.seed} ${m.key}`.toLowerCase().includes(ql)))
    .sort((a, b) => (b.compatible - a.compatible) || (!!a.trained_on - !!b.trained_on)
      || a.algo.localeCompare(b.algo) || String(a.tag).localeCompare(String(b.tag)) || a.seed - b.seed);
  const uploaded = catalog.filter((m) => m.group === "uploaded");
  const afterUpload = async (entry) => {
    const cat = await onUploaded(entry);
    const m = cat.find((x) => x.key === entry.key);
    if (m && m.compatible) setDraft((d) => (d.length < MAX_LINES && !d.includes(m.key) ? [...d, m.key] : d));
    setUploadOpen(false);
  };

  return html`<div class="sheet-wrap">
    <div class="scrim" onClick=${onClose} />
    <aside class="sheet" role="dialog" aria-label=${t(lang, "methods.title")}>
      <div class="sheet-head">
        <div>
          <div class="sheet-title">${t(lang, "methods.title")}</div>
          <div class="sheet-sub"><span class="sc-name" title=${scenario}>${scenarioLabel(scenario)}</span> · ${t(lang, "methods.hint")}</div>
        </div>
        <span class=${`count-chip mono ${full ? "is-full" : ""}`}>${t(lang, "methods.count", { n: draft.length, max: MAX_LINES })}</span>
        <button class="icon-btn" onClick=${onClose} aria-label=${t(lang, "methods.cancel")}><${Icon} name="x" /></button>
      </div>
      <div class="sheet-body">
        <section class="m-section">
          <div class="eyebrow">${t(lang, "methods.selected")}</div>
          ${draft.length ? html`<ol class="m-selected">${draft.map((k, i) => html`<li key=${k}>
            <span class="lane-swatch" style=${{ background: `var(--lane-${i + 1})` }} />
            <span class="lane-no mono">${i + 1}</span>
            <span class="m-label">${byKey[k]?.label || k}</span>
            ${i === 0 && html`<span class="chip">${t(lang, "methods.reference")}</span>`}
            <span class="grow" />
            ${i > 0 && html`<button class="icon-btn is-small" title=${t(lang, "methods.moveUp")} onClick=${() => moveUp(i)}>
              <${Icon} name="up" size=${16} /></button>`}
            <button class="icon-btn is-small" title=${t(lang, "methods.remove")} onClick=${() => toggle(k)}>
              <${Icon} name="x" size=${16} /></button>
          </li>`)}</ol>` : html`<div class="m-empty">${t(lang, "methods.none")}</div>`}
        </section>
        ${SIMPLE_GROUPS.map((g) => {
          const xs = catalog.filter((m) => m.group === g);
          return xs.length ? html`<section class="m-section" key=${g}>
            <div class="eyebrow">${t(lang, `methods.group.${g}`)}</div>
            ${xs.map((m) => html`<${CheckRow} key=${m.key} m=${m} on=${draft.includes(m.key)} full=${full} lang=${lang} onToggle=${toggle} />`)}
          </section>` : null;
        })}
        ${learned.length > 0 && html`<section class="m-section">
          <div class="eyebrow-row">
            <div class="eyebrow">${t(lang, "methods.group.learned")}</div>
            <span class="muted small">${t(lang, "methods.shown", { n: rows.length, total: learned.length })}</span>
          </div>
          <div class="search">
            <${Icon} name="search" size=${16} />
            <input type="search" value=${query} placeholder=${t(lang, "methods.search")} onInput=${(e) => setQuery(e.target.value)} />
          </div>
          <${LearnedTable} rows=${rows} draft=${draft} full=${full} lang=${lang} scenario=${scenario} onToggle=${toggle} />
          ${nBad > 0 && html`<button class="link-btn" onClick=${() => setShowAll(!showAll)}>
            ${showAll ? t(lang, "methods.hideIncompatible") : t(lang, "methods.showIncompatible", { n: nBad })}</button>`}
        </section>`}
        ${uploaded.length > 0 && html`<section class="m-section">
          <div class="eyebrow">${t(lang, "methods.group.uploaded")}</div>
          ${uploaded.map((m) => html`<${CheckRow} key=${m.key} m=${m} on=${draft.includes(m.key)} full=${full} lang=${lang} onToggle=${toggle} />`)}
        </section>`}
        <section class="m-section">
          ${uploadOpen ? html`<${Upload} lang=${lang} onDone=${afterUpload} onToast=${onToast} />`
            : html`<button class="btn is-dashed" onClick=${() => setUploadOpen(true)}>
                <${Icon} name="upload" size=${16} />${t(lang, "methods.upload")}</button>`}
        </section>
      </div>
      <div class="sheet-foot">
        <button class="btn" onClick=${onClose}>${t(lang, "methods.cancel")}</button>
        <button class="btn is-primary grow" disabled=${!draft.length} onClick=${() => onApply(draft)}>
          ${t(lang, "methods.apply", { n: draft.length })}
        </button>
      </div>
    </aside>
  </div>`;
}
