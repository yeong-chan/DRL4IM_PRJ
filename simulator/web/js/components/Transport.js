// Player bar on the stage: back to start, step, play/pause, scrub, speed and "pause at decisions".
import { html } from "../html.js";
import { t } from "../i18n.js";
import { Icon } from "../icons.js";
import { locate } from "../player.js";

export const SPEEDS = [0.5, 1, 2, 4, 8, 16];

export function Transport({ s, a, n }) {
  const lang = s.lang;
  const j = Math.min(n, Math.floor(s.t + 1e-9));
  const pct = n ? (100 * s.t) / n : 0;
  // Where in the interval: the inspection phase, then the hours since it (what a frame step moves).
  const here = s.episode && s.t < n ? locate(s.episode, s.t) : null;
  const sub = !here ? "" : here.phase === "decide" ? t(lang, "transport.inspecting") : `+${here.s.toFixed(1)} h`;
  return html`<div class="transport" role="toolbar" aria-label=${t(lang, "transport.label")}>
    <button class="icon-btn" onClick=${a.toStart} title=${t(lang, "transport.start")}><${Icon} name="first" /></button>
    <button class="icon-btn" onClick=${() => a.step(-1)} title=${t(lang, "transport.prev")}><${Icon} name="prev" /></button>
    <button class="icon-btn is-play" onClick=${a.togglePlay} title=${t(lang, s.playing ? "transport.pause" : "transport.play")}
      aria-label=${t(lang, s.playing ? "transport.pause" : "transport.play")}>
      <${Icon} name=${s.playing ? "pause" : "play"} fill=${true} />
    </button>
    <button class="icon-btn" onClick=${() => a.step(1)} title=${t(lang, "transport.next")}><${Icon} name="next" /></button>
    <input type="range" class="scrub" min="0" max=${n} step="0.01" value=${s.t} aria-label=${t(lang, "transport.scrub")}
      style=${{ "--p": `${pct.toFixed(2)}%` }} onInput=${(e) => a.seek(Number(e.target.value))} />
    <span class="clock" title=${t(lang, "transport.clockHint")}>
      <span class="mono">${j}</span><span class="muted mono"> / ${n}</span>
      <span class="clock-sub mono" title=${t(lang, "transport.subHint")}>${sub}</span>
    </span>
    <button class="speed mono" onClick=${a.cycleSpeed} title=${t(lang, "transport.speed")}>${s.speed}×</button>
    <button class=${`chip-btn ${s.pauseOnDecision ? "is-on" : ""}`} onClick=${a.togglePauseOnDecision}
      aria-pressed=${s.pauseOnDecision} title=${t(lang, "transport.pauseHint")}>
      <${Icon} name="pause" size=${14} />${t(lang, "transport.pauseOnDecision")}
    </button>
  </div>`;
}
