// The view's state in the query string, so a presenter can bookmark a scene. Pure: no DOM access.
// Keys: preset, sc, m (comma-separated method keys), seed, t, theme, lang, mode, explain, autoplay, cost (gap|total).

const THEMES = ["dark", "light"];
const LANGS = ["en", "ko"];
const MODES = ["live", "batch"];
export const COST_VIEWS = ["gap", "total"];
const BOOL = { 0: false, 1: true };

/** Partial state read from a query string; values that are not valid are dropped. */
export function readState(search) {
  const q = new URLSearchParams(search || "");
  const get = (k) => {
    const v = q.get(k);
    return v === null || v === "" ? null : v;
  };
  const s = {};
  if (get("preset")) s.preset = get("preset");
  if (get("sc")) s.scenario = get("sc");
  if (get("m")) {
    const m = get("m").split(",").filter(Boolean);
    if (m.length) s.methods = m;
  }
  if (get("seed") !== null && /^\d+$/.test(get("seed"))) s.seed = Number(get("seed"));
  if (get("t") !== null && /^\d+(\.\d+)?$/.test(get("t"))) s.t = Number(get("t"));
  if (THEMES.includes(get("theme"))) s.theme = get("theme");
  if (LANGS.includes(get("lang"))) s.lang = get("lang");
  if (MODES.includes(get("mode"))) s.mode = get("mode");
  if (get("explain") in BOOL) s.explainOpen = BOOL[get("explain")];
  if (get("autoplay") in BOOL) s.autoplay = BOOL[get("autoplay")];
  if (COST_VIEWS.includes(get("cost"))) s.costView = get("cost");
  return s;
}

const enc = (v) => encodeURIComponent(v).replace(/%3A/g, ":").replace(/%2C/g, ",").replace(/%40/g, "@");

/** Query string ("?a=b&…", or "" when empty) for the given state; only the keys that are set. */
export function writeState(s) {
  const parts = [];
  const put = (k, v) => parts.push(`${k}=${enc(v)}`);
  if (s.preset) put("preset", s.preset);
  if (s.scenario) put("sc", s.scenario);
  if (s.methods?.length) put("m", s.methods.join(","));
  if (Number.isInteger(s.seed)) put("seed", String(s.seed));
  if (typeof s.t === "number" && Number.isFinite(s.t)) put("t", String(Math.round(s.t * 1000) / 1000));
  if (THEMES.includes(s.theme)) put("theme", s.theme);
  if (LANGS.includes(s.lang)) put("lang", s.lang);
  if (MODES.includes(s.mode)) put("mode", s.mode);
  if (typeof s.explainOpen === "boolean") put("explain", s.explainOpen ? "1" : "0");
  if (typeof s.autoplay === "boolean") put("autoplay", s.autoplay ? "1" : "0");
  if (COST_VIEWS.includes(s.costView)) put("cost", s.costView);
  return parts.length ? `?${parts.join("&")}` : "";
}
