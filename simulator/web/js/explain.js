// Words for decisions: action labels and the sentence a threshold rule fired. Pure, so node can test it.

const W = {
  en: { none: "Do nothing", replace: (c) => `Replace ${c}`, visit: "visit", too: "replaced too", failed: "failed",
        capped: "kept: replacement cap", below: (c, l, u) => `every level below θ_U (${c}: ${l} < ${u}) → no visit` },
  ko: { none: "조치 없음", replace: (c) => `${c} 교체`, visit: "방문", too: "함께 교체", failed: "고장",
        capped: "유지: 교체 상한", below: (c, l, u) => `모든 수준이 θ_U 미만 (${c}: ${l} < ${u}) → 방문 안 함` },
};
// Tree features (scripts/extract_rules.features). Binary ones read as a word, counts as whole numbers.
const FEATURES = {
  en: { own: "own level", others_max: "highest other level", others_mean: "mean other level",
        others_failed: "failed others", others_higher: "others worse off", to_switch: "intervals to the switch",
        own_failed: ["failed", "not failed"], peak: ["peak", "off-peak"],
        replace: "replace", keep: "keep", none: "no replace region matches" },
  ko: { own: "자기 수준", others_max: "다른 부품 최고 수준", others_mean: "다른 부품 평균 수준",
        others_failed: "고장 난 다른 부품", others_higher: "더 나쁜 다른 부품", to_switch: "전환까지 남은 구간",
        own_failed: ["고장", "정상"], peak: ["peak", "off-peak"],
        replace: "교체", keep: "유지", none: "교체 영역에 해당 없음" },
};
const COUNTS = new Set(["others_failed", "others_higher", "to_switch"]);
const words = (lang) => W[lang] || W.en;
const f2 = (x) => Number(x).toFixed(2);

/** "Do nothing" or "Replace C1+C3" for a 0/1 vector over the components. */
export function actionLabel(vec, lang = "en") {
  const on = vec.map((v, i) => (v ? `C${i + 1}` : null)).filter(Boolean);
  return on.length ? words(lang).replace(on.join("+")) : words(lang).none;
}

/** Why a threshold rule acted, e.g. "C1 ≥ θ_U (0.70) → visit; C2 ≥ θ_L (0.55) → replaced too". */
export function ruleSentence(e, lang = "en") {
  const w = words(lang);
  if (!e.visit) {
    let i = 0;
    e.levels.forEach((l, k) => { if (l > e.levels[i]) i = k; });
    return w.below(`C${i + 1}`, f2(e.levels[i]), f2(e.theta_U[i]));
  }
  const parts = [];
  e.reasons.forEach((r, i) => {
    const c = `C${i + 1}`;
    const upper = e.levels[i] >= e.theta_U[i];
    const cond = upper ? `${c} ≥ θ_U (${f2(e.theta_U[i])})` : `${c} ≥ θ_L (${f2(e.theta_L[i])})`;
    if (r === "failed") parts.push(`${c} ${w.failed} → ${w.visit}`);
    else if (r === "trigger") parts.push(`${cond} → ${w.visit}`);
    else if (r === "opportunistic") parts.push(`${cond} → ${w.too}`);
    else if (r === "capped") parts.push(`${cond} → ${w.capped}`);
  });
  return parts.join("; ");
}

function condition(name, lo, hi, F) {
  const label = F[name] ?? name;
  if (Array.isArray(label)) return lo != null ? label[0] : label[1];      // binary: (0.5, inf) is "yes"
  if (COUNTS.has(name)) {                                                 // whole numbers: lo < v <= hi
    const a = lo != null ? Math.floor(lo) + 1 : null;
    const b = hi != null ? Math.floor(hi) : null;
    if (a != null && b != null) return a === b ? `${label} = ${a}` : `${a} ≤ ${label} ≤ ${b}`;
    return a != null ? `${label} ≥ ${a}` : `${label} ≤ ${b}`;
  }
  if (lo != null && hi != null) return `${f2(lo)} < ${label} ≤ ${f2(hi)}`;
  return lo != null ? `${label} > ${f2(lo)}` : `${label} ≤ ${f2(hi)}`;
}

/** Component i of a tree decision in words: the "replace when" box it falls in, and what happened. */
export function treeSentence(comp, i, lang = "en") {
  const F = FEATURES[lang] || FEATURES.en;
  const c = `C${i + 1}`;
  if (!comp.box) {
    if (comp.replace && comp.features.own_failed) return `${c}: ${F.own_failed[0]} → ${F.replace}`;
    return `${c}: ${F.none} → ${comp.replace ? F.replace : F.keep}`;
  }
  const conds = Object.entries(comp.box).map(([k, [lo, hi]]) => condition(k, lo, hi, F)).join(", ");
  return `${c}: ${conds} → ${comp.replace ? F.replace : words(lang).capped}`;
}

/** Bars for a Q or DP decision: each action's expected cost above the chosen one's, and per objective for
    Multi-Critic (negative = this action would cost less on that objective). */
export function qRows(e, lang = "en") {
  const ci = e.actions.findIndex((r) => r.a === e.chosen);
  const base = e.actions[ci].cost;
  const per = e.per_objective || null;
  return e.actions.map((r, i) => ({
    a: r.a, label: actionLabel(r.vec, lang), cost: r.cost, extra: r.cost - base, chosen: r.a === e.chosen,
    parts: per ? Object.fromEntries(Object.entries(per).map(([k, v]) => [k, v[i] - v[ci]])) : null,
  }));
}

const LEARNED = ["dqn", "multicritic", "tabular"];

/** The line the Explain panel shows: the picked tab if it still exists, else the focused line, else the first
 *  learned one, else line 1. A pick from before a methods change can point past the new lines. */
export function explainLane(pick, lanes, focusLane) {
  if (pick != null && pick < lanes.length) return pick;
  if (focusLane != null && focusLane < lanes.length) return focusLane;
  const i = lanes.findIndex((l) => LEARNED.includes(l.kind));
  return i >= 0 ? i : 0;
}
