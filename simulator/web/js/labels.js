// Display names of scenarios: gp_K2s_cal4_rt4 -> "GP-2B · calendar ×4 · stop 4". Pure: no DOM access.
// The scenario key stays the identifier (API, URL, result folders); this is only what the screen shows.
// simulator/labels.py holds the same rules for labels built on the server.
//
// Machine: <process>-<components><letter>. CPP: A = independent shocks, B = shared shocks.
// GP: A = the paper's wear rates, B = slow wear with a set-up cost, F = a cell of the E11 factorial.
// Conditions follow, separated by " · ".

const SEP = " · ";
const MACHINE = /^(cpp_[AB]|gp_K\d+s?|f\d+)(?:_(.+))?$/;
const FIXED = { joint: "joint $60", fr: "forced repair", vol200: "variance ×2", one200: "one component ×2" };
const times = (pct) => `×${Number(pct) / 100}`;
const PATTERNS = [
  [/^cap(\d+)$/, (m) => [`cap ${m[1]}`]],
  [/^cal(\d+)$/, (m) => [`calendar ×${m[1]}`]],
  [/^rt(\d+)$/, (m) => [`stop ${m[1]}`]],
  [/^tau(\d+)$/, (m) => [`τ ${m[1]}`]],
  [/^eta(\d+)$/, (m) => [`step 0.${m[1]}`]],
  [/^n(\d+)$/, (m) => [`noise ${m[1]}%`]],
  [/^n(\d+)h(\d+)$/, (m) => [`noise ${m[1]}%`, `${m[2]} readings`]],
  [/^rate(\d+)$/, (m) => [`wear ${times(m[1])}`]],
  [/^shared(\d+)$/, (m) => [`shared ${times(m[1])}`]],
];

function machine(base) {
  if (base.startsWith("cpp_")) return `CPP-2${base.slice(-1)}`;
  if (base.startsWith("f")) return `GP-${base.slice(1)}F`;
  const slow = base.endsWith("s");
  return `GP-${base.slice(4, slow ? -1 : undefined)}${slow ? "B" : "A"}`;
}

/** The display name of a scenario key; a key this does not understand comes back as it is. */
export function scenarioLabel(name) {
  const m = MACHINE.exec(name || "");
  if (!m) return name;
  const [, base, rest] = m;
  const tokens = rest ? rest.split("_") : [];
  if (base.startsWith("f")) {   // E11: the six factor levels, as they are
    return tokens.length === 1 && /^[01]{6}$/.test(tokens[0]) ? [machine(base), ...tokens].join(SEP) : name;
  }
  const parts = [machine(base)];
  for (const tok of tokens) {
    if (tok === "blind" && parts[parts.length - 1].startsWith("calendar")) {
      parts[parts.length - 1] = `hidden ${parts[parts.length - 1]}`;
      continue;
    }
    if (Object.hasOwn(FIXED, tok)) { parts.push(FIXED[tok]); continue; }
    const rule = PATTERNS.find(([re]) => re.test(tok));
    if (!rule) return name;
    parts.push(...rule[1](rule[0].exec(tok)));
  }
  return parts.join(SEP);
}
