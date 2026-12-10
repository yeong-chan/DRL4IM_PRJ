// Presenter keys: which command a key press means. Pure, so node can test it; app.js runs the commands.

const LETTERS = { e: "explain", b: "batch", t: "theme", l: "lang", f: "fullscreen", m: "methods", g: "guide" };

/** The command for a keydown, or null to let the browser have it. e: {key, shiftKey, ctrlKey, metaKey, altKey, inField}. */
const NOT_TEXT = ["range", "checkbox", "radio", "button", "submit", "reset", "color", "file"];

/** Does typing into this element belong to it? Text entry does; the scrub slider, checkboxes and buttons do not,
 *  so the presenter keys still work after one of them was clicked. */
export function isTextField(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  if (el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
  return el.tagName === "INPUT" && !NOT_TEXT.includes((el.type || "text").toLowerCase());
}

export function keyCommand(e) {
  if (e.key === "Escape") return { cmd: "close" };
  if (e.inField || e.metaKey || e.altKey) return null;
  if (e.ctrlKey) return e.key === "ArrowRight" || e.key === "ArrowLeft" ? { cmd: "frame", arg: e.key === "ArrowRight" ? 1 : -1 } : null;
  if (e.key === "." || e.key === ",") return { cmd: "frame", arg: e.key === "." ? 1 : -1 };
  if (e.key === " ") return { cmd: "play" };
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") return { cmd: "step", arg: (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1) };
  if (e.key === "1" || e.key === "2" || e.key === "3") return { cmd: "scene", arg: e.key };
  if (e.key === "?") return { cmd: "help" };
  const cmd = LETTERS[e.key.toLowerCase()];
  return cmd ? { cmd } : null;
}

/** Rows of the help overlay: keys, then the i18n key of what they do. */
export const KEY_HELP = [
  [["Space"], "keys.play"], [["←", "→"], "keys.step"], [["Shift", "← →"], "keys.step10"],
  [["Ctrl", "← →"], "keys.frame"], [[",", "."], "keys.frame"], [["1", "2", "3"], "keys.scenes"],
  [["E"], "keys.explain"], [["B"], "keys.batch"], [["M"], "keys.methods"], [["G"], "keys.guide"], [["T"], "keys.theme"], [["L"], "keys.lang"],
  [["F"], "keys.fullscreen"], [["?"], "keys.help"], [["Esc"], "keys.close"],
];
