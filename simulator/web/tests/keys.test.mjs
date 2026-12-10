import { test } from "node:test";
import assert from "node:assert/strict";
import { KEY_HELP, isTextField, keyCommand } from "../js/keys.js";
import { STRINGS } from "../js/i18n.js";

const k = (key, extra = {}) => keyCommand({ key, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, ...extra });

test("presenter keys map to commands", () => {
  assert.deepEqual(k(" "), { cmd: "play" });
  assert.deepEqual(k("ArrowRight"), { cmd: "step", arg: 1 });
  assert.deepEqual(k("ArrowLeft"), { cmd: "step", arg: -1 });
  assert.deepEqual(k("ArrowRight", { shiftKey: true }), { cmd: "step", arg: 10 });
  assert.deepEqual(k("ArrowLeft", { shiftKey: true }), { cmd: "step", arg: -10 });
  assert.deepEqual(k("2"), { cmd: "scene", arg: "2" });
  for (const [key, cmd] of [["e", "explain"], ["E", "explain"], ["b", "batch"], ["t", "theme"], ["l", "lang"],
                            ["f", "fullscreen"], ["m", "methods"], ["g", "guide"], ["?", "help"], ["Escape", "close"]])
    assert.deepEqual(k(key, { shiftKey: key === "?" || key === "E" }), { cmd }, key);
});

test("Ctrl+arrows and , . step one animation frame", () => {
  assert.deepEqual(k("ArrowRight", { ctrlKey: true }), { cmd: "frame", arg: 1 });
  assert.deepEqual(k("ArrowLeft", { ctrlKey: true }), { cmd: "frame", arg: -1 });
  assert.deepEqual(k("."), { cmd: "frame", arg: 1 });
  assert.deepEqual(k(","), { cmd: "frame", arg: -1 });
  assert.equal(k("ArrowRight", { ctrlKey: true, inField: true }), null);   // a text field keeps its word jumps
  assert.equal(k("ArrowRight", { ctrlKey: true, altKey: true }), null);
  assert.equal(k("ArrowRight", { metaKey: true }), null);
});

test("every row of the key list has its text in both languages", () => {
  for (const [, what] of KEY_HELP) assert.ok(STRINGS.en[what] && STRINGS.ko[what], what);
});

test("keys are left alone with modifiers, in text fields and for anything else", () => {
  assert.equal(k("t", { ctrlKey: true }), null);
  assert.equal(k("r", { metaKey: true }), null);
  assert.equal(k("ArrowRight", { altKey: true }), null);
  assert.equal(k("e", { inField: true }), null);
  assert.equal(k(" ", { inField: true }), null);
  assert.deepEqual(k("Escape", { inField: true }), { cmd: "close" });
  assert.equal(k("x"), null);
  assert.equal(k("4"), null);
});

test("only text entry counts as a field: the scrub slider keeps the presenter keys", () => {
  assert.equal(isTextField({ tagName: "INPUT", type: "range" }), false);
  assert.equal(isTextField({ tagName: "INPUT", type: "checkbox" }), false);
  assert.equal(isTextField({ tagName: "BUTTON" }), false);
  assert.equal(isTextField({ tagName: "INPUT", type: "text" }), true);
  assert.equal(isTextField({ tagName: "INPUT", type: "search" }), true);
  assert.equal(isTextField({ tagName: "TEXTAREA" }), true);
  assert.equal(isTextField({ tagName: "SELECT" }), true);
  assert.equal(isTextField({ tagName: "DIV", isContentEditable: true }), true);
  assert.equal(isTextField(null), false);
});
