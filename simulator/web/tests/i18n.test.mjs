import test from "node:test";
import assert from "node:assert/strict";
import { STRINGS, reasonText, t } from "../js/i18n.js";

test("every English key has a Korean string", () => {
  for (const k of Object.keys(STRINGS.en)) assert.ok(STRINGS.ko[k], k);
});

test("no Korean inside formulas", () => {
  for (const [k, v] of Object.entries(STRINGS.ko)) if (k.startsWith("formula.")) assert.ok(!/[가-힣]/.test(v), k);
});

test("t fills variables and falls back to English, then to the key", () => {
  assert.equal(t("en", "dp.solving", { sc: "cpp_A" }), STRINGS.en["dp.solving"].replace("{sc}", "cpp_A"));
  assert.ok(!t("ko", "dp.solving", { sc: "cpp_A" }).includes("{sc}"));
  assert.equal(t("xx", "app.title"), STRINGS.en["app.title"]);
  assert.equal(t("en", "no.such.key"), "no.such.key");
});

test("the cap reason reads as a sentence in both languages", () => {
  for (const lang of ["en", "ko"]) {
    const s = reasonText("cap", lang);
    assert.ok(!s.includes("methods.reason") && !s.includes(": cap"), s);
  }
});
