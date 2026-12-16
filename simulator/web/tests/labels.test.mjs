import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { scenarioLabel } from "../js/labels.js";

// The same examples as tests/test_simulator_labels.py: the page and the server must name a scenario alike.
const examples = JSON.parse(readFileSync(new URL("./fixtures/labels.json", import.meta.url)));

test("scenario keys become display names", () => {
  for (const [key, label] of Object.entries(examples)) assert.equal(scenarioLabel(key), label, key);
});

test("a key that is not a scenario comes back as it is", () => {
  assert.equal(scenarioLabel(undefined), undefined);
  assert.equal(scenarioLabel(null), null);
  assert.equal(scenarioLabel("gp_K2_constructor"), "gp_K2_constructor");
});
