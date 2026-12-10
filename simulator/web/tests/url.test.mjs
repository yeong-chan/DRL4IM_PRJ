import test from "node:test";
import assert from "node:assert/strict";
import { readState, writeState } from "../js/url.js";

test("state round-trips through the URL", () => {
  const s = { preset: "scene2", scenario: "gp_K2s_cal8", methods: ["dp:finite", "rule:blind"], seed: 10003,
              theme: "light", lang: "ko", mode: "live", explainOpen: true, costView: "total" };
  assert.deepEqual(readState(writeState(s)), s);
});

test("bad values are dropped, not guessed", () => {
  assert.deepEqual(readState("?theme=pink&lang=fr&seed=abc&mode=x&explain=2&cost=log"), {});
  assert.deepEqual(readState(""), {});
});

test("method keys with colons and @ survive", () => {
  const s = { methods: ["rule:blind@gp_K4", "tree:2:dp-finite_gp_K2s_cal8", "run:ddqn-v2_cpp_A_s0"], t: 37.5, autoplay: true };
  assert.deepEqual(readState(writeState(s)), s);
});
