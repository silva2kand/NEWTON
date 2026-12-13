// Run with: node --test newton-desktop/engine-buttons.test.js
// No browser: the button decisions are pure functions over the status.
// These pins keep Unload and engine off two different buttons with two
// different endpoints; a refactor that maps them together fails here.
const test = require("node:test");
const assert = require("node:assert/strict");
const buttons = require("./engine-buttons.js");

test("unload posts to /v1/newton/unload", () => {
  const button = buttons.unloadButton({
    loaded_model: { id: 7, name: "a model" },
  });
  assert.equal(button.endpoint, "/v1/newton/unload");
  assert.equal(button.disabled, false);
});

test("engine-off posts to /v1/newton/engine/off", () => {
  const button = buttons.engineButton({ state: "on" });
  assert.equal(button.endpoint, "/v1/newton/engine/off");
  assert.equal(button.intent, "off");
  assert.equal(button.label, "Turn engine off");
  assert.equal(button.disabled, false);
});

test("unload disabled when loaded_model is null", () => {
  assert.equal(buttons.unloadButton({ loaded_model: null }).disabled, true);
  assert.equal(
    buttons.unloadButton({ loaded_model: { id: 7 } }).disabled,
    false
  );
});

test("engine-off disabled while state is stopping", () => {
  assert.equal(buttons.engineButton({ state: "stopping" }).disabled, true);
  assert.equal(buttons.engineButton({ state: "starting" }).disabled, true);
  // An unreachable newtond (state unknown/off) also disables the switch.
  assert.equal(buttons.engineButton({ state: "unknown" }).disabled, true);
  assert.equal(buttons.engineButton(null).disabled, true);
  // Off is a known rest state: the button offers engine on.
  const onOffer = buttons.engineButton({ state: "off" });
  assert.equal(onOffer.disabled, false);
  assert.equal(onOffer.endpoint, "/v1/newton/engine/on");
});
