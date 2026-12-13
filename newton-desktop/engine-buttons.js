// Pure decisions for the two engine buttons. No DOM access: the Node test
// pins the endpoints and the disabled rules, and the browser loads this file
// before app.js. One refactor-proof rule lives here: Unload and engine off
// are two different buttons with two different endpoints, and a status the
// panel cannot read disables both.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.EngineButtons = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const UNLOAD_ENDPOINT = "/v1/newton/unload";

  // The switch posts to the engine endpoint the current state names: on
  // turns off, anything else offers on. A transition (starting/stopping) or
  // an unreachable newtond disables it.
  function engineButton(status) {
    const state = status && status.state;
    const transition = state === "starting" || state === "stopping";
    const known = state === "on" || state === "off";
    const intent = state === "on" ? "off" : "on";
    return {
      label: state === "on" ? "Turn engine off" : "Turn engine on",
      intent,
      endpoint: `/v1/newton/engine/${intent}`,
      disabled: transition || !known,
    };
  }

  // Unload frees the model but leaves the engine process running; it is
  // disabled when nothing is loaded. It never posts to the engine endpoint.
  function unloadButton(status) {
    const loaded = Boolean(status && status.loaded_model);
    return {
      endpoint: UNLOAD_ENDPOINT,
      disabled: !loaded,
    };
  }

  return { engineButton, unloadButton, UNLOAD_ENDPOINT };
});
