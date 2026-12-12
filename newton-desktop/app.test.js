"use strict";

const assert = require("node:assert/strict");
const {
  statusCell,
  promptCacheCell,
  showsReadAloud,
  readAloudFooterMarkup,
  messageNode,
} = require("./app.js");

function html(row) {
  return statusCell(row).html;
}

assert.match(html({ status: "ok" }), /status-ok/);
assert.doesNotMatch(html({ status: "ok" }), /status-bad|status-warn/);

const completed = html({ status: "completed" });
assert.match(completed, /status-ok/);
assert.match(completed, />ok</);
assert.doesNotMatch(completed, /status-warn/);

const failed = html({ status: "failed", error_kind: "backend_exited" });
assert.match(failed, /status-bad/);
assert.match(failed, /backend_exited/);

const userCancel = html({ status: "cancelled", cancel_reason: "user" });
assert.match(userCancel, /status-cancel/);
assert.doesNotMatch(userCancel, /status-bad/);
assert.match(userCancel, /Cancelled by you/);

const closed = html({ status: "cancelled", cancel_reason: "client_disconnect" });
assert.match(closed, /status-cancel/);
assert.match(closed, /Connection closed/);

const rejected = html({ status: "rejected", error_kind: "engine_off" });
assert.match(rejected, /status-warn/);
assert.match(rejected, /engine_off/);

assert.match(html({ status: "mystery" }), /status-warn/);
assert.match(html({ status: "mystery" }), /mystery/);
assert.match(html({ status: "unknown" }), /status-warn/);
assert.match(html({}), /status-warn/);

assert.equal(showsReadAloud({ role: "assistant" }), true);
assert.equal(showsReadAloud({ role: "user" }), false);
assert.equal(showsReadAloud(null), false);

const footer = readAloudFooterMarkup();
assert.match(footer, /class="msg-speak"/);
assert.match(footer, /aria-label="Read this answer aloud"/);
assert.match(footer, /<span aria-hidden="true">🔊<\/span> Read aloud/);
assert.match(footer, /type="button"/);
assert.doesNotMatch(footer, /disabled/);

function fakeElement(tag) {
  return {
    tag,
    children: [],
    dataset: {},
    className: "",
    innerHTML: "",
    append(...items) {
      this.children.push(...items);
    },
    appendChild(item) {
      this.children.push(item);
    },
    setAttribute() {},
    addEventListener() {},
    querySelector(selector) {
      return selector === ".msg-speak" ? { addEventListener() {} } : null;
    },
  };
}

const previousDocument = global.document;
global.document = {
  createElement: (tag) => fakeElement(tag),
  createTextNode: (text) => ({ text }),
};
const assistant = messageNode({ role: "assistant", content: "Hello" }, 0);
const user = messageNode({ role: "user", content: "Hello" }, 1);
if (previousDocument) global.document = previousDocument;
else delete global.document;

assert.equal(assistant.children.length, 3);
assert.equal(assistant.children[2].className, "msg-footer");
assert.match(assistant.children[2].innerHTML, /msg-speak/);
assert.equal(user.children.length, 2);

// A missing prompt-cache report is "not reported", never 0: a backend that
// does not declare the capability must not read as a cold cache.
assert.equal(promptCacheCell({ prompt_tokens_cached: null }), "not reported");
assert.equal(promptCacheCell({}), "not reported");
assert.equal(promptCacheCell({ prompt_tokens_cached: 0 }), "0");
assert.equal(promptCacheCell({ prompt_tokens_cached: 266 }), "266");

console.log("desktop badge and footer checks passed");
