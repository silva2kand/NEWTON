// Run with: node --test newton-desktop/model-table.test.js
// No browser: the model table's honesty wording is pure text plus the
// data-status classes. Update both this file and the module when wording
// changes; do not soften them to substrings.
const test = require("node:test");
const assert = require("node:assert/strict");
const table = require("./model-table.js");

const shared = {
  measured_at: 1_765_603_200,
  free_bytes: 346 * 1024 * 1024,
  error: null,
  escapeHtml: (value) => String(value ?? ""),
  formatBytes: (bytes) => `${bytes} B`,
};

const row = { id: 3, context_length: 1_048_576 };

// The trained context must stay out of the visible text; the tooltip is
// allowed to carry it.
function visible(html) {
  return html.replace(/ title="[^"]*"/g, "");
}

test("fits-here is primary and the trained context rides in the tooltip", () => {
  const cell = table.fitVerdictHtml(
    row,
    { fits: "fits", ctx: 5155, kv_kind: "F16" },
    shared
  );
  assert.match(cell.html, /fits here ~5,155/);
  assert.doesNotMatch(visible(cell.html), /1,048,576/);
  assert.match(cell.html, /class="fit fit-ok"/);
  assert.match(cell.html, /trained 1,048,576/);
  assert.doesNotMatch(visible(cell.html), /1,048,576/);
});

test("does not fit is red and carries the arithmetic in the tooltip", () => {
  const cell = table.fitVerdictHtml(
    row,
    { fits: "weights_do_not_fit", weights_bytes: 18, usable_vram_bytes: 13 },
    shared
  );
  assert.match(cell.html, /class="fit fit-no"/);
  assert.match(cell.html, /does not fit/);
  assert.match(cell.html, /weights 18 B > usable 13 B/);
  assert.match(cell.html, /trained 1,048,576/);
});

test("no reading says unknown or measuring, never a trained number", () => {
  const measuring = table.fitVerdictHtml(row, null, shared);
  assert.match(measuring.html, /measuring…/);
  assert.doesNotMatch(visible(measuring.html), /1,048,576/);
  const unknown = table.fitVerdictHtml(
    row,
    { fits: "unknown", reason: "no hardware reading" },
    shared
  );
  assert.match(unknown.html, /class="fit fit-unknown"/);
  assert.match(unknown.html, /unknown/);
  const failed = table.fitVerdictHtml(row, null, { ...shared, error: "probe failed" });
  assert.match(failed.html, /unknown, probe failed/);
  assert.doesNotMatch(visible(failed.html), /1,048,576/);
});

test("the archive dialog says both sentences", () => {
  assert.match(table.ARCHIVE_DIALOG_NOTICE, /in-flight runs continue and finish/);
  assert.match(
    table.ARCHIVE_DIALOG_NOTICE,
    /stays loaded and serves until you unload it, and only then leaves the data list/
  );
});

test("the archive reason kinds cover every typed variant", () => {
  const kinds = table.ARCHIVE_KINDS.map((kind) => kind.value).sort();
  assert.deepEqual(kinds, [
    "does_not_fit_hardware",
    "internal_fixture",
    "other",
    "superseded",
    "temporarily_unavailable",
    "user_requested",
  ]);
});

test("archive reason text names the kind and keeps the arithmetic", () => {
  const reason = table.archiveReasonText(
    {
      kind: "does_not_fit_hardware",
      weights_bytes: 18 * 1024 ** 3,
      usable_vram_bytes: 13.4 * 1024 ** 3,
      measured_at: 1_765_603_200,
    },
    (value) => String(value ?? "")
  );
  assert.match(reason.html, /does not fit hardware/);
  assert.match(reason.html, /weights 18.00 GiB vs usable 13.40 GiB/);
  assert.equal(
    table.archiveReasonText({ kind: "internal_fixture" }, String),
    "internal fixture"
  );
  assert.equal(
    table.archiveReasonText({ kind: "user_requested" }, String),
    "retired by operator"
  );
  const busy = table.archiveReasonText(
    { kind: "temporarily_unavailable" },
    String
  );
  assert.match(busy.html, /nothing unarchives this automatically/);
});

test("the verdicts re-read at most every 5 seconds", () => {
  assert.equal(table.VERDICT_MIN_INTERVAL_MS, 5000);
  assert.equal(table.fitsFetchDue(0, 4999), false);
  assert.equal(table.fitsFetchDue(0, 5000), true);
  assert.equal(table.fitsFetchDue(1000, 5999), false);
  assert.equal(table.fitsFetchDue(1000, 6001), true);
});
