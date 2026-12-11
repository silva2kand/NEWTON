// Run with: node --test newton-desktop/catalog-panel.test.js
// No browser: the panel is pure text plus the data-status attribute.
// These text checks are intentionally exact. Update both this file and the
// panel when wording changes; do not soften them to substrings.
const test = require("node:test");
const assert = require("node:assert/strict");
const panel = require("./catalog-panel.js");

function text(html) {
  return html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}

function run(overrides) {
  return {
    status: "complete",
    candidates_seen: 2,
    candidates_written: 2,
    skipped: [],
    failed: [],
    page_error: null,
    no_fit: 0,
    truncated_reason: null,
    resume: "no_resume_claim",
    ...overrides,
  };
}

test("no run yet", () => {
  assert.equal(
    text(panel.catalogRunHtml(null)),
    "No discovery run yet. Click Discover to start one."
  );
});

test("complete run", () => {
  const html = panel.catalogRunHtml(run({}));
  assert.match(html, /data-status="complete"/);
  assert.equal(
    text(html),
    "Complete run 2 seen = 2 added + 0 skipped + 0 failed All candidates were read and stored."
  );
});

test("partial run with a no-fit subset and a resume", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "partial",
      candidates_seen: 4,
      candidates_written: 4,
      no_fit: 3,
      resume: "resume",
    })
  );
  assert.match(html, /data-status="partial"/);
  assert.equal(
    text(html),
    "Partial run 4 seen = 4 added + 0 skipped + 0 failed 3 of 4 added do not fit this PC The next Discover continues from this point."
  );
});

test("failed run with typed reasons", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "failed",
      candidates_written: 0,
      failed: [
        { repo_id: "Qwen/Broken-GGUF", kind: "hub_status" },
        { repo_id: "Qwen/Decode-GGUF", kind: "decode" },
      ],
      resume: "no_resume_point",
    })
  );
  assert.match(html, /data-status="failed"/);
  assert.equal(
    text(html),
    "Failed run 2 seen = 0 added + 0 skipped + 2 failed No resume point stored. The next Discover starts over. 2 candidates could not be read: Hub returned an error (1), response would not decode (1) Qwen/Broken-GGUF — Hub returned an error Qwen/Decode-GGUF — response would not decode"
  );
});

test("page error stays out of the counters", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "failed",
      candidates_seen: 0,
      candidates_written: 0,
      page_error: "hub_unreachable",
      resume: "no_resume_point",
    })
  );
  assert.equal(
    text(html),
    "Failed run 0 seen = 0 added + 0 skipped + 0 failed The Hub page failed: Hub unreachable. No resume point stored. The next Discover starts over."
  );
});

test("a rate-limit stop does not repeat the page error", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "partial",
      candidates_seen: 2,
      candidates_written: 2,
      truncated_reason: "rate_limited",
      page_error: "rate_limited",
      resume: "resume",
    })
  );
  assert.equal(
    text(html),
    "Partial run 2 seen = 2 added + 0 skipped + 0 failed The Hub rate-limited the run. The next Discover continues from this point."
  );
});

test("typed skip reasons with counts and rows", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "partial",
      candidates_seen: 3,
      candidates_written: 1,
      skipped: [
        { repo_id: "Qwen/A-GGUF", reason: "incomplete_artifact" },
        { repo_id: "Qwen/B-GGUF", reason: "incomplete_artifact" },
        { repo_id: "Qwen/C-GGUF", reason: "budget_full" },
      ],
      resume: "no_resume_point",
    })
  );
  assert.equal(
    text(html),
    "Partial run 3 seen = 1 added + 3 skipped + 0 failed No resume point stored. The next Discover starts over. 3 candidates skipped: incomplete artifact (2), catalog is full (1) Qwen/A-GGUF — incomplete artifact Qwen/B-GGUF — incomplete artifact Qwen/C-GGUF — catalog is full"
  );
  // The text stays the same if the collapsible section or rows are lost.
  assert.equal((html.match(/<details class="catalog-run-details">/g) || []).length, 1);
  assert.equal((html.match(/class="catalog-run-row"/g) || []).length, 3);
});

test("embedding skips get their own label", () => {
  const html = panel.catalogRunHtml(
    run({
      status: "partial",
      candidates_seen: 2,
      candidates_written: 0,
      skipped: [
        {
          repo_id: "Qwen/Qwen3-Embedding-0.6B-GGUF",
          reason: "embedding_model_not_chat_compatible",
        },
        {
          repo_id: "Qwen/Qwen3-Embedding-8B-GGUF",
          reason: "embedding_model_not_chat_compatible",
        },
      ],
      resume: "no_resume_point",
    })
  );
  assert.equal(
    text(html),
    "Partial run 2 seen = 0 added + 2 skipped + 0 failed No resume point stored. The next Discover starts over. 2 candidates skipped: embedding model, not chat-compatible (2) Qwen/Qwen3-Embedding-0.6B-GGUF — embedding model, not chat-compatible Qwen/Qwen3-Embedding-8B-GGUF — embedding model, not chat-compatible"
  );
});

test("no-fit note names the RAM and VRAM kinds", () => {
  const entry = { fit_verdict: "no_fit", estimated_weight_bytes: 31e9 };
  assert.equal(
    panel.catalogFitNote(entry, {
      ram_budget_bytes: 16e9,
      vram_budget_bytes: 10e9,
      vram_kind: "free",
    }),
    "needs 31 GB, snapshot had 16 GB free RAM + 10 GB free VRAM"
  );
  assert.equal(
    panel.catalogFitNote(entry, {
      ram_budget_bytes: 16e9,
      vram_budget_bytes: 10e9,
      vram_kind: "usable_cap",
      vram_cap_source: "user_set",
    }),
    "needs 31 GB, snapshot had 16 GB free RAM + 10 GB usable VRAM (user cap)"
  );
  assert.equal(
    panel.catalogFitNote(entry, {
      ram_budget_bytes: 16e9,
      vram_budget_bytes: 10e9,
    }),
    "needs 31 GB, snapshot had 16 GB free RAM"
  );
});

test("fit note follows the run snapshot", () => {
  const entry = { fit_verdict: "no_fit", estimated_weight_bytes: 31e9 };
  assert.match(
    panel.catalogFitNote(entry, { ram_budget_bytes: 16e9, vram_budget_bytes: null }),
    /16 GB/
  );
  assert.match(
    panel.catalogFitNote(entry, { ram_budget_bytes: 8e9, vram_budget_bytes: null }),
    /8 GB/
  );
  assert.equal(
    panel.catalogFitNote({ fit_verdict: "clean" }, null),
    "predicted to fit; verified at import"
  );
  assert.equal(
    panel.catalogFitNote({ fit_verdict: "unknown" }, null),
    "fit not checked: no hardware snapshot"
  );
});

test("marginal is a warning, not a no-fit", () => {
  assert.equal(
    panel.catalogFitNote({ fit_verdict: "marginal", estimated_weight_bytes: 31e9 }, null),
    "predicted to fit, but marginal: may be slow at load"
  );
});

test("marginal rows get their own run line", () => {
  const html = panel.catalogRunHtml(
    run({ marginal: 6, candidates_written: 64, candidates_seen: 64 })
  );
  assert.match(html, /6 of 64 added are marginal/);
});

test("a historical run names its fit basis", () => {
  const html = panel.catalogRunHtml(run({ fit_basis_version: 2 }));
  assert.match(text(html), /Computed under fit basis v2\./);
});

test("resume codes drive the note", () => {
  assert.equal(
    text(
      panel.catalogRunHtml(
        run({
          status: "partial",
          truncated_reason: "max_pages",
          resume: "resume",
        })
      )
    ),
    "Partial run 2 seen = 2 added + 0 skipped + 0 failed Stopped at the page limit. The next Discover continues from this point."
  );
  assert.equal(
    text(
      panel.catalogRunHtml(
        run({
          status: "partial",
          truncated_reason: "max_pages",
          resume: "no_resume_point",
        })
      )
    ),
    "Partial run 2 seen = 2 added + 0 skipped + 0 failed Stopped at the page limit. No resume point stored. The next Discover starts over."
  );
});
