// Pure decisions for the model table's honesty columns. No DOM access: the
// Node test pins the wording and the throttle rule, and the browser loads
// this file before app.js.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.ModelTable = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // The panel re-reads the batch verdicts at most every 5 seconds, and the
  // explicit Refresh verdicts button forces a fresh probe.
  const VERDICT_MIN_INTERVAL_MS = 5000;

  function fitsFetchDue(lastFetchedAt, now) {
    return now - lastFetchedAt >= VERDICT_MIN_INTERVAL_MS;
  }

  // fits-here is the fact the user will quote; the trained context is
  // metadata and rides in the tooltip. "does not fit" is red; no reading is
  // grey and says so, never a guess.
  function fitVerdictHtml(row, verdict, shared) {
    const trained = row.context_length
      ? `trained ${Number(row.context_length).toLocaleString("en-US")}`
      : "trained —";
    const measured = shared.measured_at
      ? new Date(shared.measured_at * 1000).toLocaleTimeString()
      : "";
    const escape = shared.escapeHtml;
    if (shared.error) {
      return {
        html: `<span class="fit fit-unknown" title="${escape(shared.error)}">unknown, ${escape(shared.error)}</span>`,
      };
    }
    if (!verdict) {
      return { html: `<span class="fit fit-unknown" title="${escape(trained)}">measuring…</span>` };
    }
    if (verdict.fits === "fits") {
      return {
        html: `<span class="fit fit-ok" title="${escape(trained)} · measured ${escape(measured)} · free ${escape(shared.formatBytes(shared.free_bytes))}">fits here ~${Number(verdict.ctx).toLocaleString("en-US")}</span>`,
      };
    }
    if (verdict.fits === "weights_do_not_fit") {
      return {
        html: `<span class="fit fit-no" title="${escape(trained)} · weights ${escape(shared.formatBytes(verdict.weights_bytes))} > usable ${escape(shared.formatBytes(verdict.usable_vram_bytes))}">does not fit</span>`,
      };
    }
    return {
      html: `<span class="fit fit-unknown" title="${escape(trained)} · ${escape(verdict.reason || "")}">unknown</span>`,
    };
  }

  const ARCHIVE_DIALOG_NOTICE =
    "Archive is retirement, not termination: in-flight runs continue and finish. " +
    "The model stays loaded and serves until you unload it, and only then leaves the data list.";

  const ARCHIVE_KINDS = [
    { value: "user_requested", label: "Retired by me (user_requested)" },
    { value: "temporarily_unavailable", label: "The card is busy right now (temporarily_unavailable)" },
    { value: "internal_fixture", label: "A test or bench asset (internal_fixture)" },
    { value: "superseded", label: "A better artifact replaced it (superseded)" },
    { value: "does_not_fit_hardware", label: "Cannot serve even 4,096 tokens on an empty card (does_not_fit_hardware, permanent)" },
    { value: "other", label: "Something else, noted (other)" },
  ];

  function archiveReasonText(reason, escape) {
    const gib = (bytes) => `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
    switch (reason.kind) {
      case "does_not_fit_hardware":
        return {
          html: `<span class="fit fit-no" title="weights ${gib(reason.weights_bytes)} vs usable ${gib(reason.usable_vram_bytes)}, measured ${new Date(reason.measured_at * 1000).toLocaleDateString()}">does not fit hardware</span>`,
        };
      case "internal_fixture":
        return "internal fixture";
      case "superseded":
        return { html: `<span title="replaced by ${escape(reason.by_artifact_sha256)}">superseded</span>` };
      case "temporarily_unavailable":
        return { html: `<span class="fit fit-unknown" title="the card was busy; nothing unarchives this automatically">temporarily unavailable</span>` };
      case "user_requested":
        return "retired by operator";
      case "other":
        return { html: `<span title="${escape(reason.note || "")}">other</span>` };
      default:
        return reason.kind || "—";
    }
  }

  return {
    VERDICT_MIN_INTERVAL_MS,
    fitsFetchDue,
    fitVerdictHtml,
    ARCHIVE_DIALOG_NOTICE,
    ARCHIVE_KINDS,
    archiveReasonText,
  };
});
