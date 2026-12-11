// Pure renderer for the catalog run panel. No DOM access: the Node test pins
// the text, and the browser loads this file before app.js.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.CatalogPanel = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => {
      switch (character) {
        case "&": return "&amp;";
        case "<": return "&lt;";
        case ">": return "&gt;";
        case '"': return "&quot;";
        default: return "&#39;";
      }
    });
  }

  const CATALOG_RUN_STATUS = {
    complete: "Complete",
    partial: "Partial",
    failed: "Failed",
  };

  const CATALOG_TRUNCATION_LABELS = {
    max_pages: "stopped at the page limit",
    max_candidates: "stopped at the candidate limit",
    deadline: "stopped at the time limit",
    rate_limited: "the Hub rate-limited the run",
  };

  // The resume text is keyed off the Rust decision, so the panel never decides
  // for itself whether a cursor can be used.
  const CATALOG_RESUME_TEXT = {
    resume: "The next Discover continues from this point.",
    no_resume_point: "No resume point stored. The next Discover starts over.",
    no_resume_claim: "",
  };

  const CATALOG_SKIP_LABELS = {
    embedding_model_not_chat_compatible: "embedding model, not chat-compatible",
    incomplete_artifact: "incomplete artifact",
    budget_full: "catalog is full",
    slot_conflict: "slot conflict",
  };

  const CATALOG_FAILURE_LABELS = {
    hub_unreachable: "Hub unreachable",
    hub_status: "Hub returned an error",
    decode: "response would not decode",
    rate_limited: "rate limited",
    unknown: "unknown error",
  };

  // Decimal GB, like formatGB in app.js, rounded for a short sentence.
  function formatGb(bytes) {
    return `${Math.round((Number(bytes) || 0) / 1e9)} GB`;
  }

  const VRAM_CAP_SUFFIX = {
    user_set: " (user cap)",
    default: " (default cap)",
  };

  // The fit basis the panel knows. A run with another value is a historical
  // run, and the panel says so.
  const FIT_BASIS_VERSION = 1;

  // A VRAM number is meaningless without its kind. Never emit it bare.
  function vramNote(snapshot) {
    const bytes = snapshot.vram_budget_bytes;
    if (!bytes) return "";
    const value = ` + ${formatGb(bytes)}`;
    if (snapshot.vram_kind === "usable_cap") {
      return `${value} usable VRAM${VRAM_CAP_SUFFIX[snapshot.vram_cap_source] || ""}`;
    }
    if (snapshot.vram_kind === "free") return `${value} free VRAM`;
    if (snapshot.vram_kind === "total") return `${value} total VRAM`;
    return "";
  }

  // The verdict shows the run snapshot it used. Entries do not carry their
  // own copy: one run, one snapshot.
  function catalogFitNote(entry, snapshot) {
    if (entry.fit_verdict === "clean") {
      return "predicted to fit; verified at import";
    }
    if (entry.fit_verdict === "marginal") {
      return "predicted to fit, but marginal: may be slow at load";
    }
    if (entry.fit_verdict !== "no_fit") {
      return "fit not checked: no hardware snapshot";
    }
    if (!snapshot) return "";
    return `needs ${formatGb(entry.estimated_weight_bytes)}, snapshot had ${formatGb(snapshot.ram_budget_bytes)} free RAM${vramNote(snapshot)}`;
  }

  function catalogGrouped(items, key, labels) {
    const counts = new Map();
    for (const item of items) {
      counts.set(item[key], (counts.get(item[key]) || 0) + 1);
    }
    return [...counts]
      .map(([code, count]) => `${labels[code] || code} (${count})`)
      .join(", ");
  }

  function catalogRunSection(summary, items, key, labels) {
    const rows = items
      .map((item) => `<div class="catalog-run-row">${escapeHtml(item.repo_id)} — ${escapeHtml(labels[item[key]] || item[key])}</div>`)
      .join("");
    return `<details class="catalog-run-details">
    <summary>${escapeHtml(summary)}: ${escapeHtml(catalogGrouped(items, key, labels))}</summary>
    ${rows}
  </details>`;
  }

  function catalogRunHtml(run) {
    if (!run) {
      return '<div class="catalog-run" data-status="none"><strong>No discovery run yet.</strong> <span class="muted">Click Discover to start one.</span></div>';
    }
    const status = run.status || "complete";
    const label = CATALOG_RUN_STATUS[status] || status;
    const skipped = run.skipped || [];
    const failed = run.failed || [];
    const counts = `${run.candidates_seen || 0} seen = ${run.candidates_written || 0} added + ${skipped.length} skipped + ${failed.length} failed`;
    const noFit = run.no_fit
      ? `${run.no_fit} of ${run.candidates_written || 0} added do not fit this PC`
      : "";
    const marginal = run.marginal
      ? `${run.marginal} of ${run.candidates_written || 0} added are marginal — may be slow at load`
      : "";
    const basis = run.fit_basis_version && run.fit_basis_version !== FIT_BASIS_VERSION
      ? `Computed under fit basis v${run.fit_basis_version}.`
      : "";
    const reason = run.truncated_reason
      ? CATALOG_TRUNCATION_LABELS[run.truncated_reason] || run.truncated_reason
      : "";
    const why =
      status === "complete"
        ? "All candidates were read and stored."
        : reason
          ? `${reason.charAt(0).toUpperCase()}${reason.slice(1)}.`
          : "";
    const pageError =
      run.page_error && !reason
        ? `The Hub page failed: ${CATALOG_FAILURE_LABELS[run.page_error] || run.page_error}.`
        : "";
    const detail = [why, pageError, basis, CATALOG_RESUME_TEXT[run.resume] || ""]
      .filter(Boolean)
      .join(" ");
    const skippedSection = skipped.length
      ? catalogRunSection(
          `${skipped.length} candidate${skipped.length === 1 ? "" : "s"} skipped`,
          skipped,
          "reason",
          CATALOG_SKIP_LABELS
        )
      : "";
    const failedSection = failed.length
      ? catalogRunSection(
          `${failed.length} candidate${failed.length === 1 ? "" : "s"} could not be read`,
          failed,
          "kind",
          CATALOG_FAILURE_LABELS
        )
      : "";
    return `<div class="catalog-run" data-status="${escapeHtml(status)}">
    <strong>${escapeHtml(label)} run</strong>
    <div class="muted">${escapeHtml(counts)}</div>
    ${noFit ? `<div class="muted">${escapeHtml(noFit)}</div>` : ""}
    ${marginal ? `<div class="muted">${escapeHtml(marginal)}</div>` : ""}
    ${detail ? `<div class="muted">${escapeHtml(detail)}</div>` : ""}
    ${skippedSection}
    ${failedSection}
  </div>`;
  }

  return {
    catalogRunHtml,
    catalogFitNote,
    CATALOG_TRUNCATION_LABELS,
    CATALOG_RESUME_TEXT,
    CATALOG_FAILURE_LABELS,
  };
});
