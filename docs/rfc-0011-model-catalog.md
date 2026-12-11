# RFC 0011 — Model catalog discovery

Status: Phase 1, implemented. This RFC pins the catalog rules that are easy
to drift: the snapshot, the fit basis, the verdict bands, the counters and
the import re-check.

## Scope

The catalog is metadata only. A discovery run reads Hub metadata, stores one
row per chat candidate and records a weight-fit prediction. It never
downloads weights, never imports, never loads and never changes profiles or
the router. Import stays an explicit user action in the API.

## One snapshot per run

The catalog takes **one hardware probe invocation at verdict time**. It is
not a live reading and not a reading from the start of the fetch. A long Hub
fetch can run for minutes; the snapshot describes the moment Newton computes
the verdicts.

The snapshot is stored on the **run**, not on each entry. Every entry in a
run shares it. The panel reads the run snapshot when it renders a row.

The probe returns `Result<HardwareInfo, ProbeError>`. A failed probe must
not fall back to the startup snapshot. Discovery records zero totals, so
every verdict is `unknown` and `fit_unknown` counts the rows. Import returns
503 `hardware_unavailable`.

## Fields and kinds

| Field | Meaning |
| --- | --- |
| `ram_total_bytes` | Total RAM at the probe. |
| `ram_budget_bytes` | The RAM term the fit sum used. |
| `ram_kind` | `free` (v1) or `total_minus_margin`. |
| `vram_total_bytes` | The selected GPU's total VRAM. |
| `vram_budget_bytes` | The VRAM term the fit sum used. |
| `vram_kind` | `total`, `free` or `usable_cap`. |
| `vram_cap_source` | `user_set`, `default` or `auto`; null for a measured value. |
| `gpu_name` | The GPU the VRAM terms describe. |
| `captured_at` | Unix milliseconds of the probe. |

The fit term is named by its **role** (`*_budget_bytes`), not by its current
provenance. `*_kind` says where it came from. A later switch to
`total_minus_margin` changes the kind and bumps `fit_basis_version`; it does
not rename the field or every panel string.

The selected GPU is the one with the largest `vram_total_bytes`: the
discrete card, not a small iGPU. The catalog does not add multi-GPU VRAM.

## Fit basis v1

```text
budget = ram_budget_bytes + vram_budget_bytes
```

v1 uses free RAM and free (or total) VRAM. Total RAM overcounts. Free has
three limits the panel states:

- free VRAM includes the currently loaded model;
- free RAM excludes reclaimable page cache;
- free changes between the probe and the load.

The run stores `fit_basis_version = 1`. A historical run with another value
is shown as `Computed under fit basis v<version>.`; its counts are not
compared with a current run.

## Verdicts

One candidate gets exactly one verdict:

| Verdict | Rule |
| --- | --- |
| `clean` | weight bytes ≤ 70% of the budget |
| `marginal` | 70% < weight bytes ≤ 90% of the budget |
| `no_fit` | weight bytes > 90% of the budget (or over the budget) |
| `unknown` | the probe returned no RAM size |

`marginal` is a fit with a warning: it may be slow at load or need a smaller
context. It is not a skip and not a no-fit. The load path is the final
authority for context and KV cache.

A candidate is skipped only for an embedding repo, an incomplete artifact,
a full metadata budget or a slot conflict. A weight size never skips.

## Counters

```text
seen = added + skipped + failed
added = added_new + replaced
no_fit + marginal + fit_unknown <= added
```

`no_fit`, `marginal` and `fit_unknown` are disjoint subsets of `added`.
`RunStatus::Complete` requires no truncation, no cursor, no skips, no
failures, no page error, no no-fit and no unknown fit, and
`written == seen`. A marginal row does not make a run partial.

## Import re-check

Import probes again and never trusts the catalog snapshot. It accepts
`clean` and `marginal` and rejects `no_fit` with 409 `hardware_changed`. The
body carries both snapshots:

```json
{
  "error": { "code": "hardware_changed", "message": "..." },
  "run_snapshot": { "ram_budget_bytes": 0, "vram_budget_bytes": 0, "captured_at": "..." },
  "current_snapshot": { "ram_budget_bytes": 0, "vram_budget_bytes": 0, "captured_at": "..." }
}
```

The UI shows the old and current budget with their times, so a rejection
is not a mystery. A failed probe or a probe with zero total RAM returns 503
`hardware_unavailable`.

## Load outcome telemetry

A load attempt takes one free-memory probe when it is admitted and a second
one after the backend reports the model active. Both are stored on the
`plan_outcomes` row:

- `admission_free_ram_bytes`, `admission_free_vram_bytes`
- `load_free_ram_bytes`, `load_free_vram_bytes`

A failed probe writes null. The values never come from the startup snapshot,
so a slow load can be told apart from a slow model. The telemetry table
shows both readings.

## Open items

- RAM basis `total_minus_margin`: a new `ram_kind` and `fit_basis_version`.
- A VRAM cap path: set `vram_kind = usable_cap` and `vram_cap_source`.
