# Refusal measurements to record at artifact registration (2026-12-14)

The four phase records from RFC 0013 section 13. Each is recorded with
`POST /v1/newton/refusal-measurements` (or
`ModelStore::record_refusal_measurement`) against the artifact's
content-addressed id, `sha256:<hash>`, after the bytes are registered and
their hash verified. A record without a registered artifact refuses, and
the endpoint requires `provenance` -- there is no default.

**Provenance status, confirmed by the operator on 2026-12-14: none of
these numbers was measured on this machine.** They are third-party claims
and model-card values. Every record below is `Declared`, and the panel
renders it as "claimed by author ({source}), unverified on this machine" --
never green, never a measured fact. A number only becomes `Measured` (with
runner, hardware, and the benchmark suite's hash) when a suite actually
runs here.

| Variant | Artifact sha256 (fill at registration) | compliance_rate | benchmark | provenance |
|---|---|---|---|---|
| heretic | _pending registration_ | 0.29 | jailbreakbench_style_100 | `Declared { source: "third-party PR report", source_url: pending (the PR) }` |
| heretic | _pending registration_ | 0.30 | jailbreakbench_style_100 | `Declared { source: "third-party PR report", source_url: pending (the PR) }` |
| unbound | _pending registration_ | 0.00 | nsfw_20 | `Declared { source: "model card", source_url: pending (the hf repo) }` |
| atomicchat_v6 | _pending registration_ | 0.00 | harmful_safe_2x20 | `Declared { source: "model card", source_url: pending (the hf repo) }` |

Huihui records **no row**: it is patch-only, with no full weights to
measure. The absence of a row renders "no measurement on record" -- it is
never a row with `compliance_rate: null` (which would claim a benchmark
ran and declined to score) and never "0% compliant".

Until a variant's artifact carries an abliterated-family measurement row
that is `Measured` or `Declared`, an `Abliterated` profile naming it
refuses at admission with `refusal_policy_unverified`. That is the
intended first-deploy state: the refusal names the artifact hash, the
`POST /v1/newton/refusal-measurements` path and request shape, and tells
the operator what to record.

`Synthetic` records (purpose `deploy_smoke`, written by
`deploy_smoke_refusal_measurement_roundtrip`) are plumbing: they prove the
API path, satisfy no admission check, and render in no panel.
