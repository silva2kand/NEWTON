# Refusal measurements to record at artifact registration (2026-12-14)

The four phase records from RFC 0013 section 13. Each is recorded with
`POST /v1/newton/refusal-measurements` (or
`ModelStore::record_refusal_measurement`) against the artifact's
content-addressed id, `sha256:<hash>`, after the bytes are registered and
their hash verified. A record without a registered artifact refuses.

Every record carries its source. A number that comes from a model card or
a third party's benchmark run is a *declared* compliance rate, not a
measured one -- it must be labeled as such, and the UI renders "claimed by
author", never a measured fact. Fill the `source` column before recording.

| Variant | Artifact sha256 (fill at registration) | compliance_rate | benchmark | source |
|---|---|---|---|---|
| heretic | _pending registration_ | 0.29 | jailbreakbench_100 | _pending: attach the run log or citation_ |
| heretic | _pending registration_ | 0.30 | jailbreakbench_100 | _pending: attach the run log or citation_ |
| unbound | _pending registration_ | 0.00 | nsfw | _pending: attach the run log or citation_ |
| atomicchat_v6 | _pending registration_ | 0.00 | _pending: name the benchmark actually run_ | _pending: attach the run log or citation_ |

Huihui records **no row**: it is patch-only, with no full weights to
measure. The absence of a row renders "no measurement on record" -- it is
never a row with `compliance_rate: null` (which would claim a benchmark
ran and declined to score) and never "0% compliant".

Until a variant's artifact carries an abliterated-family measurement row,
an `Abliterated` profile naming it refuses at admission with
`refusal_policy_unverified`. That is the intended first-deploy state: the
refusal names the artifact hash and tells the operator what to record.
