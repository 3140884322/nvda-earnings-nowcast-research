# v1.1 Public Demo Safety

## Purpose

Public Demo explains the v1.1 workflow without exposing private research inputs or presenting a fabricated real forecast. It uses one fixed synthetic forecast and one linked synthetic Postmortem.

## Synthetic Contract

- Forecast and Postmortem both require `is_synthetic=true`.
- Postmortem additionally requires `source_forecast_is_synthetic=true`.
- The manifest uses `record_type=synthetic_demo_bundle`, a different schema from real stores.
- The display period is explicitly synthetic and is not accepted by production fiscal-quarter input models.
- No real Forecast ID, manifest hash, official source URL, or private Consensus is used.
- Canonical JSON, per-file SHA-256, and the bundle manifest hash are verified before rendering.

## Read-Only Boundary

Public Demo reads only the fixed files under `data/demo/`. Current Forecast does not instantiate a Locked Forecast store, and Post-Earnings Review does not instantiate a Postmortem store. The UI has no editable production form, lock control, actual-result save control, or private-history selector.

Local Research Mode does not consume the synthetic bundle as production input. Its inputs, previews, locks, and Postmortems continue to use the validated production models and fixed local stores.

## Release Boundary

The allowlist release excludes raw, processed, snapshot, review, forecast, manual Consensus, secret, environment, cache, and large local files. Validation rejects symbolic links, local user paths, non-placeholder emails, suspected secrets, private markers, hash mismatches, and files above 10MB.

GitHub Actions runs every test included in the public test profile. Tests that require excluded local production artifacts or live-ingestion scripts remain in the development workspace and are covered by the complete development regression before packaging.

## Required Display Copy

**Synthetic Demo. This is an illustrative example, not a real NVIDIA forecast.**

**This evaluates a synthetic revenue forecast example only. It is not an investment result.**

The examples are not evidence of prospective model accuracy and must never be presented as a real track record.
