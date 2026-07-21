# v1.1 Release Notes

## Added

- Current Quarter Forecast with exact NVIDIA fiscal-quarter selection.
- Timezone-aware UTC as-of timestamps and conservative same-day `date_only` exclusion.
- Decimal USD-billion normalization and automatic Guidance Midpoint calculation.
- Optional grouped Consensus input with source and observation time.
- Expectations Gap relative to Consensus.
- Evidence Strength as a configured data-sufficiency indicator, not success probability.
- Preview dependency hashing, stale-preview protection, and authoritative recalculation at lock time.
- Atomic, non-overwriting Locked Forecast packages with content and manifest hashes.
- Stable code snapshot hash when a Git commit is unavailable.
- Post-Earnings Review with revenue-error and baseline-improvement formulas.
- Distinct Local Research and Public Demo modes.
- Canonical, hashed Synthetic Current Forecast and Synthetic Postmortem examples.
- Allowlist public-release builder, safety validator, and offline GitHub Actions workflow.

## Preserved

- v1.0 historical datasets, Historical Beat definition, accepted point-model results, and interval conclusion.
- Locked Forecast and Postmortem manifest schemas from their accepted phases.
- Frozen Phase 4A reproduction output.

## Verification

The release is covered by 651 development-workspace offline tests, the complete allowlisted public test profile, Public and Local Streamlit smoke tests, package dependency checks, protected-artifact hash checks, and a public-release integrity scan.

## Known Limits

- There is currently no real prospective forecast or Postmortem record in the public project.
- Future real-world accuracy has not been validated.
- Historical evidence contains 18 quarters and 10 strict OOS quarters.
- Prediction intervals remain `research_inconclusive` and are not production calibrated.
- Consensus is manual and not a live data feed.
- The release contains no stock or option advice, price target, trading signal, or automated execution.
