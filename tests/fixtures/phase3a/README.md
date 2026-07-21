# Phase 3A Fixtures

These are trimmed official-source fixtures for offline tests.

- `companyfacts_capex_fixture.json` preserves the SEC companyfacts JSON shape
  and selected real NVIDIA `PaymentsToAcquireProductiveAssets` /
  `PaymentsToAcquirePropertyPlantAndEquipment` rows from the accepted SEC
  companyfacts snapshot. The fixture is used to test CapEx math and concept
  alias handling, not to populate hyperscaler production data.
- `tsmc_monthly_fixture.json` preserves the snapshot envelope and selected TSMC
  official monthly revenue rows parsed from the accepted TSMC official page
  snapshot. Per-row `published_at` values are included for as-of testing.

Fixtures exclude request headers, `SEC_USER_AGENT`, contact emails, and local
absolute filesystem paths.
