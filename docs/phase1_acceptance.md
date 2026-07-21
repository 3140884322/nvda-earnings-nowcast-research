# Phase 1 Acceptance Supplement

This document records the phase 1 acceptance checks only. It does not authorize
or implement feature engineering, models, backtesting, reports, Streamlit UI,
options data, trading, or investment recommendations.

## Manual SEC Live Smoke Test

Set a real SEC User-Agent in the shell; the project does not hard-code a name
or email:

```bash
export SEC_USER_AGENT="<your SEC-compliant User-Agent with contact email>"
```

Run:

```bash
cd /Users/xiaoma/Desktop/Codex-Workspace/008-nvda_earnings_nowcast
.venv/bin/python scripts/sec_live_smoke_test.py \
  --as-of-date 2026-07-21 \
  --snapshot-dir data/snapshots
```

The script verifies:

- `https://data.sec.gov/submissions/CIK0001045810.json`
- `https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json`

On success it writes one immutable snapshot per endpoint and prints JSON lines
containing:

- `snapshot_path`
- `source_url`
- `http_status`
- `retrieved_at`
- `data_status`

This live smoke test is deliberately not part of default pytest because it
depends on network access, SEC availability, and a valid user-controlled
`SEC_USER_AGENT`.

## Offline SEC Fixtures

After the SEC live smoke test succeeded, the latest NVDA SEC snapshots were
automatically located under `data/snapshots/`:

- Submissions source snapshot:
  `data/snapshots/20260720T180746552211+0000_NVDA_sec_edgar_raw_775bc5f9513b455aaba5dd35a8bfec00.json`
- Companyfacts source snapshot:
  `data/snapshots/20260720T180747342958+0000_NVDA_sec_edgar_raw_d14742935d52414bb1b4bdbdf324c620.json`

The raw snapshots were left in place and not modified.

Generated fixture files:

- `tests/fixtures/sec/nvda_submissions_minimal.json`
- `tests/fixtures/sec/nvda_companyfacts_minimal.json`
- `tests/fixtures/sec/fixture_manifest.json`

Fixture trimming:

- Submissions: kept top-level identity fields plus one real recent filing for
  each of `8-K`, `10-Q`, and `10-K`; trimmed the remaining `filings.recent`
  arrays while preserving SEC's array-based JSON structure.
- Companyfacts: kept `cik`, `entityName`, selected `us-gaap` concepts
  (`Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`,
  `PaymentsToAcquirePropertyPlantAndEquipment`), and a small number of real
  USD rows containing `fy`, `fp`, `form`, `filed`, `start`, `end`, `val`, and
  accession metadata.

The fixtures were checked for `@`, `User-Agent`, `user_agent`,
`SEC_USER_AGENT`, local username strings, and placeholder email strings; no
matches were found.

## NVIDIA Fiscal Period Mapping

Current behavior:

- SEC companyfacts normalization preserves official SEC fiscal fields `fy` and
  `fp` if they are present.
- The NVIDIA helper maps from exact `period_end` dates that match NVIDIA's
  expected fiscal quarter-end Sundays.
- It is not plain month inference.
- If a date is not an expected quarter end, the helper raises a clear
  `ValueError` instead of guessing.

Real historical cases covered by tests:

- Period ended `2024-10-27` maps to fiscal `FY2025 Q3`.
- Period ended `2025-01-26` maps to fiscal `FY2025 Q4`, crossing the calendar
  year boundary.
- Period ended `2025-04-27` maps to fiscal `FY2026 Q1`.

The SEC filing detail pages for these examples identify NVIDIA CIK `0001045810`
and the reported period-end dates.

## As-Of Availability Rules

`historical_reconstruction` mode:

- Purpose: reconstruct what should have been known on a historical prediction
  date using files downloaded later.
- Uses `published_at` as the evidence availability timestamp.
- Does not reject a record only because `retrieved_at` is after `as_of_date`.
- Requires known `published_at` by default.

`live_ingestion` mode:

- Purpose: use data retrieved during the current nowcast run.
- Requires `retrieved_at <= as_of_date`.
- If `published_at` is known, also requires `published_at <= as_of_date`.
- Unknown `published_at` can be allowed only explicitly.

Both modes filter out data with `published_at` after the prediction cutoff.

## Snapshot Acceptance

Implemented:

- Consecutive writes produce distinct filenames.
- Writes use exclusive create mode, so an existing file is not overwritten.
- Snapshots can be loaded back with `SnapshotStore.load`.
- Snapshot record metadata includes `source_url`, `published_at`,
  `retrieved_at`, `as_of_date`, and computed `fiscal_period`.

Not yet implemented:

- Content hashing and hash-based de-duplication. This remains a phase 2+
  hardening item.

## Data Source Status Names

| Status | Meaning |
|---|---|
| `fetched` | Raw source downloaded and snapshotted. |
| `parsed` | Raw content parsed into structured rows, not yet business-validated. |
| `validated` | Structured data passed schema and business checks. |
| `unavailable` | Request or parse failed explicitly. |

A downloaded web page is `fetched`; it is not described as parsed or validated
financial data.

## Test Inventory

Default pytest does not call the live network. Most tests are pure unit tests;
three SEC tests use trimmed real official-response fixtures from
`tests/fixtures/sec/`. Live SEC verification remains manual in
`scripts/sec_live_smoke_test.py`.

| Test | Type | Business rule |
|---|---|---|
| `tests/test_data_availability.py::test_filters_out_data_published_after_as_of_date` | Unit | Data published after the prediction cutoff is filtered. |
| `tests/test_data_availability.py::test_prevents_future_retrieval_leakage` | Unit | Live ingestion rejects later downloads; historical reconstruction can use later-downloaded files if they were already published. |
| `tests/test_data_availability.py::test_unavailable_records_are_not_usable` | Unit | `unavailable` records are excluded from usable data. |
| `tests/test_fiscal_calendar.py::test_calendar_quarter_mapping` | Unit | Calendar quarter mapping has correct fiscal year, quarter, start, and end. |
| `tests/test_fiscal_calendar.py::test_non_calendar_fiscal_year_mapping` | Unit | Non-calendar fiscal year mapping handles fiscal years ending outside December. |
| `tests/test_fiscal_calendar.py::test_nvidia_real_historical_periods_from_exact_period_end` | Unit | NVIDIA exact historical period-end dates map to expected fiscal periods. |
| `tests/test_fiscal_calendar.py::test_nvidia_unknown_period_end_raises_clear_error` | Unit | Unknown NVIDIA dates raise instead of being guessed. |
| `tests/test_ir_tsmc_config.py::test_companies_config_loads` | Unit | Company config loads CIK and fiscal-calendar metadata. |
| `tests/test_ir_tsmc_config.py::test_ir_fetch_success_is_not_field_validation_and_failure_is_unavailable` | Unit | IR download success is only `fetched`; failed requests are `unavailable`. |
| `tests/test_ir_tsmc_config.py::test_tsmc_url_template` | Unit | TSMC official URL template builds expected yearly page URL. |
| `tests/test_ir_tsmc_config.py::test_tsmc_fetch_success_is_not_field_validation_and_failure_is_unavailable` | Unit | TSMC page download success is only `fetched`; failed requests are `unavailable`. |
| `tests/test_manual_consensus.py::test_header_only_manual_consensus_template_loads` | Unit | Empty manual consensus template with correct headers is valid. |
| `tests/test_manual_consensus.py::test_manual_consensus_missing_column_raises` | Unit | Missing required consensus columns fail fast. |
| `tests/test_manual_consensus.py::test_manual_consensus_invalid_fiscal_quarter_raises` | Unit | Manual consensus fiscal-quarter labels must use `FY####Q#`. |
| `tests/test_sec_edgar.py::test_normalize_cik` | Unit | CIK values normalize to 10 digits. |
| `tests/test_sec_edgar.py::test_sec_user_agent_requires_contact_email` | Unit | SEC client requires a User-Agent with contact email. |
| `tests/test_sec_edgar.py::test_sec_field_standardization_without_defaults` | Unit | SEC standardization maps known concepts and does not fill missing concepts. |
| `tests/test_sec_edgar.py::test_sec_standardization_filters_by_filing_date` | Unit | SEC facts filed after `as_of_date` are filtered. |
| `tests/test_sec_edgar.py::test_offline_sec_submissions_fixture_parses_company_and_recent_filings` | Offline fixture | Trimmed real SEC submissions fixture preserves CIK, company name, recent filing arrays, forms, filing dates, report dates, accession numbers, and primary documents. |
| `tests/test_sec_edgar.py::test_offline_sec_companyfacts_fixture_parses_revenue_history` | Offline fixture | Trimmed real SEC companyfacts fixture preserves CIK, entity name, revenue concept rows, fiscal fields, SEC filing fields, dates, values, and units. |
| `tests/test_sec_edgar.py::test_offline_sec_companyfacts_missing_required_field_raises` | Offline fixture | Missing required SEC fact concepts raise a clear `DataUnavailableError` in strict mode. |
| `tests/test_snapshot_store.py::test_snapshot_store_never_overwrites` | Unit | Snapshot writes never overwrite and can be read back with required metadata. |

Live validation:

- `scripts/sec_live_smoke_test.py`: manual, networked, not pytest.

Official response fixtures:

- `tests/fixtures/sec/nvda_submissions_minimal.json`
- `tests/fixtures/sec/nvda_companyfacts_minimal.json`

## Project Tree

```text
008-nvda_earnings_nowcast/
├── README.md
├── app.py
├── config/
│   └── companies.yaml
├── data/
│   ├── manual_consensus.csv
│   ├── processed/
│   ├── raw/
│   └── snapshots/
├── docs/
│   └── phase1_acceptance.md
├── pytest.ini
├── requirements.txt
├── scripts/
│   └── sec_live_smoke_test.py
├── src/
│   ├── backtesting/
│   ├── data_availability.py
│   ├── data_models.py
│   ├── data_sources/
│   │   ├── company_ir.py
│   │   ├── manual_consensus.py
│   │   ├── sec_edgar.py
│   │   └── tsmc_monthly_revenue.py
│   ├── extraction/
│   ├── features/
│   ├── fiscal_calendar.py
│   ├── models/
│   ├── reporting/
│   └── snapshot_store.py
└── tests/
    ├── test_data_availability.py
    ├── test_fiscal_calendar.py
    ├── test_ir_tsmc_config.py
    ├── test_manual_consensus.py
    ├── test_sec_edgar.py
    └── test_snapshot_store.py
```

## Implementation Status Matrix

| Module | fetched | parsed | validated | snapshot saved | limitations |
|---|---:|---:|---:|---:|---|
| SEC submissions | Yes, via manual smoke test | No | No | Yes, smoke test | Requires user-provided `SEC_USER_AGENT`; live network not in pytest. |
| SEC submissions fixture | Yes, copied from latest raw snapshot | Yes, recent filing parser | Yes, offline fixture tests | Fixture saved under `tests/fixtures/sec/` | Fixture is trimmed; not a full SEC response. |
| SEC companyfacts | Yes, via manual smoke test | Partial concept normalization function | Unit-tested schema behavior plus offline fixture tests | Yes, smoke test | No company-specific NVIDIA extension tag validation yet. |
| SEC companyfacts fixture | Yes, copied from latest raw snapshot | Yes, selected concept parser | Yes, offline fixture tests | Fixture saved under `tests/fixtures/sec/` | Fixture is trimmed to selected concepts and rows. |
| Company IR pages | Yes | No | No | Yes | Framework only; fields are not extracted. |
| TSMC monthly revenue page | Yes | Best-effort table parse optional | No | Yes | Parser must be verified against official page structure before use. |
| Manual consensus CSV | Local file read | Yes | Header and row validation | No raw snapshot yet | Human-maintained source; no live vendor integration. |
| Fiscal calendar | Not applicable | Yes | Unit-tested | Not applicable | NVIDIA helper requires exact expected quarter-end date. |
| Snapshot store | Not applicable | Read/write JSON | Unit-tested metadata and no-overwrite behavior | Yes | No content hash yet. |
| As-of availability | Not applicable | Yes | Unit-tested modes | Not applicable | Later phases must choose status threshold for modeling. |
| Feature/model/backtest/reporting modules | No | No | No | No | Intentionally placeholders in phase 1. |
