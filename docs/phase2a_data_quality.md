# Phase 2A NVIDIA Guidance Actuals Data Quality

This report covers only the phase 2A dataset:
`data/processed/nvda_guidance_actuals.csv`.

No baseline model, machine learning model, backtest, Streamlit page, options
module, or trading recommendation is implemented in this phase.

## Coverage

The dataset contains 12 consecutive completed target fiscal quarters:

- FY2024 Q2 through FY2027 Q1.
- Each row represents the target quarter being predicted, not the quarter whose
  earnings release issued the guidance.
- All 12 rows have `data_status = validated`.
- `data/review/nvda_guidance_review.csv` currently has zero review rows.

The ideal 16-quarter extension is not included in this pass. Candidate earlier
target quarters FY2023 Q2 through FY2024 Q1 should be added only after the same
official-source and fiscal-calendar review is completed for those older periods.
They are not filled, inferred, or represented as synthetic rows.

## Source Summary

Guidance source: official NVIDIA Investor Relations earnings releases.

Actual revenue amount source: SEC companyfacts/XBRL for CIK 0001045810.
Actual revenue availability source: NVIDIA IR earnings releases and SEC filing
dates, with `actual_available_at` set to the earlier official publication date.
NVIDIA IR earnings releases are also used as an official rounded-value
cross-check against the SEC precise value.

| Target quarter | Guidance source | Actual SEC concept | Actual SEC form | Guidance method |
| --- | --- | --- | --- | --- |
| FY2024 Q2 | FY2024 Q1 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2024 Q3 | FY2024 Q2 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2024 Q4 | FY2024 Q3 earnings release | Revenues | 10-K | automatic_point_plus_minus_pct |
| FY2025 Q1 | FY2024 Q4 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2025 Q2 | FY2025 Q1 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2025 Q3 | FY2025 Q2 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2025 Q4 | FY2025 Q3 earnings release | Revenues | 10-K | automatic_point_plus_minus_pct |
| FY2026 Q1 | FY2025 Q4 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2026 Q2 | FY2026 Q1 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2026 Q3 | FY2026 Q2 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |
| FY2026 Q4 | FY2026 Q3 earnings release | Revenues | 10-K | automatic_point_plus_minus_pct |
| FY2027 Q1 | FY2026 Q4 earnings release | Revenues | 10-Q | automatic_point_plus_minus_pct |

## Guidance Extraction

The extractor supports three tested formats:

- Single point with percentage tolerance, for example revenue of `$X billion,
  plus or minus 2%`.
- Explicit range, for example revenue between `$X` and `$Y`.
- Single point with absolute amount tolerance.

The phase 2A dataset rows all used the first format:
`automatic_point_plus_minus_pct`.

For every row, the raw source sentence is retained in `guidance_raw_text`.
The target fiscal quarter is parsed from the release Outlook section and must
match the next NVIDIA fiscal quarter after the issuing release quarter. If the
target cannot be parsed or does not match the next quarter, extraction fails
explicitly instead of guessing from calendar month.

## Actual Revenue Extraction

Actual quarterly revenue is extracted from SEC companyfacts using supported
revenue concept aliases. In the current 12-row dataset, all rows use the
`Revenues` concept with `USD` units.

For Q1-Q3:

- The extractor requires an exact `period_start` and `period_end` match.
- It rejects YTD rows by requiring the fact duration to be no more than 110
  days.
- If duplicate SEC facts exist for the same period, it selects the earliest
  filed record, preferring 10-Q over 10-K when filing dates tie.

For Q4:

- SEC companyfacts may expose annual FY revenue rather than a standalone Q4
  three-month fact.
- Q4 is calculated as annual FY revenue less exact Q1, Q2, and Q3 revenue.
- The calculation basis is saved in `validation_notes`.
- The calculated Q4 values are cross-checked against NVIDIA IR rounded actual
  revenue.

Q4 calculated rows in this dataset:

- FY2024 Q4: FY revenue 60.922 less Q1-Q3 7.192, 13.507, 18.120.
- FY2025 Q4: FY revenue 130.497 less Q1-Q3 26.044, 30.040, 35.082.
- FY2026 Q4: FY revenue 215.938 less Q1-Q3 44.062, 46.743, 57.006.

## Units And Currency

- Guidance values are normalized to USD billions.
- SEC companyfacts `USD` values are divided by 1,000,000,000 and stored as USD
  billions.
- Original source context is preserved through snapshot paths and raw text.
- No missing values are silently filled with zero.

## Publication Dates And As-Of Control

The dataset keeps the following distinct dates:

- `guidance_published_at`: date parsed from the NVIDIA IR release that issued
  guidance.
- `actual_ir_published_at`: date parsed from the NVIDIA IR release that first
  disclosed the completed-quarter actual revenue.
- `actual_sec_filed_at`: SEC companyfacts filing date for the exact or
  calculated actual revenue source.
- `actual_available_at`: earliest official date among NVIDIA IR publication
  and SEC filing.
- `actual_available_source`: `nvidia_ir` when the IR release is the earliest
  official source, otherwise `sec`.
- `target_period_end`, `actual_period_start`, and `actual_period_end`: NVIDIA
  fiscal period dates derived from the phase 1 fiscal calendar helper.

Validation requires:

- `guidance_published_at < actual_available_at` for the same target quarter.
- `actual_available_at` equals the earlier of `actual_ir_published_at` and
  `actual_sec_filed_at`.
- One unique row per target fiscal quarter.
- Required source URLs, source snapshots, and raw guidance text.

The exact `actual_revenue` value remains sourced from SEC companyfacts. NVIDIA
IR earnings release actual revenue is used as a rounded official cross-check
and to establish market availability. If the SEC value and NVIDIA IR rounded
value differ by more than the configured tolerance, the row is marked
`data_status = conflict` and added to `data/review/nvda_guidance_review.csv`.
No such conflicts were found in the current 12-row dataset.

Because phase 2A only stores dates, not intraday timestamps, a completed
quarter's actual revenue and the next quarter's guidance appearing in the same
official NVIDIA release are treated as available on the same `forecast_as_of`
date. Downstream historical baselines must therefore use
`actual_available_at <= forecast_as_of_date`, not SEC filing date and not a
strictly earlier comparison.

| Target | IR published | SEC filed | Available | Source |
| --- | --- | --- | --- | --- |
| FY2024 Q2 | 2023-08-23 | 2023-08-28 | 2023-08-23 | nvidia_ir |
| FY2024 Q3 | 2023-11-21 | 2023-11-21 | 2023-11-21 | nvidia_ir |
| FY2024 Q4 | 2024-02-21 | 2024-02-21 | 2024-02-21 | nvidia_ir |
| FY2025 Q1 | 2024-05-22 | 2024-05-29 | 2024-05-22 | nvidia_ir |
| FY2025 Q2 | 2024-08-28 | 2024-08-28 | 2024-08-28 | nvidia_ir |
| FY2025 Q3 | 2024-11-20 | 2024-11-20 | 2024-11-20 | nvidia_ir |
| FY2025 Q4 | 2025-02-26 | 2025-02-26 | 2025-02-26 | nvidia_ir |
| FY2026 Q1 | 2025-05-28 | 2025-05-28 | 2025-05-28 | nvidia_ir |
| FY2026 Q2 | 2025-08-27 | 2025-08-27 | 2025-08-27 | nvidia_ir |
| FY2026 Q3 | 2025-11-19 | 2025-11-19 | 2025-11-19 | nvidia_ir |
| FY2026 Q4 | 2026-02-25 | 2026-02-25 | 2026-02-25 | nvidia_ir |
| FY2027 Q1 | 2026-05-20 | 2026-05-20 | 2026-05-20 | nvidia_ir |

## Official Source URLs

NVIDIA IR guidance releases used:

- FY2024 Q1 release for FY2024 Q2 guidance:
  https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2024/default.aspx
- FY2024 Q2 release for FY2024 Q3 guidance:
  https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2024/default.aspx
- FY2024 Q3 release for FY2024 Q4 guidance:
  https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2024/default.aspx
- FY2024 Q4 release for FY2025 Q1 guidance:
  https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2024/
- FY2025 Q1 release for FY2025 Q2 guidance:
  https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2025/default.aspx
- FY2025 Q2 release for FY2025 Q3 guidance:
  https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2025/default.aspx
- FY2025 Q3 release for FY2025 Q4 guidance:
  https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2025/default.aspx
- FY2025 Q4 release for FY2026 Q1 guidance:
  https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2025/
- FY2026 Q1 release for FY2026 Q2 guidance:
  https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2026/
- FY2026 Q2 release for FY2026 Q3 guidance:
  https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2026/default.aspx
- FY2026 Q3 release for FY2026 Q4 guidance:
  https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2026/default.aspx
- FY2026 Q4 release for FY2027 Q1 guidance:
  https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2026/

Actual source:

- SEC companyfacts for NVIDIA CIK 0001045810:
  https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json

Additional official fixture source:

- NVIDIA preliminary FY2023 Q2 results, used only as a manual-review parser
  fixture:
  https://nvidianews.nvidia.com/news/nvidia-announces-preliminary-financial-resultsfor-second-quarter-fiscal-2023
- SEC/NVIDIA CFO commentary fixture, used only to test explicit range parsing:
  https://www.sec.gov/Archives/edgar/data/1045810/000104581012000008/q412cfocommentary.htm

## Current Limitations

- Date availability is day-level only; phase 2A does not preserve intraday
  release timestamps.
- The current validated dataset stops at 12 continuous quarters. Earlier
  quarters are not guessed or filled.
- All current dataset guidance rows are point-plus-minus-percent. Explicit
  range and absolute-tolerance formats are supported by tests but do not appear
  in these 12 recent NVIDIA IR rows.
- Q4 values are calculated from SEC annual less Q1-Q3 facts, not copied from a
  standalone Q4 SEC fact.
- This dataset is ready for the next phase's simple guidance midpoint and
  historical guidance beat baselines, but it is small and not yet a sufficient
  basis for broad machine-learning claims.
