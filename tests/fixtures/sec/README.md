# SEC Fixtures

These fixtures were generated from raw SEC live smoke-test snapshots already
saved under `data/snapshots/`. The source snapshots were not moved, deleted, or
modified.

Generated files:

- `nvda_submissions_minimal.json`
- `nvda_companyfacts_minimal.json`
- `fixture_manifest.json`

Trimming performed:

- Submissions: kept top-level SEC identity fields and one real recent filing
  each for `8-K`, `10-Q`, and `10-K`; trimmed the rest of the `filings.recent`
  arrays while preserving SEC's array-based JSON structure.
- Companyfacts: kept `cik`, `entityName`, selected `us-gaap` concepts, and a
  small number of real USD rows containing `fy`, `fp`, `form`, `filed`,
  `start`, `end`, `val`, and accession metadata.

The fixtures contain only trimmed SEC response content and relative manifest
paths. Request headers and personal contact metadata are excluded.
