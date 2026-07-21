# NVIDIA Guidance Fixtures

These are trimmed offline fixtures for phase 2A tests.

- `point_plus_minus_guidance.txt` is a trimmed excerpt from NVIDIA's official
  fiscal 2025 first-quarter earnings release.
- `interval_guidance_sec_cfo_commentary.txt` is a trimmed official SEC/NVIDIA
  CFO commentary excerpt for fiscal 2012, used only to prove interval parsing.
- `unparseable_guidance.txt` is a trimmed official NVIDIA preliminary-results
  excerpt for fiscal 2023 Q2. It intentionally exercises the manual-review path
  because it is not one of the supported guidance formats for phase 2A.
- `companyfacts_revenue_fixture.json` is trimmed from the accepted SEC
  companyfacts snapshot and preserves real `Revenues` rows for FY2025.

The fixtures preserve source text or SEC JSON structure needed by tests while
excluding request headers, local paths, and personal contact metadata. Large
unrelated SEC concepts, older periods, display-only HTML, and non-revenue rows
were removed from the fixtures.
