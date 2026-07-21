# Dashboard Demo Data

This directory contains a small, read-only subset of accepted research artifacts for offline portfolio demonstrations.

- Values are copied from the validated `data/processed/` outputs.
- The 18-quarter target history, 10-quarter OOS predictions, interval results, and 66-row frozen reproduction are unchanged.
- The lineage table is trimmed from 12,348 candidate rows to the 54 rows actually included in the accepted modeling dataset.
- Included lineage keeps official source text, source URL, publication date, source period, accession metadata, and project-relative snapshot reference.
- Full SEC and investor-relations response bodies are not bundled; they remain in the Git-ignored snapshot archive.
- No value is synthesized, imputed, interpolated, forward-filled, or zero-filled for the demo.

Rebuild from accepted local artifacts with:

```bash
python scripts/build_dashboard_demo_data.py
```
