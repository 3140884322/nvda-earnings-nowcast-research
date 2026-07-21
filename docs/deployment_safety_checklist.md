# Deployment Safety Checklist

## Accepted Scope

This checklist covers a static portfolio deployment of the read-only Dashboard. It does not approve live ingestion, scheduled rebuilding, model training, or investment use.

| Check | Status | Evidence |
| --- | --- | --- |
| UI hides local absolute paths | Passed | Lineage references are validated as project-relative and sanitized before display. |
| No personal contact identity is bundled | Passed | Source and snapshot scans found no local username, personal contact value, or stored SEC request identity. |
| Local environment files excluded | Passed | `.env`, `.env.*`, and `.streamlit/secrets.toml` are Git-ignored. |
| Snapshot archive excluded from Git | Passed | `data/snapshots/*` is ignored; only `.gitkeep` is eligible. |
| Raw and processed working data excluded | Passed | `data/raw/*` and `data/processed/*` are ignored. |
| No arbitrary local file input | Passed | `app.py` uses fixed project-relative artifact profiles and exposes no path picker. |
| Missing files fail clearly | Passed | The loader names the missing project-relative artifact profile and generates no substitute values. |
| No default live download | Passed | The Dashboard imports no download script and makes no network request. |
| No default model training | Passed | The Dashboard reads accepted CSVs and reports only; it fits no model or scaler. |
| No public URL claim | Passed | Documentation provides a startup command, not a claimed hosted endpoint. |
| Current forecast is availability-gated | Passed | Without a complete current-quarter row, the UI explicitly shows unavailable. |
| Research disclaimer visible | Passed | English and Chinese views state that the project is a research prototype and not investment advice. |

## Data Profiles

- **Full profile:** generated artifacts in `data/processed/`, used in the research workspace.
- **Demo profile:** a checked-in, read-only subset in `data/demo/`, used when the full profile is absent.
- The loader selects one complete profile. It never combines a partial full profile with demo files.
- Demo rows preserve accepted research values and source lineage. No synthetic result is inserted.

## Secret Handling

The read-only Dashboard needs no secret. Live SEC scripts remain separate command-line tools and require an environment-provided contact identity. A real value must never be committed to source, fixtures, snapshots, documentation, or deployment configuration.

## Deployment Operator Checks

1. Deploy only tracked source, docs, tests, and `data/demo/`.
2. Confirm ignored directories are absent from the build context.
3. Run the complete offline test suite with the SEC environment variable removed.
4. Verify the app starts without network access.
5. Recheck desktop and 390px layouts after any Streamlit or Plotly upgrade.
6. Do not enable live ingestion or model training in the web process.
