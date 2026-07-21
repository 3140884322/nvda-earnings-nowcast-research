# Deployment Safety Checklist

## Runtime

| Check | Status | Evidence |
| --- | --- | --- |
| Public profile is read-only | Passed | Public pages load only fixed `data/demo` files. |
| No live download at startup | Passed | Live SEC/IR scripts are not called by `app.py`. |
| No model training at startup | Passed | Dashboard reads accepted historical artifacts only. |
| No arbitrary local file reader | Passed | UI exposes no path or file-upload control. |
| Missing files fail clearly | Passed | Loaders show a bounded validation error and generate no substitute data. |
| Local/private stores isolated | Passed | Public Demo does not read or write `data/forecasts/`. |

## Synthetic Demo

| Check | Status | Evidence |
| --- | --- | --- |
| Explicit synthetic flags | Passed | Forecast, Postmortem, and bundle manifest require `is_synthetic=true`. |
| Separate schema | Passed | Bundle uses `record_type=synthetic_demo_bundle`. |
| Hash verification | Passed | Canonical JSON, content hashes, and manifest hash are checked before display. |
| No real identity | Passed | No real fiscal target, Forecast ID, official URL, or private Consensus is present. |
| No persistence | Passed | Synthetic views have no input or save controls. |

## Secrets And Privacy

- `.env`, `.env.*`, `.streamlit/secrets.toml`, private forecast stores, and manual Consensus are Git-ignored.
- The Dashboard needs no secret. Live clients remain separate and require runtime environment configuration.
- Source references shown by the UI are safe relative references or filenames, never local absolute paths.
- Public release validation detects non-placeholder emails, local user paths, suspected secret assignments, symbolic links, private data roots, and files over 10MB.

## Release Packaging

- `scripts/build_public_release.py` copies only an explicit allowlist.
- The public test profile is also allowlisted and uses only checked-in fixtures and `data/demo`; production-pipeline tests remain in the development workspace.
- It excludes raw, processed, snapshots, review, forecasts, manual Consensus, environments, caches, logs, and `dist`.
- Existing output is not overwritten unless `--clean` targets a child of this project's `dist/`.
- Build staging is validated before atomic placement.
- `public_release_manifest.json` records relative paths, sizes, and SHA-256 hashes.
- The builder runs no Git command, upload, deployment, or external copy operation.

## Manual Pre-Publication Gate

1. Run the full offline pytest suite with `SEC_USER_AGENT` unset.
2. Run `python -m pip check`.
3. Build the release with the allowlist tool.
4. Re-run the release validator independently.
5. Launch Public Demo from the release and inspect desktop and 390px layouts.
6. Confirm no real locked forecasts or Postmortems exist in the release.
7. Review `public_release_manifest.json` before manual synchronization.

Passing these checks establishes packaging hygiene, not model accuracy or production readiness.
