# Project Architecture

## Three Deliberately Separate Workflows

```mermaid
flowchart TB
    subgraph S[Official evidence layer]
      A[SEC filings and official IR materials] --> B[Unique non-overwriting snapshots]
      B --> C[Fiscal mapping and source normalization]
    end

    subgraph H[v1.0 historical research]
      C --> D[Historical guidance and actuals]
      C --> E[Azure reported and AWS YoY]
      D --> F[Historical as-of joins]
      E --> F
      F --> G[Guidance and Historical Beat baselines]
      F --> R[Fixed Ridge research]
      G --> W[Expanding one-step walk-forward]
      R --> W
      W --> U[Small-sample interval research]
    end

    subgraph P[v1.1 prospective local workflow]
      I[Current guidance and optional Consensus] --> J[Timezone-aware as-of validation]
      D --> J
      J --> K[Historical Beat service]
      K --> L[Preview]
      L --> M[Authoritative recalculation]
      M --> N[Append-only locked forecast store]
      O[Official actual input] --> Q[Postmortem evaluation]
      N --> Q
      Q --> T[Append-only Postmortem store]
    end

    subgraph X[Public Synthetic Demo]
      X1[Fixed synthetic JSON bundle] --> X2[Canonical JSON and SHA-256 validation]
      X2 --> X3[Read-only Current Forecast and Postmortem views]
    end

    U --> V[Streamlit research dashboard]
    N --> V
    T --> V
    X3 --> V
```

## Leakage Boundaries

1. Raw source availability is evaluated before any feature or forecast computation.
2. v1.0 historical evaluation preserves its accepted date-level reconstruction rules.
3. v1.1 uses timezone-aware UTC timestamps. Exact-time evidence must be no later than `forecast_as_of_at`; same-day `date_only` evidence is excluded.
4. Historical Beat receives only earlier quarters whose actual revenue was already officially available.
5. The current target quarter and all future quarters are excluded from history.
6. Walk-forward scalers fit within each training fold. No test row influences preprocessing.
7. Actual revenue is unavailable to a locked prospective forecast and enters only the later Postmortem workflow.

## Storage And Integrity Boundaries

- Official snapshots use unique names and are not overwritten.
- A Local Research lock is append-only through the application, atomically written, and tamper-evident through content hashes.
- `superseded_by` is derived by scanning newer manifests; older manifests are never rewritten.
- Postmortems use a distinct schema and store, and reference a strictly verified locked forecast manifest.
- Public Demo JSON uses `record_type=synthetic_demo_bundle`, not a locked-forecast or Postmortem schema.
- Public Demo never reads or writes `data/forecasts/`.

## Code Snapshot Boundary

When a Git commit is unavailable, a locked forecast records `git_commit.status=unavailable` and a stable SHA-256 over the explicitly configured current-forecast code and configuration files. Data directories, caches, absolute paths, and unrelated code are excluded from this hash.

## Runtime Profiles

The Dashboard selects one complete data profile:

- `full`: validated local processed artifacts, enabling Local Research Mode.
- `demo`: checked-in historical demo artifacts plus fixed v1.1 synthetic examples, enabling Public Demo Mode.

Profiles are never mixed. Startup is offline, performs no live download, and does not train a model.
