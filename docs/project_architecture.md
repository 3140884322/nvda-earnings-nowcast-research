# Project Architecture

## System Flow

```mermaid
flowchart TB
    subgraph S[Official public sources]
        SEC[SEC EDGAR filings and XBRL]
        IR[Company earnings materials]
        TSMC[TSMC monthly disclosures]
    end

    subgraph D[Evidence and data controls]
        SNAP[Immutable unique snapshots]
        META[Source URL, publication time, retrieval time, fiscal period]
        MAP[Fiscal-calendar mapping]
        ASOF[As-of availability validation]
        REVIEW[Explicit unavailable, review, and conflict queues]
    end

    subgraph R[Research datasets]
        GA[NVIDIA guidance and actual revenue]
        EXT[Structured external features]
        TEXT[Official text signals]
        UNIFIED[Unified modeling dataset and lineage]
    end

    subgraph M[Fixed research protocols]
        BASE[Guidance Midpoint and Historical Beat]
        RIDGE[Fixed Ridge A, B, and C]
        WALK[Expanding one-step-ahead backtest]
        PI[Nested residual interval research]
    end

    UI[Read-only bilingual Streamlit Dashboard]

    SEC --> SNAP
    IR --> SNAP
    TSMC --> SNAP
    SNAP --> META
    META --> MAP
    MAP --> ASOF
    ASOF --> GA
    ASOF --> EXT
    ASOF --> TEXT
    ASOF --> REVIEW
    GA --> UNIFIED
    EXT --> UNIFIED
    TEXT --> UNIFIED
    UNIFIED --> BASE
    UNIFIED --> RIDGE
    BASE --> WALK
    RIDGE --> WALK
    WALK --> PI
    WALK --> UI
    PI --> UI
    UNIFIED --> UI

    FUTURE[Evidence published after forecast cutoff] -. blocked .-> ASOF
    TARGET[Target actual and future revisions] -. blocked .-> WALK

    classDef control fill:#fff8e8,stroke:#d97706,color:#202629;
    class ASOF,REVIEW,FUTURE,TARGET control;
```

## Leakage Boundaries

1. **Evidence boundary:** an included source must satisfy `published_at <= forecast_as_of_date`.
2. **Actual-availability boundary:** a historical actual can enter a fold only when `actual_available_at <= forecast_as_of_date`.
3. **Fold boundary:** the latest training forecast date must precede the test forecast date.
4. **Preprocessing boundary:** each fold fits its scaler only on training rows.
5. **Protocol boundary:** model features, `alpha`, and minimum training history are fixed before OOS evaluation.
6. **Reproduction boundary:** the original 12-quarter Phase 4A input and 66 predictions stay frozen while later datasets expand.

## Stage Map

| Stage | Responsibility | Main outputs |
| --- | --- | --- |
| Phase 1 | Source clients, schemas, snapshots, fiscal mapping | Immutable official-source evidence |
| Phase 2 | NVIDIA guidance/actual dataset and baselines | 18-quarter core target table |
| Phase 3 | CapEx, cloud, TSMC, and official-text evidence | Structured features and row-level lineage |
| Phase 4 | Fixed walk-forward point and interval research | 10-quarter OOS predictions and diagnostics |
| Phase 5 | Read-only communication layer | Dashboard, demo bundle, portfolio documentation |

The Streamlit layer reads accepted artifacts. It does not call live endpoints, rebuild datasets, fit scalers, or train models.
