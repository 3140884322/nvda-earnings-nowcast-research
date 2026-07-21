# NVIDIA Earnings Nowcast Research

An auditable NVIDIA earnings nowcast research system that combines official filings, management guidance, cloud demand signals, strict as-of backtesting, and transparent evidence lineage.

This portfolio project asks a narrow question: can information available before an NVIDIA earnings release improve on the company's revenue guidance midpoint? The answer in the current sample is nuanced. A simple Historical Guidance Beat baseline produced the lowest out-of-sample error; AWS growth added exploratory signal; small-sample prediction intervals remained too conservative for production use.

**Research prototype. Not investment advice. No stock-price prediction, trade execution, or recommendation is produced.**

## At A Glance

| Item | Validated result |
| --- | --- |
| Historical sample | 18 consecutive NVIDIA fiscal quarters, FY2022 Q4 to FY2027 Q1 |
| Strict out-of-sample evaluation | 10 one-step-ahead quarters |
| Point models compared | Guidance Midpoint, Historical Beat, Ridge A/B/C |
| Official external signals | Microsoft Azure reported growth and Amazon AWS YoY growth |
| Best point forecast in this sample | Historical Guidance Beat baseline |
| Best point-model revenue MAE | USD 0.688B |
| Guidance Midpoint revenue MAE | USD 2.315B |
| Prediction interval conclusion | `research_inconclusive` |
| Automated verification | 356 offline tests plus lineage and as-of validation |

## Research Question

NVIDIA issues revenue guidance before each target quarter closes. The project tests whether two kinds of public information improve that starting point:

1. NVIDIA's historical percentage beat relative to its own guidance midpoint.
2. Reported Azure and AWS growth available by the forecast cutoff.

The Guidance Midpoint is the essential baseline because it is public, contemporaneous, reproducible, and already summarizes management's information set. Any more complex method must beat it on the same out-of-sample quarters to claim incremental value.

## Final Findings

- Guidance Midpoint systematically understated actual revenue in the 10-quarter OOS sample, with a revenue bias of USD -2.315B.
- Historical Beat achieved USD 0.688B MAE versus USD 2.315B for Midpoint, a 70.3% historical MAE improvement on the same quarters.
- Ridge B, using AWS YoY growth only, improved MAE by 35.5% versus Midpoint but remained worse than Historical Beat.
- The negative AWS coefficient is a small-sample association, not a causal result.
- Experimental 80% and 90% intervals covered all 10 OOS outcomes, but they were wide and often constrained by small-sample quantile ranks. Their accepted conclusion is `research_inconclusive`.
- Eighteen quarters and ten OOS observations are not enough for statistical-significance or production-readiness claims.

See [Research Findings](docs/research_findings.md) for the plain-language interpretation and [Phase 4C.1 Report](docs/phase4c1_small_sample_interval_report.md) for interval diagnostics.

## Official Data Sources

- SEC EDGAR submissions, companyfacts/XBRL, 8-K exhibits, 10-Q, and 10-K filings.
- NVIDIA official earnings releases and CFO commentary, including SEC-hosted official exhibits.
- Microsoft official earnings materials for Azure reported growth.
- Amazon official earnings materials for AWS year-over-year growth.
- Alphabet, Meta, and TSMC official data are retained in earlier structured-feature research, but they are not inputs to the fixed Phase 4B.5 Ridge comparison.

Raw downloads are stored as immutable, uniquely named snapshots. Public demo artifacts retain official source URLs, exact source text, publication dates, and relative snapshot references without bundling the full 249MB snapshot archive.

## Preventing Future Leakage

- Every feature carries `published_at` and `forecast_as_of_date`.
- Included evidence must satisfy `published_at <= forecast_as_of_date`.
- Historical actuals must satisfy `actual_available_at <= forecast_as_of_date`.
- Walk-forward evaluation uses expanding training windows and one-step-ahead forecasts.
- Each fold fits its `StandardScaler` on training rows only.
- No random split, shuffle, future revision, interpolation, forward fill, or zero fill is used.
- A frozen Phase 4A dataset and 66 historical predictions guard reproducibility after later data expansion.

## Architecture

The staged system moves official evidence through immutable snapshots, fiscal mapping, as-of validation, datasets, models, diagnostics, and a read-only research UI.

```mermaid
flowchart LR
    A[Official SEC and IR sources] --> B[Immutable snapshots]
    B --> C[Fiscal mapping and as-of validation]
    C --> D[Guidance and actual dataset]
    C --> E[Azure and AWS features]
    D --> F[Baselines and fixed Ridge research]
    E --> F
    F --> G[Walk-forward backtesting]
    G --> H[Uncertainty research]
    H --> I[Read-only Streamlit dashboard]
```

The detailed architecture and leakage boundaries are in [Project Architecture](docs/project_architecture.md).

## Dashboard

![NVIDIA Earnings Nowcast research overview](docs/assets/dashboard_overview.png)

The Dashboard is bilingual, read-only, and offline by default. It shows point-model comparisons, Historical Beat explainability, cloud-growth diagnostics, experimental intervals, source lineage, and limitations. It does not download live data or train a model at startup.

## Run Locally

Python 3.11 to 3.13 is supported.

```bash
git clone <repository-url>
cd 008-nvda_earnings_nowcast
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The app prefers validated files in `data/processed/`. A fresh portfolio clone falls back to the checked-in `data/demo/` bundle as a complete profile; it never mixes files from the two profiles.

## Run Tests

```bash
python -m pytest --collect-only -q
env -u SEC_USER_AGENT python -m pytest -q
```

Default tests are offline and do not require SEC credentials or network access.

## Repository Structure

```text
.
├── app.py                         # Read-only bilingual Streamlit dashboard
├── config/companies.yaml          # Company identifiers and official endpoints
├── data/
│   ├── demo/                      # Small, authentic, sanitized dashboard bundle
│   ├── processed/                 # Generated research artifacts, Git-ignored
│   ├── raw/                       # Raw working data, Git-ignored
│   ├── review/                    # Explicit review queues
│   └── snapshots/                 # Immutable official downloads, Git-ignored
├── docs/                          # Phase reports and portfolio documentation
├── scripts/                       # Explicit live-download and offline-build commands
├── src/                           # Data, validation, model, and reporting modules
├── tests/                         # Offline unit and integration tests
└── requirements.txt
```

## Reproducibility And Deployment

- `data/demo/` is a read-only subset of accepted processed artifacts, not synthetic data.
- `data/snapshots/`, `data/raw/`, and `data/processed/` remain outside Git because they are generated or large.
- `.env` and `.streamlit/secrets.toml` are ignored. The Dashboard needs no runtime secret.
- Missing or inconsistent artifacts produce an explicit, friendly error; no substitute values are generated.
- See [Deployment Safety Checklist](docs/deployment_safety_checklist.md) and [Demo Script](docs/demo_script.md).

## Known Limitations

- The validated history contains only 18 quarters and 10 common OOS quarters.
- NVIDIA's AI-growth regime may make older relationships structurally unstable.
- Historical guidance behavior may not persist.
- Azure and AWS metrics can change disclosure definitions over time.
- Prediction intervals are wide, rank-limited, and not production calibrated.
- The demo bundle supports research presentation, not live ingestion or current-quarter forecasting.
- No result establishes causality, statistical significance, stock-price direction, or trading profitability.

## Responsible Use

This model is an earnings nowcast based on public information. It is not investment advice and does not guarantee stock-price direction. The repository is an AI-assisted research and data-engineering portfolio project, not a production investment platform.
