# NVIDIA Earnings Nowcast Research

An auditable NVIDIA earnings nowcast research system that combines official filings, management guidance, cloud demand signals, strict as-of backtesting, and transparent evidence lineage.

In 30 seconds: the project tests whether public information available before an NVIDIA earnings release can improve on management's revenue guidance midpoint. It preserves every source timestamp, prevents future leakage, compares simple and regularized models on the same walk-forward quarters, and exposes the evidence in a bilingual Streamlit app.

**Research prototype. Not investment advice. No stock-price prediction, trade recommendation, or automated execution is produced. The project has no real prospective forecast performance record yet.**

## At A Glance

| Item | Validated result |
| --- | --- |
| Historical sample | 18 consecutive NVIDIA fiscal quarters, FY2022 Q4 to FY2027 Q1 |
| Strict out-of-sample evaluation | 10 one-step-ahead quarters |
| Best point forecast in this sample | Historical Guidance Beat baseline |
| Historical Beat revenue MAE | USD 0.688B |
| Guidance Midpoint revenue MAE | USD 2.315B |
| Exploratory external signal | Microsoft Azure reported growth and Amazon AWS YoY growth |
| Prediction interval conclusion | `research_inconclusive` |
| Evidence control | 100% lineage and as-of validation for included modeling rows |
| Verification | 651 offline tests plus integrity and release scans |

## Research Question And Baseline

NVIDIA publishes a revenue outlook for the next fiscal quarter. The Guidance Midpoint is the essential baseline because it is public, contemporaneous, reproducible, and already summarizes management's information set. A more complex method only adds value if it beats this midpoint on identical, strictly out-of-sample quarters.

The historical research compares:

1. Guidance Midpoint.
2. Historical Guidance Beat, an expanding mean of previously available revenue beats.
3. Fixed Ridge experiments using Azure reported growth and AWS year-over-year growth.

## Final Historical Findings

- Guidance Midpoint systematically understated actual revenue in the 10-quarter OOS sample, with revenue bias of USD -2.315B.
- Historical Beat achieved USD 0.688B MAE versus USD 2.315B for Midpoint, a 70.3% historical improvement on the same quarters.
- Ridge B, using AWS YoY growth only, improved MAE by 35.5% versus Midpoint but remained worse than Historical Beat.
- The negative AWS coefficient is a small-sample association, not a causal result.
- Experimental 80% and 90% intervals covered all 10 OOS outcomes, but were wide and rank-limited. The accepted interval conclusion remains `research_inconclusive`.
- Eighteen quarters and ten OOS observations do not support statistical-significance or production-readiness claims.

See [Research Findings](docs/research_findings.md) and the [Phase 4C.1 Report](docs/phase4c1_small_sample_interval_report.md).

## v1.1 Prospective Workflow

v1.1 adds a disciplined current-quarter research workflow without changing v1.0 historical results:

1. Enter official guidance, its source, and a timezone-aware publication timestamp.
2. Optionally enter a manual Consensus together with source and observation time.
3. Validate every dependency against `forecast_as_of_at`.
4. Preview Guidance Midpoint, Historical Beat, Expectations Gap, and Evidence Strength.
5. In Local Research Mode, authoritatively recalculate and lock an append-only, non-overwriting, tamper-evident forecast package.
6. After official results, create a separately hashed revenue Postmortem.

Guidance Midpoint is always normalized as `(guidance_low + guidance_high) / 2`. Evidence Strength describes data sufficiency, not the probability that a forecast will be correct. Consensus is manual and optional; it is never fetched automatically.

No real v1.1 current-quarter forecast or Postmortem is included in this repository. Future prospective accuracy has not been validated.

## Public Demo And Local Mode

| Capability | Public Demo Mode | Local Research Mode |
| --- | --- | --- |
| Historical dashboard | Read-only validated demo bundle | Read-only full or demo profile |
| Current Forecast | Fixed **Synthetic Demo** only | Validated input, preview, and lock workflow |
| Post-Earnings Review | Fixed synthetic example only | Official actual input and Postmortem save |
| Private Consensus | Never read | Optional manual local input |
| Forecast storage | No reads or writes | Fixed `data/forecasts/` stores |
| Network or model training at startup | Never | Never |

**Synthetic Demo: This is an illustrative example, not a real NVIDIA forecast.** Its synthetic Postmortem is not an investment result, does not use a real Forecast ID, and cannot be saved.

## Official Data And Leakage Controls

Historical inputs come from SEC EDGAR companyfacts and filings, SEC-hosted earnings exhibits, and official NVIDIA, Microsoft, and Amazon earnings materials. Raw downloads are retained locally as uniquely named snapshots.

- v1.0 historical reconstruction uses the accepted historical date-level rules and remains unchanged.
- v1.1 uses timezone-aware `forecast_as_of_at` and source availability timestamps.
- v1.1 accepts a source only when `source_available_at <= forecast_as_of_at`.
- A same-day `date_only` source is conservatively excluded unless an exact official time is verified.
- Historical actuals, target quarters, and future quarters are explicitly filtered.
- Walk-forward folds fit scalers on training rows only; there is no random split or full-sample preprocessing.
- Missing values stay unavailable. There is no zero fill, interpolation, or forward fill.
- Frozen Phase 4A data and 66 historical predictions guard reproducibility.

## Architecture

```mermaid
flowchart LR
    A[Official SEC and IR evidence] --> B[Unique local snapshots]
    B --> C[Fiscal mapping and as-of validation]
    C --> D[v1.0 historical datasets]
    D --> E[Walk-forward research and uncertainty diagnostics]
    C --> F[v1.1 current-quarter input]
    F --> G[Preview and authoritative recalculation]
    G --> H[Append-only locked forecast]
    H --> I[Official actual and Postmortem]
    E --> J[Streamlit dashboard]
    I --> J
    K[Fixed synthetic demo bundle] --> J
```

The [Project Architecture](docs/project_architecture.md) marks the leakage and storage boundaries in detail.

## Dashboard

![NVIDIA Earnings Nowcast research overview](docs/assets/dashboard_overview.png)

The bilingual Streamlit app explains point forecasts, Historical Beat, external signals, experimental intervals, source lineage, current-quarter controls, and Postmortem formulas. Public Demo is fully offline and uses only checked-in read-only data.

## Install And Run

Python 3.11 to 3.13 is supported.

```bash
git clone https://github.com/3140884322/nvda-earnings-nowcast-research.git
cd nvda-earnings-nowcast-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

A public clone loads `data/demo/`. The development workspace prefers a complete `data/processed/` profile and never mixes partial profiles. Startup performs no live download and no model training.

## Test And Release Validation

```bash
python -m pytest --collect-only -q
env -u SEC_USER_AGENT python -m pytest -q
python -m pip check
python scripts/build_public_release.py
python scripts/validate_public_release.py dist/public_release_v1_1
```

The public release builder uses an allowlist and does not run Git, upload files, or write to any external public copy. GitHub Actions runs the offline pytest suite without SEC credentials.

## Repository Structure

```text
.
├── app.py
├── config/
├── data/
│   ├── demo/                   # Checked-in historical and synthetic read-only data
│   ├── forecasts/              # Private local stores, Git-ignored
│   ├── processed/              # Generated working artifacts, Git-ignored
│   └── snapshots/              # Large official source archive, Git-ignored
├── docs/
├── scripts/
│   ├── build_public_release.py
│   └── validate_public_release.py
├── src/
│   ├── current_forecast/
│   └── reporting/
├── tests/
└── requirements.txt
```

## Documentation

- [v1.1 User Guide](docs/v1_1_user_guide.md)
- [Real Earnings Cycle Runbook](docs/v1_1_real_earnings_cycle_runbook.md)
- [v1.1 Release Notes](docs/v1_1_release_notes.md)
- [Public Demo Safety](docs/v1_1_public_demo_safety.md)
- [Deployment Safety Checklist](docs/deployment_safety_checklist.md)
- [Five-Minute Demo Script](docs/demo_script.md)

## Known Limitations

- Only 18 historical quarters and 10 common OOS quarters are validated.
- Historical guidance behavior and cloud-growth relationships may not persist.
- AI-demand growth can create structural breaks across periods.
- Prediction intervals are wide, rank-limited, and not production calibrated.
- Current guidance and Consensus require careful manual entry with official timestamps.
- No real prospective forecast cycle has yet been completed.
- Revenue accuracy does not imply stock-price or investment accuracy.

## Release Status

v1.1 is a portfolio-ready research prototype with an offline Public Synthetic Demo, a protected Local Research workflow, deterministic hashes, public-release safety scanning, and automated offline tests. It is not a live data service or production investment platform.

This model is an earnings nowcast based on public information. It is not investment advice and does not guarantee stock-price direction.
