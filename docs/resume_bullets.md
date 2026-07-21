# Resume Project Descriptions

## Data Analyst Version

**Title:** NVIDIA Earnings Nowcast Research Dashboard | Python, pandas, SQL-style data modeling, Plotly, Streamlit

- Built an auditable quarterly research dataset covering 18 consecutive NVIDIA fiscal quarters from official SEC and investor-relations disclosures, with 100% included-row lineage and as-of validation.
- Designed strict expanding-window evaluation across 10 common OOS quarters; identified Historical Guidance Beat as the best point baseline, reducing historical revenue MAE by 70.3% versus the raw guidance midpoint in the accepted sample.
- Delivered a bilingual, offline Streamlit Dashboard and 350+ automated tests covering fiscal mapping, source availability, leakage prevention, missing-data behavior, metrics, and reproducibility.

**Stack:** Python, pandas, Plotly, Streamlit, pytest, Pydantic, SEC XBRL/JSON, Git

## Financial Data / Risk Analytics Version

**Title:** Auditable NVIDIA Earnings Nowcast and Model-Risk Research | Python, SEC EDGAR, scikit-learn

- Reconciled management guidance, actual revenue, and cloud-demand disclosures across NVIDIA and four hyperscalers, preserving official source dates, XBRL concepts, accession identifiers, immutable snapshots, and review status.
- Implemented date-level as-of controls, expanding one-step-ahead folds, training-only scaling, frozen reproductions, and common-quarter model comparisons to prevent future-data leakage.
- Evaluated five fixed point models and small-sample prediction intervals on 10 OOS quarters; documented the winning simple baseline while retaining `research_inconclusive` for intervals despite 100% historical coverage.

**Stack:** Python, pandas, scikit-learn, Pydantic, pytest, Streamlit, Plotly, SEC EDGAR

## AI-Assisted Automation Version

**Title:** AI-Assisted Financial Research Pipeline with Evidence Lineage | Python, Codex, Streamlit

- Directed an AI-assisted, acceptance-driven build from source ingestion through reporting, defining phase boundaries, financial-data semantics, leakage controls, and evidence requirements before implementation.
- Automated repetitive extraction, normalization, fixture, audit, and regression-test workflows while keeping conflicts, unavailable data, and manual review explicit rather than silently imputing values.
- Packaged 18 validated quarters, 10 OOS evaluations, official-source lineage, and 350+ offline tests into a reproducible portfolio demo with bilingual explanations and deployment-safety checks.

**Stack:** Python, Codex-assisted development, pandas, scikit-learn, Pydantic, pytest, Streamlit, Plotly

## Accuracy Notes

- The project is a research prototype, not a live investment system.
- Results are historical and not statistically significant.
- No real trading return, stock-price forecast, or production deployment is claimed.
