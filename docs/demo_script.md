# Interview Demo Script

## 30-Second Introduction

I built an AI-assisted, auditable NVIDIA earnings-nowcast research system using only official SEC and investor-relations data. The project reconstructs what was knowable at each historical forecast date, compares simple baselines with fixed Ridge models on 10 walk-forward quarters, and exposes every included feature through source lineage. The strongest result was a simple Historical Beat baseline, while the uncertainty study remained inconclusive. The point is disciplined evidence and honest evaluation, not a trading signal.

## Two-Minute Version

1. **Problem:** NVIDIA provides revenue guidance, so I asked whether prior guidance behavior and public cloud-growth data improve that midpoint.
2. **Data:** I collected official SEC filings, companyfacts, earnings exhibits, and official Microsoft and Amazon disclosures. Every source has publication time, retrieval time, fiscal mapping, and immutable snapshot lineage.
3. **Leakage control:** Each row is reconstructed as of the forecast date. Training is expanding-window and one-step-ahead. Scalers are fit inside each fold, and future actuals or revisions are excluded.
4. **Results:** On 10 common OOS quarters, Midpoint MAE was USD 2.315B, Historical Beat was USD 0.688B, and AWS-only Ridge was USD 1.494B. Historical Beat was best.
5. **Uncertainty:** The experimental intervals covered every outcome but were too wide and small-sample constrained, so the conclusion stayed `research_inconclusive`.
6. **Delivery:** The bilingual Dashboard is read-only and offline. It shows metrics, fold evidence, lineage, and limitations without training a model at runtime.

## Five-Minute Demo Route

### 0:00-0:40 - Research Overview

- Open **Research Overview**.
- Point to 18 historical quarters, 10 OOS quarters, and Historical Beat as the best point model.
- State the disclaimer and explain that the latest historical row is not presented as a live forecast.

### 0:40-1:35 - Point Forecasts

- Open **Point Forecasts**.
- Compare actual revenue with all five fixed models.
- Show MAE: Midpoint USD 2.315B, Historical Beat USD 0.688B, Ridge B USD 1.494B.
- Emphasize that all models use the same test quarters.

### 1:35-2:20 - Historical Beat

- Open **Historical Beat**.
- Explain the formula: guidance midpoint multiplied by one plus the expanding historical beat mean.
- Show the fold table and history count increasing from 8.
- Point out that each historical actual was available by the forecast cutoff.

### 2:20-3:05 - External Signals

- Open **External Signals**.
- Show Azure reported and AWS YoY growth.
- Explain that Ridge B improved on Midpoint but did not beat Historical Beat.
- Call out the negative AWS coefficient as non-causal.

### 3:05-3:45 - Prediction Intervals

- Open **Prediction Intervals**.
- Show 80% and 90% bands.
- Explain why 100% coverage with very wide bands is not successful calibration.

### 3:45-4:35 - Evidence And Lineage

- Open **Evidence & Lineage**.
- Select a quarter, model, and feature.
- Show exact official text, source document, publication date, and relative snapshot reference.
- Explain the `published_at <= forecast_as_of_date` rule.

### 4:35-5:00 - Data Quality And Close

- Open **Data Quality**.
- Summarize frozen reproduction, offline tests, missing-value policy, and limitations.
- Close with: more verified history would add more value than a more complex model.

## Interview Questions

### Why not use a random split?

Quarterly disclosures arrive in sequence. A random split would allow later regimes and source definitions to influence earlier predictions. Expanding-window evaluation matches the actual forecasting workflow.

### What is future leakage here?

Leakage means using a fact, revision, scaler statistic, or target outcome that was not available at the historical forecast cutoff. The project prevents this with publication timestamps, actual-availability dates, fold ordering, and lineage checks.

### Why did a simple model beat Ridge?

NVIDIA's historical guidance conservatism was directly related to the target. With only 18 rows, Ridge coefficients are more exposed to time trends, omitted variables, and regime changes. Simplicity reduced estimation noise.

### Why not use XGBoost?

Eighteen rows cannot support a credible nonlinear model comparison. A more flexible model would add degrees of freedom without enough independent observations to estimate or validate them.

### Why is 100% interval coverage not necessarily good?

Coverage can be increased by widening the range. These intervals covered every outcome but were broad and quantile-rank limited, so they did not demonstrate useful production calibration.

### How was the data validated?

Each number retains official source URL, exact text or XBRL concept, publication time, snapshot, fiscal period, and review status. Business rules reject YTD-as-quarter mistakes, future publication dates, unresolved conflicts, missing sources, and silent zero filling.

### What did Codex do?

Codex assisted with implementation, fixture construction, repetitive data-pipeline work, test generation, documentation, and UI iteration. Its output was treated as work to inspect and verify, not as an authority.

### What decisions did you make personally?

I defined the research question, split the work into acceptance phases, specified financial-data semantics, set anti-leakage rules, designed acceptance tests, challenged inconsistent results, interpreted the evidence, and decided the product scope. The development was AI-assisted; the judgment and acceptance responsibility remained human.

### Why is this relevant to a Data Analyst role?

It demonstrates source reconciliation, temporal data modeling, quality controls, reproducible metrics, stakeholder-friendly visualization, and the ability to explain why a result is limited rather than oversell it.

### What is missing before production use?

More historical regimes, automated source-change monitoring, independent validation, stronger interval calibration evidence, operational observability, security review, and a defined governance process. The current project should remain a research prototype.
