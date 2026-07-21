# Five-Minute Interview Demo

## 30 Seconds: Position The Project

"This is an auditable NVIDIA revenue nowcast research system. It starts with management guidance, enforces what was knowable at each forecast cutoff, compares simple and Ridge approaches through expanding walk-forward tests, and lets a reviewer trace every included signal to official evidence. v1.1 also adds a disciplined prospective workflow, while the public app shows only clearly labeled synthetic examples."

State immediately: this is a research prototype, not investment advice, and it has no real prospective performance record yet.

## 2 Minutes: v1.0 Historical Research

1. Open **Research Overview** and point to 18 consecutive quarters and 10 common OOS quarters.
2. Open **Point Forecasts**. Explain why Guidance Midpoint is the minimum credible baseline.
3. Show Historical Beat as the best point baseline in this sample: USD 0.688B MAE versus USD 2.315B for Midpoint.
4. Show Ridge B as an exploratory AWS-growth comparison, not the winner and not a causal claim.
5. Open **Evidence & Lineage** and show `published_at <= forecast_as_of_date` for included records.
6. Open **Prediction Intervals**. Explain that 100% historical coverage came with wide intervals, so the result is `research_inconclusive`.

## 2 Minutes: Current Forecast Workflow

In Public Demo Mode, open **Current Quarter Forecast**.

1. Point to the **Synthetic Demo** warning. It is not a real NVIDIA quarter or forecast.
2. Show synthetic guidance low/high and the automatically normalized midpoint.
3. Explain Historical Beat as an expanding mean of earlier officially available results.
4. Show the optional synthetic Consensus and Expectations Gap.
5. Explain that Evidence Strength is data sufficiency, not forecast-success probability.
6. Explain the real Local Research flow: timezone-aware source checks, preview, authoritative recalculation, atomic append-only lock, content hashes, and code snapshot hash.

Do not imply that the public example is locked or that a real Forecast ID exists.

## 1 Minute: Postmortem

Open **Post-Earnings Review**.

1. Point to the synthetic-result warning.
2. Show signed error, absolute error, APE, and improvement versus Guidance and Consensus.
3. Explain that a real Local Postmortem can only be created after an official actual is published and must reference an integrity-verified locked forecast.
4. Clarify that revenue direction versus Guidance or Consensus is not stock-price direction or investment performance.

## Close With Limits

"The strongest lesson is methodological: timestamp discipline, simple baselines, and evidence lineage matter more than adding models to a tiny dataset. The next real research need is more prospective quarters, not more algorithm complexity."

## Common Interview Questions

**Why not a random split?**  A random split lets later regimes and disclosures influence earlier predictions. Earnings nowcasting is ordered in time, so every test quarter must be predicted from earlier information only.

**What is future leakage?**  It is using a source, revision, actual result, scaler statistic, or model decision that was not available at the forecast cutoff.

**Why did a simple model beat Ridge?**  With 18 rows, stable historical under-guidance behavior carried more repeatable signal than noisy external-feature coefficients.

**Why not XGBoost?**  The sample is far too small to justify a flexible learner. It would add tuning degrees of freedom without credible validation power.

**Why can 100% interval coverage be bad?**  Coverage can be achieved by making intervals very wide. Calibration needs both reliable coverage and useful sharpness across more observations.

**How is the data verified?**  Official source snapshots, publication timestamps, fiscal mapping, normalized units, row-level lineage, as-of filters, review queues, and offline regression tests.

**What did Codex do?**  Codex assisted with implementation, test scaffolding, documentation, and iterative verification under explicit requirements.

**What did you do?**  I defined the research question, split the work into acceptance phases, specified data definitions, set leakage controls, reviewed sources and edge cases, challenged inconsistent results, and decided how findings should be interpreted and presented.

**Why is this relevant to a Data Analyst role?**  It demonstrates source evaluation, time-aware data modeling, reconciliation, quality controls, reproducible metrics, and communication to nontechnical reviewers.

**What is missing for production?**  More real prospective quarters, operational source monitoring, independent review, calibrated uncertainty, access control, durable storage, alerting, and formal model-risk governance.
