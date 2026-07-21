# v1.1 User Guide

## 1. What v1.1 Solves

v1.1 turns the accepted historical Historical Beat baseline into a controlled prospective revenue-research workflow. It records what was known at a specific time, calculates a preview, locks a non-overwriting forecast package locally, and later evaluates it against an official actual result.

## 2. Historical Research Versus Current Forecast

Historical pages summarize 18 completed quarters and 10 walk-forward OOS tests. The Current Quarter page is prospective: it must not know target-quarter actual revenue. Historical metrics are not a claim about future live accuracy.

## 3. Public Demo Versus Local Research

Public Demo loads fixed synthetic Current Forecast and Postmortem examples. It has no editable production form, lock button, private history, or save operation. Local Research Mode is enabled only when a complete validated local `data/processed` profile is present.

## 4. Install And Start

```bash
git clone https://github.com/3140884322/nvda-earnings-nowcast-research.git
cd nvda-earnings-nowcast-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## 5. Enter Guidance

In Local Research Mode, select the exact NVIDIA fiscal quarter and enter guidance low, high, official source name or URL, publication timestamp, timezone, and availability precision. Amounts are normalized to Decimal USD billions.

## 6. Guidance Midpoint Normalization

The authoritative midpoint is `(guidance_low + guidance_high) / 2`. A separately supplied published midpoint is only a consistency check. If it disagrees with the normalized value, the input is rejected.

Example: low 90 and high 100 produce midpoint 95. The lock stores both original inputs and the normalized result.

## 7. Optional Consensus

Consensus is manual and optional. Revenue, source, and `consensus_observed_at` must appear together. Analyst low/high are optional, but low cannot exceed high. A Consensus outside that range raises a warning rather than silently changing the value.

## 8. Set `forecast_as_of_at`

Enter the local calendar date, wall-clock time, and supported IANA timezone. The application converts the result to timezone-aware ISO 8601 UTC. Daylight-saving ambiguous or nonexistent wall times are rejected.

## 9. `exact_time` And `date_only`

Use `exact_time` only when an official timestamp is verifiable. For `date_only`, a source dated before the forecast date can be used; a same-day source is conservatively excluded. Do not invent a time to make a same-day source eligible.

## 10. As-Of Rule

Every v1.1 dependency must satisfy `source_available_at <= forecast_as_of_at`. The target quarter, later quarters, and historical actuals first published after the cutoff are excluded.

## 11. Preview Forecast

Preview validates fiscal mapping, normalized amounts, source times, target exclusion, historical availability, code hash, and sample count. It shows Guidance Midpoint, Historical Beat, optional Expectations Gap, included quarters, and explicit failures.

## 12. Evidence Strength

Evidence Strength is a configured data-sufficiency indicator:

- High: at least 20 validated historical quarters.
- Medium: 12 to 19.
- Low: 8 to 11.
- Insufficient: fewer than 8 or a critical as-of/completeness failure.

This is not a probability that the forecast will be correct and is not statistically calibrated.

## 13. Lock A Forecast

Review the preview, check the research-only confirmation, and lock. The service recalculates authoritatively from current validated dependencies. If inputs changed, the preview is stale and cannot be used as authority.

## 14. Append-Only And Tamper-Evident

The application creates a new directory and never overwrites an old one. Files are written atomically, then verified with SHA-256 hashes. This is append-only through the application and tamper-evident, not an absolute filesystem immutability guarantee.

## 15. Forecast ID And Manifest Hash

After a successful lock, record the Forecast ID, UTC creation time, manifest hash, and safe relative reference. Reopening the record verifies each file and the manifest. A modified file fails integrity validation.

## 16. Code Snapshot Hash

When a Git commit is unavailable, the package records that status honestly and stores a stable SHA-256 over the configured current-forecast code and configuration paths. Data, caches, and absolute local paths are excluded.

## 17. Create A Postmortem

After an official result is public, select the corresponding verified forecast, enter exact actual revenue, official source, timestamp, and precision, then preview and save. A Postmortem cannot precede the forecast cutoff or reference a mismatched quarter.

## 18. Error Definitions

- Signed forecast error = locked forecast minus actual.
- Absolute error = absolute value of signed error.
- Absolute percentage error = absolute error divided by actual, times 100.
- Improvement versus baseline = baseline absolute error minus forecast absolute error.

Positive signed error means the revenue forecast was too high. Positive improvement means the forecast was closer than the comparison baseline.

## 19. Synthetic Demo And Privacy

The Public Demo is illustrative, not a real NVIDIA forecast or investment result. Never publish `data/forecasts/`, `data/manual_consensus.csv`, `.env`, `.streamlit/secrets.toml`, raw snapshots, or local processed/review data. Use the release builder and safety validator.

## 20. Common Errors, Limits, And Responsible Use

- Same-day `date_only` evidence: obtain a verified exact time or move the forecast cutoff to a later date.
- Incomplete Consensus: provide value, source, and observation time together or disable it.
- Stale preview: preview again before locking.
- Insufficient history: do not bypass the rule or substitute a full-sample mean.
- Integrity failure: treat the record as untrusted and preserve it for audit.
- Missing file: restore the validated local profile; the app will not fabricate a replacement.

The system has only 18 historical quarters, 10 OOS tests, no calibrated production interval, and no completed real prospective record. Revenue accuracy is not stock-price accuracy.

This model is an earnings nowcast based on public information. It is not investment advice and does not guarantee stock-price direction.
