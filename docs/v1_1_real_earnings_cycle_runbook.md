# v1.1 Real Earnings Cycle Runbook

## A. Before Earnings

1. Confirm the current code snapshot and run the complete offline tests.
2. Identify the exact target NVIDIA fiscal quarter using the validated fiscal calendar.
3. Collect management guidance only from an official release or SEC-hosted official exhibit.
4. Record guidance low/high, source, exact publication time and timezone, or honestly mark `date_only`.
5. If used, record Consensus value, provider/source, and `consensus_observed_at` as one complete group.
6. Choose `forecast_as_of_at` before the target actual is publicly available.
7. Preview and inspect every as-of and data-integrity check.
8. Confirm the target and future quarters are excluded from Historical Beat inputs.
9. Review Historical Sample Count and Evidence Strength without treating them as success probability.
10. Lock the forecast only after the preview is current and eligible.
11. Record Forecast ID, manifest hash, code snapshot hash, and safe relative reference.
12. Capture a research screenshot or external audit note without exposing private paths or Consensus.
13. Do not edit the old package after locking.

## B. Waiting Period

1. Do not revise the locked forecast in place when new information appears.
2. If a materially new forecast is required, create a new package that supersedes the old one.
3. Preserve every earlier version. `superseded_by` is derived from newer manifests rather than written back.
4. Keep new evidence timestamped and separate from the earlier forecast cutoff.
5. Do not interpret revenue direction as a stock-price direction.

## C. After Earnings

1. Collect exact actual revenue from an official release or SEC filing.
2. Record the official actual source and timezone-aware publication time, or honest date precision.
3. Select the corresponding integrity-verified locked forecast.
4. Preview the Postmortem and check quarter matching and temporal order.
5. Verify signed error, absolute error, APE, and baseline-improvement formulas.
6. Save the Postmortem as a separate append-only, tamper-evident package.
7. Record Postmortem ID, manifest hash, and source forecast manifest hash.
8. Compare the revenue forecast with Guidance Midpoint and optional Consensus.
9. Do not convert a better revenue error into an investment-performance claim.
10. Add a separate qualitative research note covering surprises, source changes, and process issues.

## D. Multi-Quarter Evaluation

- One accurate quarter can be luck; one failure does not prove permanent model failure.
- Record at least four consecutive real prospective quarters before drawing even preliminary process conclusions.
- Eight or more consecutive prospective quarters is a more useful minimum for stability review, though still small.
- Continue reporting Guidance Midpoint, Historical Beat, and Consensus on identical eligible quarters.
- Track skipped quarters and source failures instead of removing them from the narrative.
- Never tune the historical algorithm backward from realized prospective errors.
- Review whether Evidence Strength, source completeness, and process exceptions explained any failure.
- Keep revenue-model evaluation separate from stock-price or investment outcomes.

## Cycle Completion Checklist

A quarter is complete only when the original lock verifies, the official actual is traceable, the Postmortem verifies, all timestamps pass, and no old artifact was overwritten.
