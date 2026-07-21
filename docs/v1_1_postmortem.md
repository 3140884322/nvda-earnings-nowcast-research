# Post-Earnings Review Contract

This module evaluates a previously locked revenue forecast. It does not rerun the
forecast model, evaluate stock-price performance, or produce investment advice.

## Source And Availability

- The source forecast is loaded by `forecast_id` with strict integrity verification.
- `source_forecast_manifest_hash` binds every review to the exact verified forecast.
- Exact-time actual results require `actual_published_at > forecast_as_of_at`.
- Date-only actual results on the forecast UTC date are rejected conservatively.
- Revenue is normalized with `Decimal` to USD billions using `ROUND_HALF_EVEN`.

## Error Formulas

All amount errors are in USD billions.

```text
forecast_signed_error = locked_forecast_revenue - actual_revenue
absolute_error = abs(forecast_signed_error)
absolute_percentage_error = absolute_error / actual_revenue * 100

guidance_midpoint_signed_error = guidance_midpoint - actual_revenue
guidance_midpoint_absolute_error = abs(guidance_midpoint_signed_error)
forecast_improvement_vs_guidance = guidance_midpoint_absolute_error - absolute_error

consensus_signed_error = consensus_revenue - actual_revenue
consensus_absolute_error = abs(consensus_signed_error)
forecast_improvement_vs_consensus = consensus_absolute_error - absolute_error
```

For a signed error, positive means the reference forecast overestimated actual
revenue and negative means it underestimated actual revenue. For an improvement
field, positive means the locked forecast was more accurate than the named baseline;
negative means it was less accurate.

## Direction Fields

```text
predicted_above_guidance = locked_forecast_revenue > guidance_midpoint
actual_above_guidance = actual_revenue > guidance_midpoint
guidance_direction_correct = predicted_above_guidance == actual_above_guidance
```

The equivalent Consensus fields are null when Consensus was unavailable in the
locked forecast. Direction correctness does not imply that the revenue value was
accurate.

## Revenue Error Classification

Thresholds are configured in `config/current_forecast.yaml`:

| Absolute percentage error | Classification |
| --- | --- |
| `<= 1%` | `very_close` |
| `> 1%` and `<= 3%` | `close` |
| `> 3%` and `<= 5%` | `moderate_error` |
| `> 5%` | `large_error` |

This classification describes revenue forecast error only. It does not measure
stock-price prediction accuracy or investment performance.

## Storage Contract

Postmortems are stored separately from locked forecasts under:

```text
data/forecasts/postmortems/<fiscal_quarter>/<forecast_id>/
  <timestamp>_<postmortem_id>/
    actual_input.json
    evaluation.json
    lineage.json
    manifest.json
```

Application writes are append-only and non-overwriting. Canonical JSON SHA-256
hashes make later changes detectable. Revisions use `supersedes`; reverse
`superseded_by` links are derived dynamically without modifying older records.
