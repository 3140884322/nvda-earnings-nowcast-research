# Phase 2B Guidance Baseline Report

This report only evaluates two simple public-data baselines. It does not implement external features, Ridge regression, complex machine learning, Streamlit, options data, trading, or buy/sell advice.

## Definitions

- Guidance Midpoint Baseline: `point_forecast = guidance_midpoint`.
- Historical Guidance Beat Baseline: for target quarter `t`, compute the mean historical beat percentage from previously completed quarters whose `actual_available_at` is earlier than or equal to `forecast_as_of_date`, then apply it to the current guidance midpoint.
- `min_history_quarters = 3`.
- Error is defined as forecast minus actual revenue. Negative bias means under-forecasting actual revenue.
- Probability outputs are empirical historical frequencies, not machine learning probabilities.

## Coverage

- Input quarters: 18.
- Historical Beat evaluable quarters: 15.
- First target quarter: FY2022 Q4.
- Last target quarter: FY2027 Q1.

## Metrics

| Baseline | Scope | N | MAE | MAPE | RMSE | Mean Error / Bias |
| --- | --- | --- | --- | --- | --- | --- |
| Midpoint | all quarters | 18 | 1.688 | 6.90% | 2.002 | -1.533 |
| Midpoint | historical-available subset | 15 | 1.904 | 6.52% | 2.162 | -1.904 |
| Historical Beat | historical-available subset | 15 | 0.818 | 4.41% | 1.025 | -0.335 |

## Fair Comparison

Historical Beat Baseline beats Midpoint on both MAE and MAPE within the fair comparison subset.

- MAE improvement: 57.00%.
- MAPE improvement: 32.33%.

## Actual Beat And Expanding Historical Beat

| Quarter | Guidance midpoint | Actual revenue | Actual beat pct | Historical beat pct used | History quarters | Historical status |
| --- | --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 7.400 | 7.643 | 3.28% | n/a | 0 | insufficient_history |
| FY2023 Q1 | 8.100 | 8.288 | 2.32% | n/a | 1 | insufficient_history |
| FY2023 Q2 | 8.100 | 6.704 | -17.23% | n/a | 2 | insufficient_history |
| FY2023 Q3 | 5.900 | 5.931 | 0.53% | -3.88% | 3 | available |
| FY2023 Q4 | 6.000 | 6.051 | 0.85% | -2.78% | 4 | available |
| FY2024 Q1 | 6.500 | 7.192 | 10.65% | -2.05% | 5 | available |
| FY2024 Q2 | 11.000 | 13.507 | 22.79% | 0.07% | 6 | available |
| FY2024 Q3 | 16.000 | 18.120 | 13.25% | 3.31% | 7 | available |
| FY2024 Q4 | 20.000 | 22.103 | 10.52% | 4.55% | 8 | available |
| FY2025 Q1 | 24.000 | 26.044 | 8.52% | 5.22% | 9 | available |
| FY2025 Q2 | 28.000 | 30.040 | 7.29% | 5.55% | 10 | available |
| FY2025 Q3 | 32.500 | 35.082 | 7.94% | 5.70% | 11 | available |
| FY2025 Q4 | 37.500 | 39.331 | 4.88% | 5.89% | 12 | available |
| FY2026 Q1 | 43.000 | 44.062 | 2.47% | 5.81% | 13 | available |
| FY2026 Q2 | 45.000 | 46.743 | 3.87% | 5.57% | 14 | available |
| FY2026 Q3 | 54.000 | 57.006 | 5.57% | 5.46% | 15 | available |
| FY2026 Q4 | 65.000 | 68.127 | 4.81% | 5.47% | 16 | available |
| FY2027 Q1 | 78.000 | 81.615 | 4.63% | 5.43% | 17 | available |

## Quarterly Forecast Errors

| Quarter | Midpoint error | Historical Beat error | Midpoint absolute error | Historical Beat absolute error |
| --- | --- | --- | --- | --- |
| FY2022 Q4 | -0.243 | n/a | 0.243 | n/a |
| FY2023 Q1 | -0.188 | n/a | 0.188 | n/a |
| FY2023 Q2 | 1.396 | n/a | 1.396 | n/a |
| FY2023 Q3 | -0.031 | -0.260 | 0.031 | 0.260 |
| FY2023 Q4 | -0.051 | -0.218 | 0.051 | 0.218 |
| FY2024 Q1 | -0.692 | -0.825 | 0.692 | 0.825 |
| FY2024 Q2 | -2.507 | -2.500 | 2.507 | 2.500 |
| FY2024 Q3 | -2.120 | -1.590 | 2.120 | 1.590 |
| FY2024 Q4 | -2.103 | -1.192 | 2.103 | 1.192 |
| FY2025 Q1 | -2.044 | -0.792 | 2.044 | 0.792 |
| FY2025 Q2 | -2.040 | -0.487 | 2.040 | 0.487 |
| FY2025 Q3 | -2.582 | -0.728 | 2.582 | 0.728 |
| FY2025 Q4 | -1.831 | 0.378 | 1.831 | 0.378 |
| FY2026 Q1 | -1.062 | 1.438 | 1.062 | 1.438 |
| FY2026 Q2 | -1.743 | 0.766 | 1.743 | 0.766 |
| FY2026 Q3 | -3.006 | -0.057 | 3.006 | 0.057 |
| FY2026 Q4 | -3.127 | 0.427 | 3.127 | 0.427 |
| FY2027 Q1 | -3.615 | 0.620 | 3.615 | 0.620 |

## Worst Forecast Quarters

| Baseline | Quarter | Forecast | Actual | Error | Absolute error |
| --- | --- | --- | --- | --- | --- |
| Midpoint | FY2027 Q1 | 78.000 | 81.615 | -3.615 | 3.615 |
| Midpoint | FY2026 Q4 | 65.000 | 68.127 | -3.127 | 3.127 |
| Midpoint | FY2026 Q3 | 54.000 | 57.006 | -3.006 | 3.006 |
| Historical Beat | FY2024 Q2 | 11.007 | 13.507 | -2.500 | 2.500 |
| Historical Beat | FY2024 Q3 | 16.530 | 18.120 | -1.590 | 1.590 |
| Historical Beat | FY2026 Q1 | 45.500 | 44.062 | 1.438 | 1.438 |

## Empirical Probability Baseline

| Quarter | History quarters | P(actual > midpoint) | P(actual > guidance high) |
| --- | --- | --- | --- |
| FY2023 Q3 | 3 | 66.67% | 66.67% |
| FY2023 Q4 | 4 | 75.00% | 50.00% |
| FY2024 Q1 | 5 | 80.00% | 40.00% |
| FY2024 Q2 | 6 | 83.33% | 50.00% |
| FY2024 Q3 | 7 | 85.71% | 57.14% |
| FY2024 Q4 | 8 | 87.50% | 62.50% |
| FY2025 Q1 | 9 | 88.89% | 66.67% |
| FY2025 Q2 | 10 | 90.00% | 70.00% |
| FY2025 Q3 | 11 | 90.91% | 72.73% |
| FY2025 Q4 | 12 | 91.67% | 75.00% |
| FY2026 Q1 | 13 | 92.31% | 76.92% |
| FY2026 Q2 | 14 | 92.86% | 78.57% |
| FY2026 Q3 | 15 | 93.33% | 80.00% |
| FY2026 Q4 | 16 | 93.75% | 81.25% |
| FY2027 Q1 | 17 | 94.12% | 82.35% |

## Historical Availability Diagnostics

| Quarter | Forecast as-of | History quarters available | History quarters used | Historical status | Excluded history quarters | Exclusion reason |
| --- | --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 2021-11-17T00:00:00+00:00 | 0 | 0 | insufficient_history | none | insufficient_history_available_0_of_3 |
| FY2023 Q1 | 2022-02-16T00:00:00+00:00 | 1 | 1 | insufficient_history | none | insufficient_history_available_1_of_3 |
| FY2023 Q2 | 2022-05-25T00:00:00+00:00 | 2 | 2 | insufficient_history | none | insufficient_history_available_2_of_3 |
| FY2023 Q3 | 2022-08-24T00:00:00+00:00 | 3 | 3 | available | none | none |
| FY2023 Q4 | 2022-11-16T00:00:00+00:00 | 4 | 4 | available | none | none |
| FY2024 Q1 | 2023-02-22T00:00:00+00:00 | 5 | 5 | available | none | none |
| FY2024 Q2 | 2023-05-24T00:00:00+00:00 | 6 | 6 | available | none | none |
| FY2024 Q3 | 2023-08-23T00:00:00+00:00 | 7 | 7 | available | none | none |
| FY2024 Q4 | 2023-11-21T00:00:00+00:00 | 8 | 8 | available | none | none |
| FY2025 Q1 | 2024-02-21T00:00:00+00:00 | 9 | 9 | available | none | none |
| FY2025 Q2 | 2024-05-22T00:00:00+00:00 | 10 | 10 | available | none | none |
| FY2025 Q3 | 2024-08-28T00:00:00+00:00 | 11 | 11 | available | none | none |
| FY2025 Q4 | 2024-11-20T00:00:00+00:00 | 12 | 12 | available | none | none |
| FY2026 Q1 | 2025-02-26T00:00:00+00:00 | 13 | 13 | available | none | none |
| FY2026 Q2 | 2025-05-28T00:00:00+00:00 | 14 | 14 | available | none | none |
| FY2026 Q3 | 2025-08-27T00:00:00+00:00 | 15 | 15 | available | none | none |
| FY2026 Q4 | 2025-11-19T00:00:00+00:00 | 16 | 16 | available | none | none |
| FY2027 Q1 | 2026-02-25T00:00:00+00:00 | 17 | 17 | available | none | none |

## Diagnostics

- Midpoint Baseline has negative bias in this dataset because actual revenue exceeded guidance midpoint in every included quarter.
- Historical Beat can over-adjust when earlier beat percentages are larger than the beat percentage realized in later quarters.
- The 12-quarter sample is small, and the AI infrastructure growth period may make the historical relationship unstable.
- Rows with `data_status` other than `validated` are rejected before calculation rather than silently entering the baseline.
