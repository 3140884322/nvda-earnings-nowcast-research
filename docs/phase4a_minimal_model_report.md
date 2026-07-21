# Phase 4A Minimal Ridge Feasibility Experiment

This report is a strict walk-forward feasibility experiment. It does not create a production nowcast model, prediction interval, Streamlit page, options module, automated trading system, or trading recommendation.

## Purpose and Limits

- Target: `guidance_beat_pct = (actual_revenue - guidance_midpoint) / guidance_midpoint`.
- Revenue reconstruction: `guidance_midpoint * (1 + predicted_guidance_beat_pct)`.
- Out-of-sample design: expanding-window one-step-ahead, `min_train_quarters=6`.
- Primary Ridge setting: `alpha=1.0`, `fit_intercept=True`.
- `alpha=0.1` and `alpha=10.0` are sensitivity checks only, not tuning.
- The dataset has only 12 rows, so no statistical significance claim is made.

## Out-of-sample Quarters

| test_quarter |
| --- |
| FY2025 Q4 |
| FY2026 Q1 |
| FY2026 Q2 |
| FY2026 Q3 |
| FY2026 Q4 |
| FY2027 Q1 |

## Model Definitions

| model | definition |
| --- | --- |
| Guidance Midpoint Baseline | `predicted_guidance_beat_pct = 0` |
| Historical Guidance Beat Baseline | Mean prior guidance beat pct from quarters available before or on the forecast date |
| Ridge Model A | `msft_azure_growth_reported` |
| Ridge Model B | `amzn_aws_growth` |
| Ridge Model C | `msft_azure_growth_reported`, `amzn_aws_growth` |

## Revenue Metrics

| model | alpha | N | MAE | MAPE | RMSE | Bias | MAE improvement vs midpoint | MAPE improvement vs midpoint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | n/a | 6 | 2.397 | 4.18% | 2.563 | -2.397 | 0.00% | 0.00% |
| Historical Guidance Beat Baseline | n/a | 6 | 2.678 | 5.13% | 2.724 | 2.678 | -11.70% | -22.72% |
| Ridge Model A | 1.0 | 6 | 2.648 | 4.33% | 3.476 | -1.905 | -10.46% | -3.55% |
| Ridge Model B | 1.0 | 6 | 1.616 | 3.47% | 1.865 | 1.616 | 32.60% | 17.11% |
| Ridge Model C | 1.0 | 6 | 2.775 | 4.58% | 3.578 | -1.880 | -15.77% | -9.45% |

## Guidance Beat Pct Metrics

| model | alpha | beat MAE | beat RMSE | beat Bias | above midpoint acc | above high acc |
| --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | n/a | 4.37% | 4.48% | -4.37% | 0.0% | 0.0% |
| Historical Guidance Beat Baseline | n/a | 5.34% | 5.63% | 5.34% | 100.0% | 100.0% |
| Ridge Model A | 1.0 | 4.52% | 5.22% | -2.79% | 83.3% | 50.0% |
| Ridge Model B | 1.0 | 3.60% | 4.36% | 3.60% | 100.0% | 100.0% |
| Ridge Model C | 1.0 | 4.77% | 5.47% | -2.69% | 83.3% | 33.3% |

Direction accuracy is reported only as a diagnostic. NVIDIA exceeded guidance in most historical quarters, so high direction accuracy is not evidence that a model is useful.

## Quarter-level Predictions

| test_quarter | model | predicted beat pct | predicted revenue | actual revenue | revenue error | absolute error |
| --- | --- | --- | --- | --- | --- | --- |
| FY2025 Q4 | Guidance Midpoint Baseline | 0.00% | 37.500 | 39.331 | -1.831 | 1.831 |
| FY2025 Q4 | Historical Guidance Beat Baseline | 11.72% | 41.894 | 39.331 | 2.563 | 2.563 |
| FY2025 Q4 | Ridge Model A | 1.18% | 37.944 | 39.331 | -1.387 | 1.387 |
| FY2025 Q4 | Ridge Model B | 11.09% | 41.660 | 39.331 | 2.329 | 2.329 |
| FY2025 Q4 | Ridge Model C | 1.67% | 38.125 | 39.331 | -1.206 | 1.206 |
| FY2026 Q1 | Guidance Midpoint Baseline | 0.00% | 43.000 | 44.062 | -1.062 | 1.062 |
| FY2026 Q1 | Historical Guidance Beat Baseline | 10.74% | 47.619 | 44.062 | 3.557 | 3.557 |
| FY2026 Q1 | Ridge Model A | 7.65% | 46.290 | 44.062 | 2.228 | 2.228 |
| FY2026 Q1 | Ridge Model B | 9.01% | 46.876 | 44.062 | 2.814 | 2.814 |
| FY2026 Q1 | Ridge Model C | 8.72% | 46.749 | 44.062 | 2.687 | 2.687 |
| FY2026 Q2 | Guidance Midpoint Baseline | 0.00% | 45.000 | 46.743 | -1.743 | 1.743 |
| FY2026 Q2 | Historical Guidance Beat Baseline | 9.71% | 49.368 | 46.743 | 2.625 | 2.625 |
| FY2026 Q2 | Ridge Model A | 2.31% | 46.041 | 46.743 | -0.702 | 0.702 |
| FY2026 Q2 | Ridge Model B | 8.87% | 48.991 | 46.743 | 2.248 | 2.248 |
| FY2026 Q2 | Ridge Model C | 1.82% | 45.817 | 46.743 | -0.926 | 0.926 |
| FY2026 Q3 | Guidance Midpoint Baseline | 0.00% | 54.000 | 57.006 | -3.006 | 3.006 |
| FY2026 Q3 | Historical Guidance Beat Baseline | 9.06% | 58.892 | 57.006 | 1.886 | 1.886 |
| FY2026 Q3 | Ridge Model A | 0.86% | 54.463 | 57.006 | -2.543 | 2.543 |
| FY2026 Q3 | Ridge Model B | 8.24% | 58.450 | 57.006 | 1.444 | 1.444 |
| FY2026 Q3 | Ridge Model C | 0.51% | 54.273 | 57.006 | -2.733 | 2.733 |
| FY2026 Q4 | Guidance Midpoint Baseline | 0.00% | 65.000 | 68.127 | -3.127 | 3.127 |
| FY2026 Q4 | Historical Guidance Beat Baseline | 8.71% | 70.661 | 68.127 | 2.534 | 2.534 |
| FY2026 Q4 | Ridge Model A | 2.47% | 66.606 | 68.127 | -1.521 | 1.521 |
| FY2026 Q4 | Ridge Model B | 5.37% | 68.493 | 68.127 | 0.366 | 0.366 |
| FY2026 Q4 | Ridge Model C | 2.48% | 66.610 | 68.127 | -1.517 | 1.517 |
| FY2027 Q1 | Guidance Midpoint Baseline | 0.00% | 78.000 | 81.615 | -3.615 | 3.615 |
| FY2027 Q1 | Historical Guidance Beat Baseline | 8.36% | 84.517 | 81.615 | 2.902 | 2.902 |
| FY2027 Q1 | Ridge Model A | -4.99% | 74.108 | 81.615 | -7.507 | 7.507 |
| FY2027 Q1 | Ridge Model B | 5.27% | 82.108 | 81.615 | 0.493 | 0.493 |
| FY2027 Q1 | Ridge Model C | -5.09% | 74.032 | 81.615 | -7.583 | 7.583 |

## Fold Diagnostics

| model | test_quarter | train_rows | feature_names | feature_means | feature_stds | coefficients |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge Model A | FY2025 Q4 | 6 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.2883333333333334} | {"msft_azure_growth_reported": 0.014624940645653527} | {"msft_azure_growth_reported": -0.03697072227324779} |
| Ridge Model B | FY2025 Q4 | 6 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.14833333333333334} | {"amzn_aws_growth": 0.026718699236469} | {"amzn_aws_growth": -0.0039941974515236844} |
| Ridge Model C | FY2025 Q4 | 6 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.2883333333333334, "amzn_aws_growth": 0.14833333333333334} | {"msft_azure_growth_reported": 0.014624940645653527, "amzn_aws_growth": 0.026718699236469} | {"msft_azure_growth_reported": -0.04335726960850441, "amzn_aws_growth": 0.014762724006076235} |
| Ridge Model A | FY2026 Q1 | 7 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.2942857142857143} | {"msft_azure_growth_reported": 0.019897697538834455} | {"msft_azure_growth_reported": -0.03911099228825978} |
| Ridge Model B | FY2026 Q1 | 7 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.1542857142857143} | {"amzn_aws_growth": 0.028713930346059686} | {"amzn_aws_growth": -0.013877957110969421} |
| Ridge Model C | FY2026 Q1 | 7 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.2942857142857143, "amzn_aws_growth": 0.1542857142857143} | {"msft_azure_growth_reported": 0.019897697538834455, "amzn_aws_growth": 0.028713930346059686} | {"msft_azure_growth_reported": -0.047083473330664864, "amzn_aws_growth": 0.013640659972263726} |
| Ridge Model A | FY2026 Q2 | 8 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.29625} | {"msft_azure_growth_reported": 0.019324531042175384} | {"msft_azure_growth_reported": -0.0423354587923969} |
| Ridge Model B | FY2026 Q2 | 8 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.15875} | {"amzn_aws_growth": 0.02934173648576376} | {"amzn_aws_growth": -0.02185973016469113} |
| Ridge Model C | FY2026 Q2 | 8 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.29625, "amzn_aws_growth": 0.15875} | {"msft_azure_growth_reported": 0.019324531042175384, "amzn_aws_growth": 0.02934173648576376} | {"msft_azure_growth_reported": -0.04673847690776482, "amzn_aws_growth": 0.007104887791699334} |
| Ridge Model A | FY2026 Q3 | 9 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.30000000000000004} | {"msft_azure_growth_reported": 0.021081851067789197} | {"msft_azure_growth_reported": -0.04322718717573021} |
| Ridge Model B | FY2026 Q3 | 9 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.16} | {"amzn_aws_growth": 0.027888667551135855} | {"amzn_aws_growth": -0.022790548808035903} |
| Ridge Model C | FY2026 Q3 | 9 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.30000000000000004, "amzn_aws_growth": 0.16} | {"msft_azure_growth_reported": 0.021081851067789197, "amzn_aws_growth": 0.027888667551135855} | {"msft_azure_growth_reported": -0.045940149759168464, "amzn_aws_growth": 0.004557348769524414} |
| Ridge Model A | FY2026 Q4 | 10 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.304} | {"msft_azure_growth_reported": 0.023323807579381208} | {"msft_azure_growth_reported": -0.040420026543413194} |
| Ridge Model B | FY2026 Q4 | 10 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.16099999999999998} | {"amzn_aws_growth": 0.0266270539113887} | {"amzn_aws_growth": -0.022773376352992206} |
| Ridge Model C | FY2026 Q4 | 10 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.304, "amzn_aws_growth": 0.16099999999999998} | {"msft_azure_growth_reported": 0.023323807579381208, "amzn_aws_growth": 0.0266270539113887} | {"msft_azure_growth_reported": -0.04047412742091015, "amzn_aws_growth": 9.57485613287903e-05} |
| Ridge Model A | FY2027 Q1 | 11 | ["msft_azure_growth_reported"] | {"msft_azure_growth_reported": 0.30727272727272725} | {"msft_azure_growth_reported": 0.02452861375133099} | {"msft_azure_growth_reported": -0.0395667063845325} |
| Ridge Model B | FY2027 Q1 | 11 | ["amzn_aws_growth"] | {"amzn_aws_growth": 0.16454545454545452} | {"amzn_aws_growth": 0.027753340949952274} | {"amzn_aws_growth": -0.024178940126549437} |
| Ridge Model C | FY2027 Q1 | 11 | ["msft_azure_growth_reported", "amzn_aws_growth"] | {"msft_azure_growth_reported": 0.30727272727272725, "amzn_aws_growth": 0.16454545454545452} | {"msft_azure_growth_reported": 0.02452861375133099, "amzn_aws_growth": 0.027753340949952274} | {"msft_azure_growth_reported": -0.040293673261786914, "amzn_aws_growth": 0.0011561878001553145} |

## Coefficient Stability

| model | feature | sign_sequence | sign_flips | coef_min | coef_max | coef_range |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge Model A | msft_azure_growth_reported | [-1, -1, -1, -1, -1, -1] | 0 | -0.0432 | -0.0370 | 0.0063 |
| Ridge Model B | amzn_aws_growth | [-1, -1, -1, -1, -1, -1] | 0 | -0.0242 | -0.0040 | 0.0202 |
| Ridge Model C | amzn_aws_growth | [1, 1, 1, 1, 1, 1] | 0 | 0.0001 | 0.0148 | 0.0147 |
| Ridge Model C | msft_azure_growth_reported | [-1, -1, -1, -1, -1, -1] | 0 | -0.0471 | -0.0403 | 0.0068 |

## Alpha Sensitivity

| model | alpha | revenue MAE | revenue MAPE | revenue Bias | beat MAE |
| --- | --- | --- | --- | --- | --- |
| Ridge Model A | 0.1 | 3.053 | 5.03% | -2.366 | 5.26% |
| Ridge Model A | 1.0 | 2.648 | 4.33% | -1.905 | 4.52% |
| Ridge Model A | 10.0 | 1.420 | 2.63% | 0.257 | 2.73% |
| Ridge Model B | 0.1 | 1.515 | 3.30% | 1.515 | 3.43% |
| Ridge Model B | 1.0 | 1.616 | 3.47% | 1.616 | 3.60% |
| Ridge Model B | 10.0 | 2.104 | 4.25% | 2.104 | 4.42% |
| Ridge Model C | 0.1 | 3.385 | 5.67% | -2.453 | 5.92% |
| Ridge Model C | 1.0 | 2.775 | 4.58% | -1.880 | 4.77% |
| Ridge Model C | 10.0 | 1.382 | 2.58% | 0.199 | 2.67% |

Sensitivity results are not used to select the official model. The primary comparison remains alpha=1.0.

## Single-quarter Influence

| model | excluded_quarter | remaining_rows | MAE without quarter |
| --- | --- | --- | --- |
| Guidance Midpoint Baseline | FY2025 Q4 | 5 | 2.511 |
| Guidance Midpoint Baseline | FY2026 Q1 | 5 | 2.664 |
| Guidance Midpoint Baseline | FY2026 Q2 | 5 | 2.528 |
| Guidance Midpoint Baseline | FY2026 Q3 | 5 | 2.276 |
| Guidance Midpoint Baseline | FY2026 Q4 | 5 | 2.251 |
| Guidance Midpoint Baseline | FY2027 Q1 | 5 | 2.154 |
| Historical Guidance Beat Baseline | FY2025 Q4 | 5 | 2.701 |
| Historical Guidance Beat Baseline | FY2026 Q1 | 5 | 2.502 |
| Historical Guidance Beat Baseline | FY2026 Q2 | 5 | 2.688 |
| Historical Guidance Beat Baseline | FY2026 Q3 | 5 | 2.836 |
| Historical Guidance Beat Baseline | FY2026 Q4 | 5 | 2.706 |
| Historical Guidance Beat Baseline | FY2027 Q1 | 5 | 2.633 |
| Ridge Model A | FY2025 Q4 | 5 | 2.900 |
| Ridge Model A | FY2026 Q1 | 5 | 2.732 |
| Ridge Model A | FY2026 Q2 | 5 | 3.037 |
| Ridge Model A | FY2026 Q3 | 5 | 2.669 |
| Ridge Model A | FY2026 Q4 | 5 | 2.873 |
| Ridge Model A | FY2027 Q1 | 5 | 1.676 |
| Ridge Model B | FY2025 Q4 | 5 | 1.473 |
| Ridge Model B | FY2026 Q1 | 5 | 1.376 |
| Ridge Model B | FY2026 Q2 | 5 | 1.489 |
| Ridge Model B | FY2026 Q3 | 5 | 1.650 |
| Ridge Model B | FY2026 Q4 | 5 | 1.866 |
| Ridge Model B | FY2027 Q1 | 5 | 1.840 |
| Ridge Model C | FY2025 Q4 | 5 | 3.089 |
| Ridge Model C | FY2026 Q1 | 5 | 2.793 |
| Ridge Model C | FY2026 Q2 | 5 | 3.145 |
| Ridge Model C | FY2026 Q3 | 5 | 2.784 |
| Ridge Model C | FY2026 Q4 | 5 | 3.027 |
| Ridge Model C | FY2027 Q1 | 5 | 1.814 |

Best Ridge model by primary MAE: `Ridge Model B`. Best quarter for that model: FY2026 Q4. Worst quarter: FY2026 Q1.

### MAE Improvement Contribution vs Midpoint

| test_quarter | midpoint_abs_error | model_abs_error | improvement_contribution |
| --- | --- | --- | --- |
| FY2025 Q4 | 1.831 | 2.329 | -0.498 |
| FY2026 Q1 | 1.062 | 2.814 | -1.752 |
| FY2026 Q2 | 1.743 | 2.248 | -0.505 |
| FY2026 Q3 | 3.006 | 1.444 | 1.562 |
| FY2026 Q4 | 3.127 | 0.366 | 2.761 |
| FY2027 Q1 | 3.615 | 0.493 | 3.122 |

## Pre-specified Feasibility Gate

| check | result |
| --- | --- |
| Best Ridge model | Ridge Model B |
| MAE improvement >= 5% | True |
| MAPE improvement >= 5% | True |
| Bias not materially worse | True |
| No frequent coefficient sign flips | True |
| Not single-quarter dominated | True |
| Model C no clear overfit flag | False |
| Overall gate met | False |

The external-feature Ridge model did not reliably outperform the Guidance Midpoint Baseline.

## Phase 4B Readiness

Phase 4B is worth considering only as an extension of sample size and uncertainty research, not as production deployment. A responsible next step would expand historical coverage, review whether YoY/QoQ CapEx features can be made available, and then revisit prediction interval methodology.
