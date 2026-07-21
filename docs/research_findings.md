# Research Findings

## Plain-Language Summary

The project tested whether public cloud-demand signals improve a simple NVIDIA revenue forecast. The most useful finding was not that a complex model won. It was that NVIDIA's own historical tendency to beat guidance was a stronger reference point than either the raw guidance midpoint or the fixed Ridge candidates in this small sample.

## 1. Why The Midpoint Was Systematically Low

Across the 10 common out-of-sample quarters, actual revenue was above the guidance midpoint every time. The Midpoint baseline therefore had a negative revenue bias of USD 2.315B and MAE of USD 2.315B. In this sample, management guidance acted as a conservative floor-like estimate rather than an unbiased center.

That is a historical description, not a promise that future guidance will behave the same way.

## 2. Why Historical Beat Performed Best

Historical Beat adds the expanding mean of all guidance-beat percentages that were officially available before each forecast cutoff. It never uses the target quarter or later quarters.

On the same 10 OOS quarters:

| Model | Revenue MAE | Revenue MAPE | Revenue bias |
| --- | ---: | ---: | ---: |
| Guidance Midpoint | USD 2.315B | 5.66% | USD -2.315B |
| Historical Beat | USD 0.688B | 1.95% | USD 0.037B |
| Ridge B: AWS growth | USD 1.494B | 3.67% | USD 1.494B |

Historical Beat reduced MAE by 70.3% and MAPE by 65.6% relative to Midpoint. It also worked in both the early four and later six OOS segments, although the sample is too small for a statistical-significance claim.

## 3. Why Ridge B Still Matters

Ridge B used only Amazon AWS year-over-year growth. It reduced Midpoint MAE by 35.5% on the same 10 quarters, so the signal deserves continued observation. It did not beat Historical Beat, and the result remained sensitive to small-sample structure and model assumptions.

Ridge A and Ridge C also improved on Midpoint in this sample, but adding two correlated cloud-growth features did not beat the simple Historical Beat baseline.

## 4. Why The Negative AWS Coefficient Is Not Causal

The Ridge B coefficient was negative in the fixed walk-forward experiment. This does not mean stronger AWS growth causes lower NVIDIA revenue. Both series move through changing AI-demand regimes, company-specific guidance behavior, capacity timing, and a strong time trend. With only 18 rows, a coefficient can absorb omitted variables and regime effects.

The correct interpretation is: the fixed model found a negative conditional association in this historical sample. It is not a business or causal conclusion.

## 5. Why 100% Interval Coverage Was Not A Success

The experimental intervals covered all 10 OOS outcomes at both nominal levels, but coverage alone is not enough. The intervals were wide, and the 90% bands were rank-limited by very small calibration samples. Historical Beat's mean width was about USD 13.69B for the 80% interval and USD 19.41B for the 90% interval.

A range can achieve perfect historical coverage simply by being too broad to be useful. The accepted interval conclusion is therefore `research_inconclusive`, not calibrated success.

## 6. What The Sample Can And Cannot Support

- 18 consecutive validated quarters support a reproducible engineering experiment.
- 10 common OOS quarters support a transparent model comparison.
- They do not support statistical significance, stable regime claims, or production calibration.
- The rapid AI-growth period may make both early and recent quarters unrepresentative of future behavior.

## 7. The Highest-Value Next Step

The next improvement should be more verified history, not more algorithms. Additional official guidance cycles and consistently defined cloud metrics would make it possible to test whether the current ranking survives different demand regimes. More features or a more flexible model would increase overfitting risk before they increase confidence.
