# Phase 4B.5 扩展历史样本固定 Ridge 复验

This report is an earnings-nowcast research artifact based only on public official information. It is not investment advice and does not guarantee stock-price direction.

本阶段只复验预先固定的扩展样本实验：不新增特征、不重新选择特征、不调参、不构建 Prediction Interval、不保存生产模型、不创建 Streamlit 页面，也不提供交易建议。

## 输入数据门禁

| condition | value |
| --- | --- |
| row_count | 18 |
| first_quarter | FY2022 Q4 |
| last_quarter | FY2027 Q1 |
| consecutive | True |
| azure_coverage | 18 |
| aws_coverage | 18 |
| joint_feature_coverage | 18 |
| eligible_oos_quarters | 10 |
| meets_data_threshold | True |
| blocking_reasons |  |

## 固定实验设计

- `min_train_quarters=8`。
- `alpha=1.0` 为主结果，`fit_intercept=True`。
- `alpha=0.1` 与 `alpha=10.0` 只用于敏感性诊断，不能用于选择正式结论。
- StandardScaler 只在每个训练 fold 上 fit，然后 transform 当前 train/test。
- 不使用 random split、不打乱顺序、不使用未来季度训练过去季度。
- Ridge 特征固定为 Azure reported、AWS YoY 及二者组合。

## OOS 季度

| test_quarter |
| --- |
| FY2024 Q4 |
| FY2025 Q1 |
| FY2025 Q2 |
| FY2025 Q3 |
| FY2025 Q4 |
| FY2026 Q1 |
| FY2026 Q2 |
| FY2026 Q3 |
| FY2026 Q4 |
| FY2027 Q1 |

新增早期4个 OOS：FY2024 Q4, FY2025 Q1, FY2025 Q2, FY2025 Q3。原 Phase 4A 后期6个 OOS：FY2025 Q4, FY2026 Q1, FY2026 Q2, FY2026 Q3, FY2026 Q4, FY2027 Q1。

## 模型定义

| model | definition |
| --- | --- |
| Guidance Midpoint Baseline | `predicted_guidance_beat_pct = 0` |
| Historical Guidance Beat Baseline | 只使用预测时点前已公开的历史 beat pct 均值 |
| Ridge Model A | `msft_azure_growth_reported` |
| Ridge Model B | `amzn_aws_growth` |
| Ridge Model C | `msft_azure_growth_reported`, `amzn_aws_growth` |

## 全部10季 Revenue 指标

| model | alpha | N | MAE | MAPE | RMSE | Bias | MAE improvement | MAPE improvement | RMSE improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | n/a | 10 | 2.315 | 5.66% | 2.425 | -2.315 | 0.00% | 0.00% | 0.00% |
| Historical Guidance Beat Baseline | n/a | 10 | 0.688 | 1.95% | 0.786 | 0.037 | 70.26% | 65.58% | 67.58% |
| Ridge Model A | 1.0 | 10 | 1.203 | 2.76% | 1.411 | 0.534 | 48.05% | 51.27% | 41.82% |
| Ridge Model B | 1.0 | 10 | 1.494 | 3.67% | 1.615 | 1.494 | 35.46% | 35.08% | 33.43% |
| Ridge Model C | 1.0 | 10 | 1.278 | 3.26% | 1.426 | 0.856 | 44.82% | 42.45% | 41.22% |

## Guidance Beat Pct 指标

| model | beat MAE | beat RMSE | beat Bias | above midpoint acc | above high acc |
| --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 6.05% | 6.48% | -6.05% | 0.0% | 0.0% |
| Historical Guidance Beat Baseline | 2.09% | 2.66% | -0.58% | 100.0% | 100.0% |
| Ridge Model A | 2.91% | 3.26% | 1.95% | 100.0% | 90.0% |
| Ridge Model B | 3.90% | 4.31% | 3.90% | 100.0% | 100.0% |
| Ridge Model C | 3.45% | 3.87% | 2.84% | 100.0% | 100.0% |

方向准确率仅作为诊断。NVIDIA 历史上多数季度超过指引，方向命中率不能作为模型有效性证据。

## 新增早期4季表现

| model | N | MAE | MAPE | Bias | MAE improvement | MAPE improvement |
| --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 4 | 2.192 | 7.88% | -2.192 | 0.00% | 0.00% |
| Historical Guidance Beat Baseline | 4 | 0.800 | 3.03% | -0.800 | 63.52% | 61.50% |
| Ridge Model A | 4 | 0.690 | 2.41% | 0.690 | 68.51% | 69.41% |
| Ridge Model B | 4 | 0.986 | 3.81% | 0.986 | 55.04% | 51.58% |
| Ridge Model C | 4 | 0.987 | 3.66% | 0.987 | 55.00% | 53.59% |

## 原后期6季表现

| model | N | MAE | MAPE | Bias | MAE improvement | MAPE improvement |
| --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 6 | 2.397 | 4.18% | -2.397 | 0.00% | 0.00% |
| Historical Guidance Beat Baseline | 6 | 0.614 | 1.22% | 0.595 | 74.38% | 70.71% |
| Ridge Model A | 6 | 1.544 | 2.99% | 0.429 | 35.58% | 28.48% |
| Ridge Model B | 6 | 1.833 | 3.58% | 1.833 | 23.52% | 14.35% |
| Ridge Model C | 6 | 1.471 | 2.99% | 0.769 | 38.62% | 28.45% |

## 逐季度预测

| quarter | segment | model | pred beat pct | pred revenue | actual revenue | error | abs error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FY2024 Q4 | early_new_4 | Guidance Midpoint Baseline | 0.00% | 20.000 | 22.103 | -2.103 | 2.103 |
| FY2024 Q4 | early_new_4 | Historical Guidance Beat Baseline | 4.55% | 20.911 | 22.103 | -1.192 | 1.192 |
| FY2024 Q4 | early_new_4 | Ridge Model A | 12.64% | 22.528 | 22.103 | 0.425 | 0.425 |
| FY2024 Q4 | early_new_4 | Ridge Model B | 17.18% | 23.437 | 22.103 | 1.334 | 1.334 |
| FY2024 Q4 | early_new_4 | Ridge Model C | 15.94% | 23.187 | 22.103 | 1.084 | 1.084 |
| FY2025 Q1 | early_new_4 | Guidance Midpoint Baseline | 0.00% | 24.000 | 26.044 | -2.044 | 2.044 |
| FY2025 Q1 | early_new_4 | Historical Guidance Beat Baseline | 5.22% | 25.252 | 26.044 | -0.792 | 0.792 |
| FY2025 Q1 | early_new_4 | Ridge Model A | 11.37% | 26.728 | 26.044 | 0.684 | 0.684 |
| FY2025 Q1 | early_new_4 | Ridge Model B | 14.21% | 27.411 | 26.044 | 1.367 | 1.367 |
| FY2025 Q1 | early_new_4 | Ridge Model C | 13.20% | 27.167 | 26.044 | 1.123 | 1.123 |
| FY2025 Q2 | early_new_4 | Guidance Midpoint Baseline | 0.00% | 28.000 | 30.040 | -2.040 | 2.040 |
| FY2025 Q2 | early_new_4 | Historical Guidance Beat Baseline | 5.55% | 29.553 | 30.040 | -0.487 | 0.487 |
| FY2025 Q2 | early_new_4 | Ridge Model A | 10.14% | 30.838 | 30.040 | 0.798 | 0.798 |
| FY2025 Q2 | early_new_4 | Ridge Model B | 10.53% | 30.950 | 30.040 | 0.910 | 0.910 |
| FY2025 Q2 | early_new_4 | Ridge Model C | 10.65% | 30.983 | 30.040 | 0.943 | 0.943 |
| FY2025 Q3 | early_new_4 | Guidance Midpoint Baseline | 0.00% | 32.500 | 35.082 | -2.582 | 2.582 |
| FY2025 Q3 | early_new_4 | Historical Guidance Beat Baseline | 5.70% | 34.354 | 35.082 | -0.728 | 0.728 |
| FY2025 Q3 | early_new_4 | Ridge Model A | 10.57% | 35.937 | 35.082 | 0.855 | 0.855 |
| FY2025 Q3 | early_new_4 | Ridge Model B | 8.97% | 35.414 | 35.082 | 0.332 | 0.332 |
| FY2025 Q3 | early_new_4 | Ridge Model C | 10.40% | 35.879 | 35.082 | 0.797 | 0.797 |
| FY2025 Q4 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 37.500 | 39.331 | -1.831 | 1.831 |
| FY2025 Q4 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.89% | 39.709 | 39.331 | 0.378 | 0.378 |
| FY2025 Q4 | phase4a_original_6 | Ridge Model A | 7.98% | 40.494 | 39.331 | 1.163 | 1.163 |
| FY2025 Q4 | phase4a_original_6 | Ridge Model B | 8.87% | 40.828 | 39.331 | 1.497 | 1.497 |
| FY2025 Q4 | phase4a_original_6 | Ridge Model C | 8.43% | 40.663 | 39.331 | 1.332 | 1.332 |
| FY2026 Q1 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 43.000 | 44.062 | -1.062 | 1.062 |
| FY2026 Q1 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.81% | 45.500 | 44.062 | 1.438 | 1.438 |
| FY2026 Q1 | phase4a_original_6 | Ridge Model A | 9.24% | 46.974 | 44.062 | 2.912 | 2.912 |
| FY2026 Q1 | phase4a_original_6 | Ridge Model B | 8.51% | 46.659 | 44.062 | 2.597 | 2.597 |
| FY2026 Q1 | phase4a_original_6 | Ridge Model C | 9.24% | 46.972 | 44.062 | 2.910 | 2.910 |
| FY2026 Q2 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 45.000 | 46.743 | -1.743 | 1.743 |
| FY2026 Q2 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.57% | 47.509 | 46.743 | 0.766 | 0.766 |
| FY2026 Q2 | phase4a_original_6 | Ridge Model A | 7.18% | 48.231 | 46.743 | 1.488 | 1.488 |
| FY2026 Q2 | phase4a_original_6 | Ridge Model B | 9.08% | 49.084 | 46.743 | 2.341 | 2.341 |
| FY2026 Q2 | phase4a_original_6 | Ridge Model C | 7.87% | 48.541 | 46.743 | 1.798 | 1.798 |
| FY2026 Q3 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 54.000 | 57.006 | -3.006 | 3.006 |
| FY2026 Q3 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.46% | 56.949 | 57.006 | -0.057 | 0.057 |
| FY2026 Q3 | phase4a_original_6 | Ridge Model A | 6.23% | 57.364 | 57.006 | 0.358 | 0.358 |
| FY2026 Q3 | phase4a_original_6 | Ridge Model B | 8.60% | 58.644 | 57.006 | 1.638 | 1.638 |
| FY2026 Q3 | phase4a_original_6 | Ridge Model C | 6.83% | 57.687 | 57.006 | 0.681 | 0.681 |
| FY2026 Q4 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 65.000 | 68.127 | -3.127 | 3.127 |
| FY2026 Q4 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.47% | 68.554 | 68.127 | 0.427 | 0.427 |
| FY2026 Q4 | phase4a_original_6 | Ridge Model A | 1.86% | 66.207 | 68.127 | -1.920 | 1.920 |
| FY2026 Q4 | phase4a_original_6 | Ridge Model B | 6.83% | 69.439 | 68.127 | 1.312 | 1.312 |
| FY2026 Q4 | phase4a_original_6 | Ridge Model C | 2.70% | 66.753 | 68.127 | -1.374 | 1.374 |
| FY2027 Q1 | phase4a_original_6 | Guidance Midpoint Baseline | 0.00% | 78.000 | 81.615 | -3.615 | 3.615 |
| FY2027 Q1 | phase4a_original_6 | Historical Guidance Beat Baseline | 5.43% | 82.235 | 81.615 | 0.620 | 0.620 |
| FY2027 Q1 | phase4a_original_6 | Ridge Model A | 2.81% | 80.189 | 81.615 | -1.426 | 1.426 |
| FY2027 Q1 | phase4a_original_6 | Ridge Model B | 6.71% | 83.230 | 81.615 | 1.615 | 1.615 |
| FY2027 Q1 | phase4a_original_6 | Ridge Model C | 3.69% | 80.881 | 81.615 | -0.734 | 0.734 |

## 系数稳定性

| model | feature | sign_sequence | sign_flips | coef_min | coef_max | coef_range |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge Model A | msft_azure_growth_reported | [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1] | 0 | -0.07138 | -0.04955 | 0.02183 |
| Ridge Model B | amzn_aws_growth | [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1] | 0 | -0.07081 | -0.04500 | 0.02582 |
| Ridge Model C | amzn_aws_growth | [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1] | 0 | -0.03789 | -0.00940 | 0.02849 |
| Ridge Model C | msft_azure_growth_reported | [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1] | 0 | -0.04819 | -0.03936 | 0.00883 |

AWS 负系数若出现，只是小样本线性相关诊断，不作因果解释。

## Alpha 敏感性

| model | alpha | MAE | MAPE | Bias | MAE improvement | MAPE improvement |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge Model A | 0.1 | 1.307 | 3.05% | 0.590 | 43.57% | 46.03% |
| Ridge Model A | 1.0 | 1.203 | 2.76% | 0.534 | 48.05% | 51.27% |
| Ridge Model A | 10.0 | 0.725 | 1.60% | 0.275 | 68.69% | 71.77% |
| Ridge Model B | 0.1 | 1.611 | 4.04% | 1.611 | 30.40% | 28.59% |
| Ridge Model B | 1.0 | 1.494 | 3.67% | 1.494 | 35.46% | 35.08% |
| Ridge Model B | 10.0 | 0.907 | 1.90% | 0.882 | 60.83% | 66.38% |
| Ridge Model C | 0.1 | 1.381 | 3.45% | 0.754 | 40.36% | 38.99% |
| Ridge Model C | 1.0 | 1.278 | 3.26% | 0.856 | 44.82% | 42.45% |
| Ridge Model C | 10.0 | 0.806 | 1.99% | 0.735 | 65.20% | 64.86% |

敏感性结果不用于事后挑选 alpha；正式比较仍固定 `alpha=1.0`。

## 单季度影响：Ridge Model B

| quarter | segment | midpoint abs error | model abs error | improvement contribution | positive share | MAE improvement without quarter |
| --- | --- | --- | --- | --- | --- | --- |
| FY2024 Q4 | early_new_4 | 2.103 | 1.334 | 0.769 | 7.4% | 35.35% |
| FY2025 Q1 | early_new_4 | 2.044 | 1.367 | 0.677 | 6.5% | 35.68% |
| FY2025 Q2 | early_new_4 | 2.040 | 0.910 | 1.130 | 10.9% | 33.53% |
| FY2025 Q3 | early_new_4 | 2.582 | 0.332 | 2.250 | 21.8% | 28.97% |
| FY2025 Q4 | phase4a_original_6 | 1.831 | 1.497 | 0.334 | 3.2% | 36.94% |
| FY2026 Q1 | phase4a_original_6 | 1.062 | 2.597 | -1.535 | 0.0% | 44.11% |
| FY2026 Q2 | phase4a_original_6 | 1.743 | 2.341 | -0.598 | 0.0% | 41.14% |
| FY2026 Q3 | phase4a_original_6 | 3.006 | 1.638 | 1.368 | 13.2% | 33.96% |
| FY2026 Q4 | phase4a_original_6 | 3.127 | 1.312 | 1.815 | 17.5% | 31.93% |
| FY2027 Q1 | phase4a_original_6 | 3.615 | 1.615 | 2.000 | 19.3% | 31.78% |

## 去趋势描述性关系

| feature | raw corr | detrended corr |
| --- | --- | --- |
| msft_azure_growth_reported | -0.6750 | -0.6693 |
| amzn_aws_growth | -0.6120 | -0.6750 |

去趋势相关只用于描述性诊断，时间变量未进入正式 Ridge 模型。

## Phase 4A 冻结复现保护

| status | rows |
| --- | --- |
| matched | 66 |

- 复现最大绝对差异：0.000000000000。
- 冻结 Phase 4A 输出未被本阶段覆盖。

## 预设复验门槛

| check | result |
| --- | --- |
| Ridge B MAE improvement vs Midpoint | 35.46% |
| Ridge B MAPE improvement vs Midpoint | 35.08% |
| Ridge B RMSE improvement vs Midpoint | 33.43% |
| Early 4 MAE improvement | 55.04% |
| Late 6 MAE improvement | 23.52% |
| AWS coefficient flips | 0 |
| Top two positive contribution share | 41.1% |
| Model C overfit flag | False |
| Alpha sensitivity reverses | False |
| Overall replicated | True |
| common_oos_count_is_10 | True |
| full_mae_improvement_at_least_5pct | True |
| full_mape_improvement_at_least_5pct | True |
| early_mae_not_worse_more_than_5pct | True |
| early_mape_not_worse_more_than_5pct | True |
| late_mae_improves | True |
| late_mape_improves | True |
| bias_not_materially_worse | True |
| leave_one_out_does_not_reverse | True |
| improvement_not_concentrated_in_one_or_two_quarters | True |
| aws_coefficients_not_frequently_flipping | True |
| alpha_sensitivity_does_not_reverse | True |
| model_c_no_clear_overfit | True |

The AWS-growth Ridge model shows preliminary but exploratory incremental value on the extended sample.

## 下一步判断

只有在门槛通过且稳定性诊断没有明显问题时，才值得进入不确定性研究。无论本阶段结果如何，18行历史样本仍无法支持统计显著性声明。
