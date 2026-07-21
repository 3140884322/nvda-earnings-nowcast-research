# Phase 4B.6 扩展样本结果与 Historical Beat 防泄漏审计

This model is an earnings nowcast based on public information. It is not investment advice and does not guarantee stock-price direction.

本阶段只审计现有 Phase 4B.5 结果；未重新选择模型、未调参、未做 Prediction Interval，未保存生产模型，也未生成交易建议。

## Historical Beat 逐fold审计

| quarter | forecast_as_of | history N | history quarters | mean beat used | actual beat | pred revenue | error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FY2024 Q4 | 2023-11-21T00:00:00+00:00 | 8 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3 | 4.55% | 10.51% | 20.911 | -1.192 |
| FY2025 Q1 | 2024-02-21T00:00:00+00:00 | 9 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4 | 5.22% | 8.52% | 25.252 | -0.792 |
| FY2025 Q2 | 2024-05-22T00:00:00+00:00 | 10 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1 | 5.55% | 7.29% | 29.553 | -0.487 |
| FY2025 Q3 | 2024-08-28T00:00:00+00:00 | 11 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2 | 5.70% | 7.94% | 34.354 | -0.728 |
| FY2025 Q4 | 2024-11-20T00:00:00+00:00 | 12 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3 | 5.89% | 4.88% | 39.709 | 0.378 |
| FY2026 Q1 | 2025-02-26T00:00:00+00:00 | 13 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3;FY2025 Q4 | 5.81% | 2.47% | 45.500 | 1.438 |
| FY2026 Q2 | 2025-05-28T00:00:00+00:00 | 14 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3;FY2025 Q4;FY2026 Q1 | 5.57% | 3.87% | 47.509 | 0.766 |
| FY2026 Q3 | 2025-08-27T00:00:00+00:00 | 15 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3;FY2025 Q4;FY2026 Q1;FY2026 Q2 | 5.46% | 5.57% | 56.949 | -0.057 |
| FY2026 Q4 | 2025-11-19T00:00:00+00:00 | 16 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3;FY2025 Q4;FY2026 Q1;FY2026 Q2;FY2026 Q3 | 5.47% | 4.81% | 68.554 | 0.427 |
| FY2027 Q1 | 2026-02-25T00:00:00+00:00 | 17 | FY2022 Q4;FY2023 Q1;FY2023 Q2;FY2023 Q3;FY2023 Q4;FY2024 Q1;FY2024 Q2;FY2024 Q3;FY2024 Q4;FY2025 Q1;FY2025 Q2;FY2025 Q3;FY2025 Q4;FY2026 Q1;FY2026 Q2;FY2026 Q3;FY2026 Q4 | 5.43% | 4.63% | 82.235 | 0.620 |

审计结论：目标季度本身没有进入历史，后续季度没有进入历史；所有历史 actual 都满足 `actual_available_at <= forecast_as_of_date`。history count 从 8 到 17 逐fold增加，预测值等于历史 beat pct 简单 expanding mean。

## Phase 2B / 4A / 4B.5 差异

| experiment | data range | min history/train | OOS/eval | Hist N | Midpoint MAE | Hist Beat MAE | Hist Beat MAPE | Hist Beat Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2B | FY2022 Q4-FY2027 Q1 | 3 | FY2023 Q3-FY2027 Q1 historical-available subset | 15 | 1.904 | 0.818 | 4.41% | -0.335 |
| Phase 4A | FY2024 Q2-FY2027 Q1 | 6 | FY2025 Q4-FY2027 Q1 | 6 | 2.397 | 2.678 | 5.13% | 2.678 |
| Phase 4B.5 | FY2022 Q4-FY2027 Q1 | 8 | FY2024 Q4-FY2027 Q1 | 10 | 2.315 | 0.688 | 1.95% | 0.037 |

Phase 4A 的冻结12季从 FY2024 Q2 起步，训练历史主要覆盖高超指引阶段。例如 Phase 4A Historical Beat MAE 为 2.678，其 FY2025 Q4 预测前使用的历史均值约为 11.72%。Phase 4B.5 扩展到 FY2022 Q4 起，纳入 FY2023 Q2 的 -17.23% 以及多个低beat季度，OOS expanding mean 范围降到 4.55% 至 5.89%，Historical Beat MAE 降至 0.688。因此改善主要来自样本范围和测试区间变化，不是算法变化；算法仍是简单历史均值。

## 新增早期4季指标

| model | N | Revenue MAE | MAPE | RMSE | Bias | Beat MAE | Beat RMSE | Beat Bias | MAE improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 4 | 2.192 | 7.88% | 2.204 | -2.192 | 8.57% | 8.65% | -8.57% | 0.00% |
| Historical Guidance Beat Baseline | 4 | 0.800 | 3.03% | 0.839 | -0.800 | 3.31% | 3.69% | -3.31% | 63.52% |
| Ridge Model A | 4 | 0.690 | 2.41% | 0.710 | 0.690 | 2.61% | 2.63% | 2.61% | 68.51% |
| Ridge Model B | 4 | 0.986 | 3.81% | 1.071 | 0.986 | 4.16% | 4.70% | 4.16% | 55.04% |
| Ridge Model C | 4 | 0.987 | 3.66% | 0.995 | 0.987 | 3.98% | 4.14% | 3.98% | 55.00% |

## 原后期6季指标

| model | N | Revenue MAE | MAPE | RMSE | Bias | Beat MAE | Beat RMSE | Beat Bias | MAE improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 6 | 2.397 | 4.18% | 2.563 | -2.397 | 4.37% | 4.48% | -4.37% | 0.00% |
| Historical Guidance Beat Baseline | 6 | 0.614 | 1.22% | 0.749 | 0.595 | 1.27% | 1.64% | 1.23% | 74.38% |
| Ridge Model A | 6 | 1.544 | 2.99% | 1.727 | 0.429 | 3.10% | 3.63% | 1.51% | 35.58% |
| Ridge Model B | 6 | 1.833 | 3.58% | 1.892 | 1.833 | 3.73% | 4.02% | 3.73% | 23.52% |
| Ridge Model C | 6 | 1.471 | 2.99% | 1.652 | 0.769 | 3.11% | 3.68% | 2.09% | 38.62% |

Historical Beat 在早4季和后6季均优于 Midpoint。Ridge B 早4季和后6季也都优于 Midpoint，但后6季改善较弱；Ridge B 的改善不是只依赖后6季。

## Historical Beat 稳定性

| quarter | segment | midpoint abs error | historical abs error | contribution | positive share | MAE improvement without quarter |
| --- | --- | --- | --- | --- | --- | --- |
| FY2024 Q4 | early_new_4 | 2.103 | 1.192 | 0.911 | 5.5% | 72.96% |
| FY2025 Q1 | early_new_4 | 2.044 | 0.792 | 1.252 | 7.5% | 71.14% |
| FY2025 Q2 | early_new_4 | 2.040 | 0.487 | 1.553 | 9.3% | 69.70% |
| FY2025 Q3 | early_new_4 | 2.582 | 0.728 | 1.854 | 11.1% | 70.07% |
| FY2025 Q4 | phase4a_original_6 | 1.831 | 0.378 | 1.453 | 8.7% | 69.48% |
| FY2026 Q1 | phase4a_original_6 | 1.062 | 1.438 | -0.376 | 0.0% | 75.34% |
| FY2026 Q2 | phase4a_original_6 | 1.743 | 0.766 | 0.977 | 5.9% | 71.42% |
| FY2026 Q3 | phase4a_original_6 | 3.006 | 0.057 | 2.949 | 17.7% | 66.11% |
| FY2026 Q4 | phase4a_original_6 | 3.127 | 0.427 | 2.700 | 16.2% | 67.75% |
| FY2027 Q1 | phase4a_original_6 | 3.615 | 0.620 | 2.995 | 18.0% | 67.93% |

- 前两大正贡献占总正贡献：35.7%。
- 最差贡献季度：FY2026 Q1，贡献 -0.376。
- expanding beat mean 范围：4.55% 至 5.89%。
- Median beat 诊断 MAE：0.832，相对 Midpoint 改善：64.05%。
- Median 诊断方向与 mean Historical Beat 一致，但它只是稳定性诊断，不替代正式模型。

## Ridge B 补充核查

| segment | N | MAE | MAPE | Bias | MAE improvement | AWS coef min | AWS coef max | all negative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| early_new_4 | 4 | 0.986 | 3.81% | 0.986 | 55.04% | -0.07081 | -0.05934 | True |
| phase4a_original_6 | 6 | 1.833 | 3.58% | 1.833 | 23.52% | -0.05740 | -0.04500 | True |

Ridge B 两个区间都优于 Midpoint，AWS 系数在两个区间都为负。这满足 Phase 4B.5 的预设复验门槛，但仍不构成因果解释或生产化证据。

## 防泄漏结论

- 未发现 Historical Beat 使用目标季度或未来季度。
- 未发现 `actual_available_at > forecast_as_of_date` 的历史记录进入预测。
- 未发现全样本均值进入 OOS 预测。
- 未发现未来修订或测试误差反向调整算法。

## 下一步

从工程门槛看，可以开始研究不确定性刻画；但样本仍只有18季，Prediction Interval 必须作为研究问题处理，不能直接生产化。
