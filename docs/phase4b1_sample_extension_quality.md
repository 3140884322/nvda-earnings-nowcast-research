# Phase 4B.1 历史样本扩展质量报告

本报告只覆盖历史样本扩展、固定 Cloud Growth 特征覆盖和 Phase 4A 复现检查。本阶段未新增特征、未做自动特征选择、未调参、未构建 Prediction Interval、未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。

## 连续季度范围

- 可验证连续季度数：18。
- 范围：FY2022 Q4 至 FY2027 Q1。
- 连续性：True。
- 是否达到至少18行门槛：True。
- 预计 min_train=8 后可用 OOS：10。

| quarter | forecast_as_of_date | guidance_midpoint | actual_revenue | guidance_beat_pct | Azure reported | AWS YoY |
| --- | --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 2021-11-17T00:00:00+00:00 | 7.400 | 7.643 | 3.28% | 50.0% | 39.0% |
| FY2023 Q1 | 2022-02-16T00:00:00+00:00 | 8.100 | 8.288 | 2.32% | 46.0% | 37.0% |
| FY2023 Q2 | 2022-05-25T00:00:00+00:00 | 8.100 | 6.704 | -17.23% | 46.0% | 37.0% |
| FY2023 Q3 | 2022-08-24T00:00:00+00:00 | 5.900 | 5.931 | 0.53% | 45.0% | 33.0% |
| FY2023 Q4 | 2022-11-16T00:00:00+00:00 | 6.000 | 6.051 | 0.85% | 35.0% | 27.0% |
| FY2024 Q1 | 2023-02-22T00:00:00+00:00 | 6.500 | 7.192 | 10.65% | 31.0% | 29.0% |
| FY2024 Q2 | 2023-05-24T00:00:00+00:00 | 11.000 | 13.507 | 22.79% | 27.0% | 16.0% |
| FY2024 Q3 | 2023-08-23T00:00:00+00:00 | 16.000 | 18.120 | 13.25% | 29.0% | 12.0% |
| FY2024 Q4 | 2023-11-21T00:00:00+00:00 | 20.000 | 22.103 | 10.52% | 29.0% | 12.0% |
| FY2025 Q1 | 2024-02-21T00:00:00+00:00 | 24.000 | 26.044 | 8.52% | 30.0% | 13.0% |

## Cloud Growth 覆盖

- Azure reported 覆盖：18/18。
- AWS YoY 覆盖：18/18。
- 两特征共同完整季度：18/18。

| quarter | forecast_as_of | Azure available | AWS available | joint available | missing reason |
| --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 2021-11-17T00:00:00+00:00 | True | True | True | none |
| FY2023 Q1 | 2022-02-16T00:00:00+00:00 | True | True | True | none |
| FY2023 Q2 | 2022-05-25T00:00:00+00:00 | True | True | True | none |
| FY2023 Q3 | 2022-08-24T00:00:00+00:00 | True | True | True | none |
| FY2023 Q4 | 2022-11-16T00:00:00+00:00 | True | True | True | none |
| FY2024 Q1 | 2023-02-22T00:00:00+00:00 | True | True | True | none |
| FY2024 Q2 | 2023-05-24T00:00:00+00:00 | True | True | True | none |
| FY2024 Q3 | 2023-08-23T00:00:00+00:00 | True | True | True | none |
| FY2024 Q4 | 2023-11-21T00:00:00+00:00 | True | True | True | none |
| FY2025 Q1 | 2024-02-21T00:00:00+00:00 | True | True | True | none |
| FY2025 Q2 | 2024-05-22T00:00:00+00:00 | True | True | True | none |
| FY2025 Q3 | 2024-08-28T00:00:00+00:00 | True | True | True | none |
| FY2025 Q4 | 2024-11-20T00:00:00+00:00 | True | True | True | none |
| FY2026 Q1 | 2025-02-26T00:00:00+00:00 | True | True | True | none |
| FY2026 Q2 | 2025-05-28T00:00:00+00:00 | True | True | True | none |
| FY2026 Q3 | 2025-08-27T00:00:00+00:00 | True | True | True | none |
| FY2026 Q4 | 2025-11-19T00:00:00+00:00 | True | True | True | none |
| FY2027 Q1 | 2026-02-25T00:00:00+00:00 | True | True | True | none |

Azure 仅允许 reported 口径，AWS 仅允许 YoY 口径。`comparability_status != comparable` 的记录不会进入模型；缺失保持 NA，不会填 0、插值或前向填充。

## Phase 4A 复现

| status | rows |
| --- | --- |
| matched | 66 |

- 最大绝对误差：0.000000000000。
- 容差：1e-10。

## 阻塞项

- `SEC_USER_AGENT_not_set_for_live_official_SEC_extension_downloads`
- `NVIDIA_IR_direct_download_currently_returns_Cloudflare_403_in_this_environment; use SEC 8-K attachments or browser-mediated official snapshots`
- `Current official text snapshots start too late for earlier MSFT Azure reported coverage`

## 扩展门槛结论

- 已达到 Phase 4B.1 扩展样本门槛。
