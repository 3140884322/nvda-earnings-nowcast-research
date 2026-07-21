# Phase 3B 官方文本信号数据质量报告

本报告仅覆盖官方文本下载、解析、结构化信号、as-of 对齐和 lineage。本阶段未训练任何模型、未运行正式 nowcast、未做 prediction interval、未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。

## 官方文档覆盖

- Manifest 行数：295。
- 可解析的实际季度文档：250。
- directory-only 或 unavailable 文档：45。

| ticker | parsed_document_count |
| --- | --- |
| AMZN | 68 |
| GOOGL | 52 |
| META | 30 |
| MSFT | 60 |
| NVDA | 40 |

| ticker | document_type | rows |
| --- | --- | --- |
| AMZN | official_text_document | 1 |
| AMZN | sec_filing_document | 68 |
| GOOGL | official_text_document | 1 |
| GOOGL | sec_filing_document | 52 |
| META | official_text_document | 1 |
| META | sec_filing_document | 30 |
| MSFT | official_text_document | 1 |
| MSFT | sec_filing_document | 60 |
| NVDA | cfo_commentary | 12 |
| NVDA | earnings_exhibit | 2 |
| NVDA | earnings_release | 26 |
| NVDA | sec_archive_index | 41 |

## Cloud Growth

- Cloud growth 信号行数：38。
- Microsoft reported 与 constant-currency 使用两条独立记录，不会混成一个字段。
- Meta 不会生成 cloud growth；只允许进入 infrastructure proxy 或文本信号。

## CapEx Guidance Revision

- CapEx guidance revision 信号行数：0。
- 定量区间使用 midpoint 计算 revision pct；定性表达只保留方向。
- 找不到前一次可比指引时，revision_pct 保持 NA。

## 透明文本信号

- 透明文本信号行数：353。
- normalized_signal 映射：strong negative=-2，negative=-1，neutral=0，positive=1，strong positive=2。
- review/conflict/unavailable 不进入聚合；缺失不会被填 0，也不会被视为 neutral。

## 自动解析与复核

- 自动/validated 信号：186。
- review 队列行数：445。
- lineage 行数：3456。

## 12个NVDA预测季度覆盖

`coverage_status=complete` 要求该预测时点同时具备至少一条 validated cloud growth、至少一条 validated CapEx guidance revision、以及至少一条 validated 透明文本信号。只有数量达标但缺少任一核心类别时标记为 `partial`。

| target_fiscal_year | target_fiscal_quarter | forecast_as_of_date | capex_guidance_available_count | text_signal_available_count | coverage_status |
| --- | --- | --- | --- | --- | --- |
| 2022 | Q4 | 2021-11-17T00:00:00+00:00 | 0 | 4 | partial |
| 2023 | Q1 | 2022-02-16T00:00:00+00:00 | 0 | 4 | partial |
| 2023 | Q2 | 2022-05-25T00:00:00+00:00 | 0 | 4 | partial |
| 2023 | Q3 | 2022-08-24T00:00:00+00:00 | 0 | 4 | partial |
| 2023 | Q4 | 2022-11-16T00:00:00+00:00 | 0 | 4 | partial |
| 2024 | Q1 | 2023-02-22T00:00:00+00:00 | 0 | 4 | partial |
| 2024 | Q2 | 2023-05-24T00:00:00+00:00 | 0 | 4 | partial |
| 2024 | Q3 | 2023-08-23T00:00:00+00:00 | 0 | 5 | partial |
| 2024 | Q4 | 2023-11-21T00:00:00+00:00 | 0 | 5 | partial |
| 2025 | Q1 | 2024-02-21T00:00:00+00:00 | 0 | 6 | partial |
| 2025 | Q2 | 2024-05-22T00:00:00+00:00 | 0 | 7 | partial |
| 2025 | Q3 | 2024-08-28T00:00:00+00:00 | 0 | 8 | partial |
| 2025 | Q4 | 2024-11-20T00:00:00+00:00 | 0 | 8 | partial |
| 2026 | Q1 | 2025-02-26T00:00:00+00:00 | 0 | 9 | partial |
| 2026 | Q2 | 2025-05-28T00:00:00+00:00 | 0 | 10 | partial |
| 2026 | Q3 | 2025-08-27T00:00:00+00:00 | 0 | 10 | partial |
| 2026 | Q4 | 2025-11-19T00:00:00+00:00 | 0 | 10 | partial |
| 2027 | Q1 | 2026-02-25T00:00:00+00:00 | 0 | 10 | partial |

## 防泄漏规则

- 所有信号进入特征前均要求 `published_at <= forecast_as_of_date`。
- 同日官方材料按日期级粒度使用 `<=` 可用。
- 历史重建使用已保存 snapshot 的原文，不使用当前网页覆盖历史。
- `retrieved_at` 不会替代缺失的 `published_at`。

## 特征数量与样本限制

- 当前文本特征列数：23；NVDA目标行数：18。
- 12行样本不适合接入过多稀疏文本特征。Phase 3C 建议先保留最小核心集合。

| recommended_feature |
| --- |
| msft_azure_growth_reported |
| msft_azure_growth_constant_currency |
| googl_cloud_growth |
| amzn_aws_growth |
| meta_infrastructure_demand_proxy |
| capex_guidance_positive_count |
| capex_guidance_negative_count |
| ai_demand_signal_aggregate |
| supply_constraint_signal_aggregate |

## Phase 3C 条件

- 当前不具备进入 Phase 3C 的生产数据条件：实际季度官方文本快照或 validated 信号覆盖不足。
