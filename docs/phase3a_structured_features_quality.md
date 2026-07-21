# Phase 3A 结构化外部特征数据质量报告

本报告仅覆盖结构化外部特征数据集。本阶段未训练任何预测模型，未构建预测区间，未运行正式 nowcast 回测，未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。

## 覆盖范围

- NVIDIA 目标财季：12 个。
- 四家 hyperscaler CapEx 全部可用的财季：12 个。
- 仅可计算 partial aggregate 的财季：0 个。
- hyperscaler CapEx 完全不可用的财季：0 个。
- 具备行级官方 `published_at` 的 TSMC 月度记录：18 条。
- IR document manifest 行数：4，其中 fetched：4。

`schema_status` 表示表结构和构建规则校验状态，取值为 `validated` 或 `invalid`。`coverage_status` 表示生产数据覆盖状态，取值为 `complete`、`partial`、`unavailable` 或 `conflict`。

| 特征 | 数值覆盖 | YoY 覆盖 | QoQ 覆盖 |
| --- | --- | --- | --- |
| msft_capex | 12 | 0 | 0 |
| googl_capex | 12 | 0 | 0 |
| amzn_capex | 12 | 0 | 0 |
| meta_capex | 12 | 0 | 0 |
| tsmc_latest_month_revenue_yoy | 5 | n/a | n/a |

| target_fiscal_year | target_fiscal_quarter | forecast_as_of_date | CapEx available_count | coverage_status | TSMC months_available |
| --- | --- | --- | --- | --- | --- |
| 2024 | Q2 | 2023-05-24T00:00:00+00:00 | 4 | complete | 0 |
| 2024 | Q3 | 2023-08-23T00:00:00+00:00 | 4 | complete | 0 |
| 2024 | Q4 | 2023-11-21T00:00:00+00:00 | 4 | complete | 0 |
| 2025 | Q1 | 2024-02-21T00:00:00+00:00 | 4 | complete | 0 |
| 2025 | Q2 | 2024-05-22T00:00:00+00:00 | 4 | complete | 0 |
| 2025 | Q3 | 2024-08-28T00:00:00+00:00 | 4 | complete | 0 |
| 2025 | Q4 | 2024-11-20T00:00:00+00:00 | 4 | complete | 0 |
| 2026 | Q1 | 2025-02-26T00:00:00+00:00 | 4 | complete | 1 |
| 2026 | Q2 | 2025-05-28T00:00:00+00:00 | 4 | complete | 4 |
| 2026 | Q3 | 2025-08-27T00:00:00+00:00 | 4 | complete | 7 |
| 2026 | Q4 | 2025-11-19T00:00:00+00:00 | 4 | complete | 10 |
| 2027 | Q1 | 2026-02-25T00:00:00+00:00 | 4 | complete | 13 |

## CapEx 定义

| 公司 | 定义 | SEC concept alias | 已加载的验证季度记录 |
| --- | --- | --- | --- |
| MSFT | Purchases of property and equipment cash-flow CapEx | PaymentsToAcquirePropertyPlantAndEquipment, PaymentsToAcquireProductiveAssets, PaymentsToAcquirePropertyAndEquipment | 70 |
| GOOGL | Purchases of property and equipment cash-flow CapEx | PaymentsToAcquirePropertyPlantAndEquipment, PaymentsToAcquireProductiveAssets, PaymentsToAcquirePropertyAndEquipment | 44 |
| AMZN | Purchases of property and equipment cash-flow CapEx | PaymentsToAcquirePropertyPlantAndEquipment, PaymentsToAcquireProductiveAssets, PaymentsToAcquirePropertyAndEquipment | 67 |
| META | Purchases of property and equipment cash-flow CapEx | PaymentsToAcquirePropertyPlantAndEquipment, PaymentsToAcquireProductiveAssets, PaymentsToAcquirePropertyAndEquipment | 57 |

CapEx 标准化为 USD billions。YTD 记录会转换为单季度值：Q2 = Q2 YTD - Q1，Q3 = Q3 YTD - Q2 YTD，Q4 = FY - Q1 - Q2 - Q3。YTD 值不会被直接当作单季度 CapEx 使用。
完整 `aggregate_hyperscaler_capex` 仅在四家公司均可用时生成；`partial_hyperscaler_capex` 单独记录 1-3 家可用时的部分合计，不得和完整 aggregate 混淆。

## Phase 3A.2 负值 Q4 CapEx 审计

- 旧逻辑复现出的负值 Q4 差值记录：14 条。
- 旧逻辑负值根因计数：{'period_mismatch': 14}。
- 重建后生产 CapEx 表中负值 Q4 记录：0 条。
- 重建后生产 CapEx 表中 review/conflict 记录：0 条。

| ticker | fiscal_year | legacy_derived_q4 | root_cause | audit_status |
| --- | --- | --- | --- | --- |
| MSFT | 2014 | -0.158 | period_mismatch | root_cause_identified |
| MSFT | 2025 | -2.497 | period_mismatch | root_cause_identified |
| GOOGL | 2019 | -4.874 | period_mismatch | root_cause_identified |
| GOOGL | 2025 | -6.008 | period_mismatch | root_cause_identified |
| AMZN | 2011 | -0.278 | period_mismatch | root_cause_identified |
| AMZN | 2012 | -0.281 | period_mismatch | root_cause_identified |
| AMZN | 2015 | -0.304 | period_mismatch | root_cause_identified |
| AMZN | 2021 | -8.456 | period_mismatch | root_cause_identified |
| AMZN | 2022 | -1.978 | period_mismatch | root_cause_identified |
| AMZN | 2025 | -2.436 | period_mismatch | root_cause_identified |
| META | 2013 | -0.431 | period_mismatch | root_cause_identified |
| META | 2017 | -0.699 | period_mismatch | root_cause_identified |
| META | 2019 | -2.881 | period_mismatch | root_cause_identified |
| META | 2023 | -3.698 | period_mismatch | root_cause_identified |

负值 Q4 不会被 `abs()`、`clip()` 或填 0 修复。若按 period_start/period_end 和 annual filing 时点兼容事实仍得到负值，该记录进入 `review`，并从完整 aggregate、partial aggregate、YoY 和 QoQ 中排除。

## Cloud Growth

Cloud growth 字段已预留，但当前生成表中保持 NA，因为四家公司经复核的官方 IR 文本记录尚未形成结构化生产值。解析器会保留 reported 与 constant-currency 口径，不会把不同口径混成一个均值。

## CapEx Guidance Revisions

CapEx guidance revision 字段已预留，但当前生成表中保持 NA/count 0。定量与定性解析规则已通过离线测试；定性修订不会被转换成精确百分比。

## TSMC 特征

`tsmc_three_month_momentum` 定义为：最新可用三个月平均 YoY 减去此前三个月平均 YoY。TSMC 行只有在存在可靠的行级 `published_at`，且 `published_at <= forecast_as_of_date` 时才可进入特征。

## 时间对齐

每个候选特征都按 NVIDIA 目标财季的 `forecast_as_of_date` 做 as-of 过滤。Lineage 记录会区分已纳入、已被更新记录替代、预测日之后发布、以及无来源的情况。

- Lineage 行数：3072。
- 冲突 lineage 行数：0。

## 当前缺失或待复核项

- cloud growth and CapEx guidance revisions require reviewed IR text records
- cloud growth and CapEx guidance revisions require reviewed IR text records; TSMC monthly rows unavailable with reliable published_at by forecast date

## 生产覆盖验收结论

- 四家公司均已解析出 CapEx 记录。
- SEC 生产快照已可支持当前 CapEx 解析。
- 生产表已可计算至少一个完整 `aggregate_hyperscaler_capex`。
- TSMC 已具备部分官方发布日期覆盖。
- 当前具备进入 Phase 3B 的生产覆盖条件。

## Phase 3B 准备状态

特征表与 lineage schema 已准备好在 Phase 3B 接入经复核的文本信号记录。当前 CapEx 结构化覆盖已完成；cloud growth 与 CapEx guidance revision 仍等待 Phase 3B 的正式文本信号生产化。
