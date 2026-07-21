# Phase 3C 统一 Feature Builder 与建模资格审查

本报告只覆盖统一特征表、feature inventory、lineage 和建模前资格审查。本阶段未训练任何模型，未做参数调优、正式回测、预测区间、Streamlit 页面、期权模块、买卖建议或自动交易。

## 统一表

- `nvda_modeling_dataset_phase3c.csv` 行列数：18 x 78。
- 输入行数：{'guidance_actuals': 18, 'baseline_predictions': 18, 'structured_features': 12, 'official_text_features': 18}。
- 主键：`target_fiscal_year`, `target_fiscal_quarter`。
- 每个目标财季唯一；一对多 lineage 不参与主表 join，因此不会造成 row inflation。

| target_fiscal_year | target_fiscal_quarter | forecast_as_of_date | guidance_midpoint | actual_revenue | guidance_beat_pct | aggregate_hyperscaler_capex | msft_azure_growth_reported | amzn_aws_growth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | Q4 | 2021-11-17T00:00:00+00:00 | 7.4 | 7.643 | 0.03283783783783776 | NA | NA | NA |
| 2023 | Q1 | 2022-02-16T00:00:00+00:00 | 8.1 | 8.288 | 0.023209876543209954 | NA | NA | NA |
| 2023 | Q2 | 2022-05-25T00:00:00+00:00 | 8.1 | 6.704 | -0.17234567901234568 | NA | NA | NA |
| 2023 | Q3 | 2022-08-24T00:00:00+00:00 | 5.9 | 5.931 | 0.005254237288135541 | NA | NA | NA |
| 2023 | Q4 | 2022-11-16T00:00:00+00:00 | 6.0 | 6.051 | 0.008500000000000027 | NA | NA | NA |

## 目标变量

- `actual_revenue` 保留为已实现实际收入，用于后续监督学习目标构造。
- `guidance_beat_amount = actual_revenue - guidance_midpoint`。
- `guidance_beat_pct = (actual_revenue - guidance_midpoint) / guidance_midpoint`。
- 后续第一版模型建议优先预测 `guidance_beat_pct`，再还原为 revenue；这样更贴合“相对公司指引超/低多少”的问题，也降低收入水平趋势对小样本模型的支配。

## 特征覆盖率与资格

| feature_name | group | non_null | coverage | eligibility | reason |
| --- | --- | --- | --- | --- | --- |
| aggregate_hyperscaler_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| partial_hyperscaler_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| aggregate_capex_yoy | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| aggregate_capex_qoq | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| hyperscalers_available_count | coverage_metadata | 18 | 100.0% | eligible_exploratory | metadata_feature_use_with_caution |
| tsmc_latest_month_revenue_yoy | structured_tsmc | 5 | 27.8% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_average_yoy | structured_tsmc | 4 | 22.2% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_momentum | structured_tsmc | 3 | 16.7% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_months_available | coverage_metadata | 12 | 66.7% | eligible_exploratory | metadata_feature_use_with_caution |
| msft_azure_growth_reported | official_text_cloud_growth | 12 | 66.7% | eligible_primary | none |
| msft_azure_growth_constant_currency | official_text_cloud_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| googl_cloud_growth | official_text_cloud_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| amzn_aws_growth | official_text_cloud_growth | 13 | 72.2% | eligible_primary | none |
| meta_infrastructure_demand_proxy | official_text_cloud_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| capex_guidance_revision_score | official_text_capex_guidance | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| msft_capex_guidance_revision | official_text_capex_guidance | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex_guidance_revision | official_text_capex_guidance | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex_guidance_revision | official_text_capex_guidance | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex_guidance_revision | official_text_capex_guidance | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| capex_guidance_positive_count | coverage_metadata | 18 | 100.0% | excluded | constant_or_near_constant |
| capex_guidance_negative_count | coverage_metadata | 18 | 100.0% | excluded | constant_or_near_constant |
| capex_guidance_available_count | coverage_metadata | 18 | 100.0% | excluded | constant_or_near_constant |
| ai_demand_signal_aggregate | official_text_transparent_signal | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| supply_constraint_signal_aggregate | official_text_transparent_signal | 5 | 27.8% | insufficient_coverage | coverage_below_6_of_12 |
| capex_acceleration_signal_aggregate | official_text_transparent_signal | 6 | 33.3% | excluded | constant_or_near_constant |
| datacenter_buildout_signal_aggregate | official_text_transparent_signal | 12 | 66.7% | excluded | constant_or_near_constant |
| deployment_delay_signal_aggregate | official_text_transparent_signal | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| product_transition_signal_aggregate | official_text_transparent_signal | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| monetization_signal_aggregate | official_text_transparent_signal | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| text_signal_available_count | coverage_metadata | 18 | 100.0% | eligible_exploratory | metadata_feature_use_with_caution |
| msft_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| msft_capex_yoy | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| msft_capex_qoq | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| googl_capex_yoy | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex_qoq | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| amzn_capex_yoy | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex_qoq | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex | structured_capex | 12 | 66.7% | eligible_exploratory | trend_risk |
| meta_capex_yoy | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex_qoq | structured_capex_growth | 0 | 0.0% | insufficient_coverage | coverage_below_6_of_12 |

### eligible_primary

- `msft_azure_growth_reported`
- `amzn_aws_growth`

### eligible_exploratory

- `aggregate_hyperscaler_capex`
- `partial_hyperscaler_capex`
- `hyperscalers_available_count`
- `tsmc_months_available`
- `text_signal_available_count`
- `msft_capex`
- `googl_capex`
- `amzn_capex`
- `meta_capex`

### excluded 或 insufficient

| feature_name | status | reason |
| --- | --- | --- |
| aggregate_capex_yoy | insufficient_coverage | coverage_below_6_of_12 |
| aggregate_capex_qoq | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_latest_month_revenue_yoy | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_average_yoy | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_momentum | insufficient_coverage | coverage_below_6_of_12 |
| msft_azure_growth_constant_currency | insufficient_coverage | coverage_below_6_of_12 |
| googl_cloud_growth | insufficient_coverage | coverage_below_6_of_12 |
| meta_infrastructure_demand_proxy | insufficient_coverage | coverage_below_6_of_12 |
| capex_guidance_revision_score | insufficient_coverage | coverage_below_6_of_12 |
| msft_capex_guidance_revision | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex_guidance_revision | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex_guidance_revision | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex_guidance_revision | insufficient_coverage | coverage_below_6_of_12 |
| capex_guidance_positive_count | excluded | constant_or_near_constant |
| capex_guidance_negative_count | excluded | constant_or_near_constant |
| capex_guidance_available_count | excluded | constant_or_near_constant |
| ai_demand_signal_aggregate | insufficient_coverage | coverage_below_6_of_12 |
| supply_constraint_signal_aggregate | insufficient_coverage | coverage_below_6_of_12 |
| capex_acceleration_signal_aggregate | excluded | constant_or_near_constant |
| datacenter_buildout_signal_aggregate | excluded | constant_or_near_constant |
| deployment_delay_signal_aggregate | insufficient_coverage | coverage_below_6_of_12 |
| product_transition_signal_aggregate | insufficient_coverage | coverage_below_6_of_12 |
| monetization_signal_aggregate | insufficient_coverage | coverage_below_6_of_12 |
| msft_capex_yoy | insufficient_coverage | coverage_below_6_of_12 |
| msft_capex_qoq | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex_yoy | insufficient_coverage | coverage_below_6_of_12 |
| googl_capex_qoq | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex_yoy | insufficient_coverage | coverage_below_6_of_12 |
| amzn_capex_qoq | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex_yoy | insufficient_coverage | coverage_below_6_of_12 |
| meta_capex_qoq | insufficient_coverage | coverage_below_6_of_12 |

## TSMC 限制

| feature_name | non_null | coverage | status | reason |
| --- | --- | --- | --- | --- |
| tsmc_latest_month_revenue_yoy | 5 | 27.8% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_average_yoy | 4 | 22.2% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_three_month_momentum | 3 | 16.7% | insufficient_coverage | coverage_below_6_of_12 |
| tsmc_months_available | 12 | 66.7% | eligible_exploratory | metadata_feature_use_with_caution |

TSMC 数值特征目前只有后半段季度具备官方 `published_at` 覆盖，`tsmc_latest_month_revenue_yoy` 当前为 5/18，三个月均值和 momentum 更少。因此当前低于 exploratory 的最小覆盖门槛，只能作为后续覆盖改善后的探索候选；`tsmc_months_available` 是覆盖元数据，不是需求信号。

## CapEx Level 趋势风险

| feature_name | coverage | status | reason |
| --- | --- | --- | --- |
| aggregate_hyperscaler_capex | 66.7% | eligible_exploratory | trend_risk |
| partial_hyperscaler_capex | 66.7% | eligible_exploratory | trend_risk |
| msft_capex | 66.7% | eligible_exploratory | trend_risk |
| googl_capex | 66.7% | eligible_exploratory | trend_risk |
| amzn_capex | 66.7% | eligible_exploratory | trend_risk |
| meta_capex | 66.7% | eligible_exploratory | trend_risk |

CapEx level 类特征覆盖完整，但与时间趋势高度相关。在当前只有 18 行样本时，后续模型应优先等待 YoY/QoQ 覆盖，或对 level 特征做极小规模探索，不能把 level 的趋势相关误读为稳定因果关系。

## 高相关与冗余

| feature_a | feature_b | corr |
| --- | --- | --- |
| aggregate_hyperscaler_capex | partial_hyperscaler_capex | 1.0000 |
| aggregate_hyperscaler_capex | amzn_capex | 0.9889 |
| amzn_capex | partial_hyperscaler_capex | 0.9889 |
| tsmc_three_month_average_yoy | tsmc_three_month_momentum | -0.9847 |
| aggregate_hyperscaler_capex | googl_capex | 0.9815 |
| googl_capex | partial_hyperscaler_capex | 0.9815 |
| aggregate_hyperscaler_capex | meta_capex | 0.9797 |
| meta_capex | partial_hyperscaler_capex | 0.9797 |
| amzn_capex | meta_capex | 0.9789 |
| amzn_aws_growth | tsmc_three_month_momentum | 0.9783 |
| msft_azure_growth_reported | msft_capex | 0.9581 |
| aggregate_hyperscaler_capex | msft_capex | 0.9574 |
| msft_capex | partial_hyperscaler_capex | 0.9574 |
| amzn_capex | googl_capex | 0.9573 |
| tsmc_months_available | tsmc_three_month_momentum | 0.9508 |
| googl_capex | meta_capex | 0.9477 |
| meta_capex | tsmc_three_month_momentum | 0.9406 |
| googl_capex | msft_azure_growth_reported | 0.9404 |
| aggregate_hyperscaler_capex | msft_azure_growth_reported | 0.9371 |
| msft_azure_growth_reported | partial_hyperscaler_capex | 0.9371 |

### CapEx 与时间趋势

| feature_name | corr_with_time_index |
| --- | --- |
| aggregate_hyperscaler_capex | 0.9614 |
| msft_capex | 0.9156 |
| googl_capex | 0.9639 |
| amzn_capex | 0.9532 |
| meta_capex | 0.9170 |

### Component 与 Aggregate

| component_feature | corr_with_aggregate |
| --- | --- |
| msft_capex | 0.9574 |
| googl_capex | 0.9815 |
| amzn_capex | 0.9889 |
| meta_capex | 0.9797 |

高相关诊断只用于小样本审查，不会自动删除特征。

## 候选 Bundle

| bundle | feature_names | complete_case_rows | coverage | missing_quarters | known_risks |
| --- | --- | --- | --- | --- | --- |
| Bundle A minimal structured | `aggregate_hyperscaler_capex`, `tsmc_months_available` | 12 | 66.7% | FY2022 Q4, FY2023 Q1, FY2023 Q2, FY2023 Q3, FY2023 Q4, FY2024 Q1 | CapEx level is trend-heavy; TSMC months_available is coverage metadata, not a demand signal. |
| Bundle B structured + cloud | `aggregate_hyperscaler_capex`, `msft_azure_growth_reported`, `amzn_aws_growth` | 12 | 66.7% | FY2022 Q4, FY2023 Q1, FY2023 Q2, FY2023 Q3, FY2023 Q4, FY2024 Q1 | MSFT Azure and AWS are not a complete hyperscaler cloud universe; feature count remains small for the current sample. |
| Bundle C structured + cloud + text | `aggregate_hyperscaler_capex`, `msft_azure_growth_reported`, `amzn_aws_growth`, `capex_acceleration_signal_aggregate` | 6 | 33.3% | FY2022 Q4, FY2023 Q1, FY2023 Q2, FY2023 Q3, FY2023 Q4, FY2024 Q1, FY2024 Q2, FY2024 Q3, FY2024 Q4, FY2025 Q1, FY2025 Q2, FY2025 Q3 | The text signal has only partial coverage and limited variation; use only as a stress-tested exploratory bundle. |

18 行样本无法支撑高维外部特征。第一版实验不得超过 4 个外部特征，并且必须报告 complete-case 行数；本阶段没有做任何填补。

## Lineage

- 统一 lineage 行数：4908。
- included lineage 行数：399。
- included lineage 的 as-of 违规：0。
- 非空但 lineage 不完整的特征数：0。

所有最终非空候选特征至少有一条 `included=True` 的 Phase 3C lineage。所有带 `published_at` 的 included lineage 均满足 `published_at <= forecast_as_of_date`；同日官方来源按日期级粒度允许使用 `<=`。缺失值保持 NA，没有填 0，也没有当作 neutral。

## Phase 4A 资格结论

- eligible_primary 特征数：2。
- eligible_exploratory 特征数：9。
- 当前具备进入 Phase 4A 最小模型实验的条件，但只能做非常小的、严格时间顺序的实验：建议目标为 `guidance_beat_pct`，首版外部特征不超过 2-3 个，并把 CapEx level 和文本信号作为高风险探索项。
