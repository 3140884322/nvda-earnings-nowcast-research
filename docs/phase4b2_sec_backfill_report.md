# Phase 4B.2 SEC 历史回填验收报告

本报告只覆盖官方 SEC 文件回填状态。本阶段未训练 Ridge、未重新计算模型结论、未构建 Prediction Interval、未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。

## 回填结果

- 新增 NVIDIA 目标季度：6。
- 最终连续范围：FY2022 Q4 至 FY2027 Q1。
- 最终连续季度数：18。
- 是否达到至少18个连续季度：True。
- Azure reported 覆盖：12/18。
- AWS YoY 覆盖：13/18。
- 两个特征共同完整数量：12/18。
- 预计 min_train=8 后共同 OOS：4。
- 是否达到至少10个共同OOS条件：False。
- manual review 进入主表数量：0。
- conflict 主表数量：0。

## 新增季度明细

| target_quarter | guidance_published_at | guidance_midpoint | actual_revenue | actual_available_at | azure_reported | aws_yoy | guidance_source | actual_source | cloud_source | review_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 2021-11-17T00:00:00+00:00 | 7.400 | 7.643 | 2022-02-16T00:00:00+00:00 | n/a | n/a | https://www.sec.gov/Archives/edgar/data/1045810/000104581021000160/q3fy22pr.htm | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000008/q4fy22pr.htm | official_text_lineage | auto_passed |
| FY2023 Q1 | 2022-02-16T00:00:00+00:00 | 8.100 | 8.288 | 2022-05-25T00:00:00+00:00 | n/a | n/a | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000008/q4fy22pr.htm | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000073/q1fy23pr.htm | official_text_lineage | auto_passed |
| FY2023 Q2 | 2022-05-25T00:00:00+00:00 | 8.100 | 6.704 | 2022-08-24T00:00:00+00:00 | n/a | n/a | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000073/q1fy23pr.htm | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000136/q2fy23pr.htm | official_text_lineage | auto_passed |
| FY2023 Q3 | 2022-08-24T00:00:00+00:00 | 5.900 | 5.931 | 2022-11-16T00:00:00+00:00 | n/a | n/a | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000136/q2fy23pr.htm | https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json | official_text_lineage | auto_passed |
| FY2023 Q4 | 2022-11-16T00:00:00+00:00 | 6.000 | 6.051 | 2023-02-22T00:00:00+00:00 | n/a | n/a | https://www.sec.gov/Archives/edgar/data/1045810/000104581022000163/q3fy23pr.htm | https://www.sec.gov/Archives/edgar/data/1045810/000104581023000014/q4fy23pr.htm | official_text_lineage | auto_passed |
| FY2024 Q1 | 2023-02-22T00:00:00+00:00 | 6.500 | 7.192 | 2023-05-24T00:00:00+00:00 | n/a | 29.0% | https://www.sec.gov/Archives/edgar/data/1045810/000104581023000014/q4fy23pr.htm | https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json | official_text_lineage | auto_passed |

## 缺失与复核

| target_quarter | root_cause | review_status | validation_notes |
| --- | --- | --- | --- |

## 已定位 SEC 附件候选

- archive_index 中定位的候选附件：26。
| accession | form | filing_date | document_filename | exhibit_type | document_role | download_status |
| --- | --- | --- | --- | --- | --- | --- |
| 0001045810-21-000007 | 8-K | 2021-02-24 | q4fy21cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-21-000007 | 8-K | 2021-02-24 | q4fy21pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-21-000047 | 8-K | 2021-04-12 | exhibit991pressrelease.htm | EX-99.1 | earnings_exhibit | fetched |
| 0001045810-21-000063 | 8-K | 2021-05-26 | q1fy22cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-21-000063 | 8-K | 2021-05-26 | q1fy22pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-21-000128 | 8-K | 2021-08-18 | q2fy22cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-21-000128 | 8-K | 2021-08-18 | q2fy22pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-21-000160 | 8-K | 2021-11-17 | q3fy22cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-21-000160 | 8-K | 2021-11-17 | q3fy22pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-22-000008 | 8-K | 2022-02-16 | q4fy22cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-22-000008 | 8-K | 2022-02-16 | q4fy22pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-22-000073 | 8-K | 2022-05-25 | q1fy23cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-22-000073 | 8-K | 2022-05-25 | q1fy23pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-22-000133 | 8-K | 2022-08-08 | pressrelease.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-22-000136 | 8-K | 2022-08-24 | q2fy23cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-22-000136 | 8-K | 2022-08-24 | q2fy23pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-22-000163 | 8-K | 2022-11-16 | q3fy23cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-22-000163 | 8-K | 2022-11-16 | q3fy23pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-23-000014 | 8-K | 2023-02-22 | q4fy23cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-23-000014 | 8-K | 2023-02-22 | q4fy23pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-23-000087 | 8-K | 2023-05-24 | q1fy24cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-23-000087 | 8-K | 2023-05-24 | q1fy24pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-23-000171 | 8-K | 2023-08-23 | q2fy24cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-23-000171 | 8-K | 2023-08-23 | q2fy24pr.htm | EARNINGS_RELEASE | earnings_release | fetched |
| 0001045810-23-000225 | 8-K | 2023-11-21 | q3fy24cfocommentary.htm | CFO_COMMENTARY | cfo_commentary | fetched |
| 0001045810-23-000225 | 8-K | 2023-11-21 | q3fy24pr.htm | EARNINGS_RELEASE | earnings_release | fetched |

## 阻塞项

- `eligible_common_OOS_quarters_less_than_10`
- `not_all_quarters_have_both_fixed_cloud_growth_features`

## 结论

- 未达到重新运行固定 Phase 4B.1 实验的条件；不得使用第三方来源或填充值补齐。
