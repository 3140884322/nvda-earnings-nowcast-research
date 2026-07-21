# Phase 4B.4 Cloud Growth 定向回填报告

本阶段未训练 Ridge、未构建 Prediction Interval、未保存 production model、未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。

## 六个早期目标季度诊断

| target | feature | expected_source_period | parse_status | value | published_at | missing_reason |
| --- | --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | msft_azure_growth_reported | MSFT FY2022 Q1 | included | 0.5 | 2021-10-26T00:00:00+00:00 | none |
| FY2022 Q4 | amzn_aws_growth | AMZN 2021 Q3 | included | 0.39 | 2021-10-29T00:00:00+00:00 | none |
| FY2023 Q1 | msft_azure_growth_reported | MSFT FY2022 Q2 | included | 0.46 | 2022-01-25T00:00:00+00:00 | none |
| FY2023 Q1 | amzn_aws_growth | AMZN 2021 Q4 | included | 0.37 | 2022-02-04T00:00:00+00:00 | none |
| FY2023 Q2 | msft_azure_growth_reported | MSFT FY2022 Q3 | included | 0.46 | 2022-04-26T00:00:00+00:00 | none |
| FY2023 Q2 | amzn_aws_growth | AMZN 2022 Q1 | included | 0.37 | 2022-04-29T00:00:00+00:00 | none |
| FY2023 Q3 | msft_azure_growth_reported | MSFT FY2022 Q4 | included | 0.45 | 2022-07-28T00:00:00+00:00 | none |
| FY2023 Q3 | amzn_aws_growth | AMZN 2022 Q2 | included | 0.33 | 2022-07-29T00:00:00+00:00 | none |
| FY2023 Q4 | msft_azure_growth_reported | MSFT FY2023 Q1 | included | 0.35 | 2022-10-25T00:00:00+00:00 | none |
| FY2023 Q4 | amzn_aws_growth | AMZN 2022 Q3 | included | 0.27 | 2022-10-28T00:00:00+00:00 | none |
| FY2024 Q1 | msft_azure_growth_reported | MSFT FY2023 Q2 | included | 0.31 | 2023-01-24T00:00:00+00:00 | none |
| FY2024 Q1 | amzn_aws_growth | AMZN 2022 Q4 | included | 0.29 | 2023-02-03T00:00:00+00:00 | none |

## 当前生产覆盖

- Manifest 行数：295。
- validated 官方信号行数：186。
- review 行数：445。
- 18季度 Azure reported 覆盖：18/18。
- 18季度 AWS YoY 覆盖：18/18。
- 18季度 joint Cloud Growth 覆盖：18/18。
- 六个早期目标季度 Azure 覆盖：6/6。
- 六个早期目标季度 AWS 覆盖：6/6。
- 六个早期目标季度 joint 覆盖：6/6。
- min_train=8 后共同 OOS：10。

| target | forecast_as_of | Azure available | AWS available | joint available | missing reason |
| --- | --- | --- | --- | --- | --- |
| FY2022 Q4 | 2021-11-17T00:00:00+00:00 | True | True | True |  |
| FY2023 Q1 | 2022-02-16T00:00:00+00:00 | True | True | True |  |
| FY2023 Q2 | 2022-05-25T00:00:00+00:00 | True | True | True |  |
| FY2023 Q3 | 2022-08-24T00:00:00+00:00 | True | True | True |  |
| FY2023 Q4 | 2022-11-16T00:00:00+00:00 | True | True | True |  |
| FY2024 Q1 | 2023-02-22T00:00:00+00:00 | True | True | True |  |
| FY2024 Q2 | 2023-05-24T00:00:00+00:00 | True | True | True |  |
| FY2024 Q3 | 2023-08-23T00:00:00+00:00 | True | True | True |  |
| FY2024 Q4 | 2023-11-21T00:00:00+00:00 | True | True | True |  |
| FY2025 Q1 | 2024-02-21T00:00:00+00:00 | True | True | True |  |
| FY2025 Q2 | 2024-05-22T00:00:00+00:00 | True | True | True |  |
| FY2025 Q3 | 2024-08-28T00:00:00+00:00 | True | True | True |  |
| FY2025 Q4 | 2024-11-20T00:00:00+00:00 | True | True | True |  |
| FY2026 Q1 | 2025-02-26T00:00:00+00:00 | True | True | True |  |
| FY2026 Q2 | 2025-05-28T00:00:00+00:00 | True | True | True |  |
| FY2026 Q3 | 2025-08-27T00:00:00+00:00 | True | True | True |  |
| FY2026 Q4 | 2025-11-19T00:00:00+00:00 | True | True | True |  |
| FY2027 Q1 | 2026-02-25T00:00:00+00:00 | True | True | True |  |

## 口径约束

- Azure 仅使用 `Azure and other cloud services` 的 reported YoY；constant-currency 不会替代 reported。
- AWS 仅使用 AWS YoY；若官方未直接给 YoY，可由同一官方文件的本期与上年同期 AWS revenue 计算并保留公式。
- `published_at > forecast_as_of_date` 的记录不会进入特征；同日按日期级粒度允许 `<=`。
- 缺失保持 NA，不填 0、不插值、不前向填充，也不当作 neutral。

## 阻塞项

- `SEC_USER_AGENT_not_set_for_live_SEC_downloads`

## 结论

- 已达到重新运行固定 Phase 4B.1 实验的数据门槛；本阶段按要求停止，未训练模型。
