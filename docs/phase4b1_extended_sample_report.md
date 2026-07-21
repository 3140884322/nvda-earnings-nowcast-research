# Phase 4B.1 扩展样本 Ridge 复验报告

本报告使用完全预先固定的 Phase 4A 模型集合与实验设计。本阶段不新增特征、不做网格调参、不训练生产模型、不生成交易建议。

## 固定设计

- 目标：`guidance_beat_pct`。
- 模型：Midpoint、Historical Beat、Ridge A(Azure reported)、Ridge B(AWS YoY)、Ridge C(二者)。
- 扩展主实验参数：`min_train_quarters=8`, `alpha=1.0`, `fit_intercept=True`。
- StandardScaler 只允许在每个训练 fold 上 fit。

## 扩展 Ridge 复验

主实验未执行，因为扩展样本没有达到至少18个连续季度且至少10个共同OOS季度的门槛。

| condition | value |
| --- | --- |
| validated continuous rows | 18 |
| joint Cloud Growth rows | 12 |
| eligible OOS after min_train=8 | 4 |
| blocking_reasons | only_4_eligible_oos_quarters_less_than_10; not_all_quarters_have_both_fixed_cloud_growth_features |

The AWS-growth Ridge result did not replicate reliably on the extended historical sample.

## Prediction Interval 最低条件

当前不具备研究正式 Prediction Interval 的最低条件；需要先补齐官方历史样本，使连续季度达到至少18行并形成至少10个共同OOS季度。
