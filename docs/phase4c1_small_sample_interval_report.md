# Phase 4C.1 小样本 Prediction Interval 与校准研究

This model is an earnings nowcast based on public information. It is not investment advice and does not guarantee stock-price direction.

本阶段只研究固定中心模型的小样本区间；没有新增模型、自动调参、生产化或交易建议。

## 研究设计

- 数据：FY2022 Q4 至 FY2027 Q1，18个连续 validated 季度。
- Outer：expanding one-step-ahead，min train=8，10个 OOS季度。
- Inner：每个 outer train 内重新执行 expanding one-step-ahead，min train=4。
- 中心：Guidance Midpoint、Historical Beat expanding mean、Ridge B（AWS YoY，alpha=1.0）。
- 主区间：guidance beat pct 空间中的 symmetric absolute-residual conformal-style interval。
- 有限样本 rank：`ceil((m + 1) * nominal_coverage)`，超过 m 时使用最大历史 score 并明确标记。
- 收入区间与 Winkler score 均以十亿美元为单位。

## 每fold校准规模

| outer quarter | outer train N | inner residual N | 80% rank | 90% rank | 80% limited | 90% limited |
| --- | --- | --- | --- | --- | --- | --- |
| FY2024 Q4 | 8 | 4 | 4 | 4 | False | True |
| FY2025 Q1 | 9 | 5 | 5 | 5 | False | True |
| FY2025 Q2 | 10 | 6 | 6 | 6 | False | True |
| FY2025 Q3 | 11 | 7 | 7 | 7 | False | True |
| FY2025 Q4 | 12 | 8 | 8 | 8 | False | True |
| FY2026 Q1 | 13 | 9 | 8 | 9 | False | False |
| FY2026 Q2 | 14 | 10 | 9 | 10 | False | False |
| FY2026 Q3 | 15 | 11 | 10 | 11 | False | False |
| FY2026 Q4 | 16 | 12 | 11 | 12 | False | False |
| FY2027 Q1 | 17 | 13 | 12 | 13 | False | False |

首个 outer fold 只有4个校准残差；residual count 随 outer train 从4递增到13。90%区间有 5/10 个fold因 rank 超过 m 而退化为最大历史残差。

## 全部10季

| model | nominal | covered | coverage | mean width | median width | mean score | below miss | above miss | mean miss distance | limited folds | max-score folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 80% | 10/10 | 100.0% | 14.025 | 13.536 | 14.025 | 0 | 0 | 0.000 | 0 | 5 |
| Guidance Midpoint Baseline | 90% | 10/10 | 100.0% | 19.463 | 18.347 | 19.463 | 0 | 0 | 0.000 | 5 | 10 |
| Historical Guidance Beat Baseline | 80% | 10/10 | 100.0% | 13.691 | 13.220 | 13.691 | 0 | 0 | 0.000 | 0 | 5 |
| Historical Guidance Beat Baseline | 90% | 10/10 | 100.0% | 19.408 | 18.294 | 19.408 | 0 | 0 | 0.000 | 5 | 10 |
| Ridge Model B | 80% | 10/10 | 100.0% | 9.634 | 9.098 | 9.634 | 0 | 0 | 0.000 | 0 | 5 |
| Ridge Model B | 90% | 10/10 | 100.0% | 9.720 | 9.162 | 9.720 | 0 | 0 | 0.000 | 5 | 10 |

## 早期4季

| model | nominal | covered | coverage | mean width | median width | mean score | below miss | above miss | mean miss distance | limited folds | max-score folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 80% | 4/4 | 100.0% | 11.908 | 11.851 | 11.908 | 0 | 0 | 0.000 | 0 | 4 |
| Guidance Midpoint Baseline | 90% | 4/4 | 100.0% | 11.908 | 11.851 | 11.908 | 0 | 0 | 0.000 | 4 | 4 |
| Historical Guidance Beat Baseline | 80% | 4/4 | 100.0% | 11.874 | 11.817 | 11.874 | 0 | 0 | 0.000 | 0 | 4 |
| Historical Guidance Beat Baseline | 90% | 4/4 | 100.0% | 11.874 | 11.817 | 11.874 | 0 | 0 | 0.000 | 4 | 4 |
| Ridge Model B | 80% | 4/4 | 100.0% | 5.947 | 5.918 | 5.947 | 0 | 0 | 0.000 | 0 | 4 |
| Ridge Model B | 90% | 4/4 | 100.0% | 5.947 | 5.918 | 5.947 | 0 | 0 | 0.000 | 4 | 4 |

## 后期6季

| model | nominal | covered | coverage | mean width | median width | mean score | below miss | above miss | mean miss distance | limited folds | max-score folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guidance Midpoint Baseline | 80% | 6/6 | 100.0% | 15.436 | 15.702 | 15.436 | 0 | 0 | 0.000 | 0 | 1 |
| Guidance Midpoint Baseline | 90% | 6/6 | 100.0% | 24.500 | 22.563 | 24.500 | 0 | 0 | 0.000 | 1 | 6 |
| Historical Guidance Beat Baseline | 80% | 6/6 | 100.0% | 14.903 | 15.109 | 14.903 | 0 | 0 | 0.000 | 0 | 1 |
| Historical Guidance Beat Baseline | 90% | 6/6 | 100.0% | 24.430 | 22.498 | 24.430 | 0 | 0 | 0.000 | 1 | 6 |
| Ridge Model B | 80% | 6/6 | 100.0% | 12.092 | 11.119 | 12.092 | 0 | 0 | 0.000 | 0 | 1 |
| Ridge Model B | 90% | 6/6 | 100.0% | 12.235 | 11.268 | 12.235 | 0 | 0 | 0.000 | 1 | 6 |

## 模型比较

- 80%：平均 interval score 最低为 Ridge Model B（9.634）；平均宽度最窄为 Ridge Model B（9.634）。
- 90%：平均 interval score 最低为 Ridge Model B（9.720）；平均宽度最窄为 Ridge Model B（9.720）。

Historical Beat 80%/90% 平均宽度分别为 13.691/19.408；Midpoint 为 14.025/19.463；Ridge B 为 9.634/9.720。宽度、覆盖与 interval score 必须合并解释，不能只因区间更宽而认为更好。
Historical Beat 相对 Midpoint 只略窄，且二者覆盖同为10/10；因此没有证据表明 Historical Beat 在当前校准样本上形成了实质更紧的区间。Ridge B 的区间反而最窄、score最低，并未表现为因系数漂移而更宽；但其 80%/90% 也都覆盖10/10，且最大score选择频繁，不能据此宣称校准更可靠。
Ridge B 在两个覆盖水平都没有 miss，因此当前样本无法检验其正 Bias 是否会系统性造成below-lower 或 above-upper miss。Historical Beat 仍是 Phase 4B.5 点预测最优中心，但区间层面的数值最优是 Ridge B；两者都不足以形成生产结论。

## 防泄漏审计

- 全部 60 条 model-fold-coverage 诊断的 leakage_check_status 均为 passed：True。
- Outer test及后续quarter没有进入校准残差。
- 每条inner residual均来自inner one-step-ahead预测；inner test没有进入自己的训练集。
- Historical Beat inner中心只使用更早且在inner forecast_as_of可用的actual。
- Ridge B在每个inner fold内单独fit scaler；诊断文件保存其训练季度、均值和标准差。
- Phase 4B.5 outer point复现：30/30；Phase 4A冻结预测复现：66/66。

## 小样本限制与分类

10个OOS无法证明统计校准；覆盖率每个季度跳动10个百分点。80%区间有 5/10 个fold、90%区间有 10/10 个fold直接选择当时最大历史score。这种机械保守性解释了10/10覆盖的一部分，且不能根据当前结果重选区间方法或覆盖水平。本阶段只能称为 small-sample uncertainty research。

- Guidance Midpoint Baseline: research_inconclusive
- Historical Guidance Beat Baseline: research_inconclusive
- Ridge Model B: research_inconclusive
- 综合研究分类：research_inconclusive。即使为 research_promising，也不代表 production calibrated。

## 结论

当前结果可用于比较三个既定中心在严格nested校准下的coverage、width和score，但不足以支持生产区间。下一步应先扩展官方历史样本，再在预先固定的方法上复验校准稳定性。
