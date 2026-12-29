# Supplementary tables · 补充表格

From the repository root run **python -B scripts/check_supplement.py** with Python 3.11 or later. The check uses the displayed precision of each estimate. It compares summaries and does not refit models or regenerate intervals from question-level records.

在仓库根目录运行上述命令。核对采用各字段的显示精度，范围限于汇总结果，不包含逐题重拟合和重新抽样。空缺符号 — 表示该项未报告。

| Table | Reported values · 报告值 | Comparison source · 核对来源 |
| --- | --- | --- |
| [S1](S1.csv) | Keyed margins and accuracy changes · 目标答案分差与准确率变化 | [Behaviour](../aggregates/behavior.csv), [percentage points](../aggregates/accuracy.csv) |
| [S2](S2.csv) | Readout and selectivity · 读出与选择性 | [Readouts](../aggregates/readout.csv) |
| S3 · 4B | [Signed D](S3_D.csv), [absolute C](S3_C.csv) · 有符号和绝对强度差 | [Edits](../aggregates/edits.csv), H8 and strength, H6 removal and H7 transfer |
| S4 · 0.8B | [Signed D](S4_D.csv), [absolute C](S4_C.csv) · 同一比较 | [Edits](../aggregates/edits.csv), same families as S3 |
| [S5](S5.csv) | Matched edit lengths · 编辑长度匹配 | [Pair counts](../panels/norms.csv) |
| S6 | [Errors](S6_errors.csv), [contrasts](S6_contrasts.csv) · 留出题目误差及配对差值 | [Prediction](../aggregates/prediction.csv), R is the vocabulary readout and G the gradient |
| [S7](S7.csv) | Checkpoint IDs and revision prefixes · 模型与版本前缀 | [Models](../../configs/models.yaml), layer lists are descriptive |
| [S8](S8.csv) | Historical comparisons · 历史工作记忆比较 | [Similarity](../aggregates/similarity.csv), Spearman correlations only |

S8 retains the reported bootstrap intervals and Monte Carlo P values. The exact test in the aggregate file enumerates all 120 permutations of five conditions. The two P columns use different methods. Only the correlations are compared here.

S8 保留原始报告的区间与蒙特卡洛 P 值。汇总表另列五个条件下 120 种排列的精确检验。本脚本只核对八个相关系数。
