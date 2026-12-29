# 逐图输入

[首页](../README.zh-CN.md)

## 图 1

提示效应与特异性

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 1A | schematic(1A) · --artwork: PNG · 否则由代码绘制 | [1A.png](../figures/artwork/1A.png) | [figure_1()](../src/ipm/visualization/figures.py#L445) |
| 1B | detected, reliable, H3 · 所有模型与任务组合 | [behavior.csv](../data/panels/behavior.csv) · [H3 · behavior.csv](../data/aggregates/behavior.csv) | [figure_1()](../src/ipm/visualization/figures.py#L445) |
| 1C | 4B · margin, margin_lo, margin_hi | [behavior.csv](../data/panels/behavior.csv) | [figure_1()](../src/ipm/visualization/figures.py#L445) |
| 1D | 0.8B · margin, margin_lo, margin_hi | [behavior.csv](../data/panels/behavior.csv) | [figure_1()](../src/ipm/visualization/figures.py#L445) |
| 1E | 2B Base · margin, margin_lo, margin_hi | [behavior.csv](../data/panels/behavior.csv) | [figure_1()](../src/ipm/visualization/figures.py#L445) |
| 1F | OLMo · margin, margin_lo, margin_hi | [behavior.csv](../data/panels/behavior.csv) | [figure_1()](../src/ipm/visualization/figures.py#L445) |

## 图 2

词表读出与选择性

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 2A | schematic(2A) · --artwork: PNG · 否则由代码绘制 | [2A.png](../figures/artwork/2A.png) | [figure_2()](../src/ipm/visualization/figures.py#L524) |
| 2B | task order · q, selective · three Qwen models | [behavior.csv](../data/panels/behavior.csv) · [readout.csv](../data/panels/readout.csv) | [figure_2()](../src/ipm/visualization/figures.py#L524) |
| 2C | 4B · BF16 · detected, reliable, removal_q, transfer_q | [behavior.csv](../data/panels/behavior.csv) · [interventions.csv](../data/panels/interventions.csv) | [figure_2()](../src/ipm/visualization/figures.py#L524) |
| 2D | 0.8B · BF16 · detected, reliable, removal_q, transfer_q | [behavior.csv](../data/panels/behavior.csv) · [interventions.csv](../data/panels/interventions.csv) | [figure_2()](../src/ipm/visualization/figures.py#L524) |

## 图 3

有符号斜率与干预强度

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 3A | schematic(3A) · --artwork: PNG · 否则由代码绘制 | [3A.png](../figures/artwork/3A.png) | [figure_3()](../src/ipm/visualization/figures.py#L579) |
| 3B | 4B · BF16, FP32 · signed | [interventions.csv](../data/panels/interventions.csv) | [figure_3()](../src/ipm/visualization/figures.py#L579) |
| 3C | 4B · BF16, FP32 · strength | [interventions.csv](../data/panels/interventions.csv) | [figure_3()](../src/ipm/visualization/figures.py#L579) |
| 3D | 0.8B · BF16, FP32 · signed | [interventions.csv](../data/panels/interventions.csv) | [figure_3()](../src/ipm/visualization/figures.py#L579) |
| 3E | 0.8B · BF16, FP32 · strength | [interventions.csv](../data/panels/interventions.csv) | [figure_3()](../src/ipm/visualization/figures.py#L579) |

## 图 4

留出题目上的预测

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 4A | schematic(4A) · --artwork: PNG · 否则由代码绘制 | [4A.png](../figures/artwork/4A.png) | [figure_4()](../src/ipm/visualization/figures.py#L625) |
| 4B | 4B · baseline, readout, gradient, both × 1000 | [prediction.csv](../data/panels/prediction.csv) | [figure_4()](../src/ipm/visualization/figures.py#L625) |
| 4C | 0.8B · baseline, readout, gradient, both × 1000 | [prediction.csv](../data/panels/prediction.csv) | [figure_4()](../src/ipm/visualization/figures.py#L625) |
| 4D | reduction, reduction_lo, reduction_hi · 两个模型 | [prediction.csv](../data/panels/prediction.csv) | [figure_4()](../src/ipm/visualization/figures.py#L625) |

## 图 S1

任务正确率变化

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S1A | 4B · accuracy_pp | [behavior.csv](../data/panels/behavior.csv) | [figure_S1()](../src/ipm/visualization/figures.py#L662) |
| S1B | 0.8B · accuracy_pp | [behavior.csv](../data/panels/behavior.csv) | [figure_S1()](../src/ipm/visualization/figures.py#L662) |
| S1C | 2B Base · accuracy_pp | [behavior.csv](../data/panels/behavior.csv) | [figure_S1()](../src/ipm/visualization/figures.py#L662) |
| S1D | OLMo · accuracy_pp | [behavior.csv](../data/panels/behavior.csv) | [figure_S1()](../src/ipm/visualization/figures.py#L662) |

## 图 S2

方向对照与编辑长度

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S2A | 4B · task × precision · removal_q | [interventions.csv](../data/panels/interventions.csv) | [figure_S2()](../src/ipm/visualization/figures.py#L704) |
| S2B | 4B · task × precision · transfer_q | [interventions.csv](../data/panels/interventions.csv) | [figure_S2()](../src/ipm/visualization/figures.py#L704) |
| S2C | 0.8B · task × precision · removal_q | [interventions.csv](../data/panels/interventions.csv) | [figure_S2()](../src/ipm/visualization/figures.py#L704) |
| S2D | 0.8B · task × precision · transfer_q | [interventions.csv](../data/panels/interventions.csv) | [figure_S2()](../src/ipm/visualization/figures.py#L704) |
| S2E | request, delivered, pairs | [norms.csv](../data/panels/norms.csv) | [figure_S2()](../src/ipm/visualization/figures.py#L704) |
