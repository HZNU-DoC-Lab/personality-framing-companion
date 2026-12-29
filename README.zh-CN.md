# Personality Framing and Intervention Strength｜人格提示与干预强度

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#快速上手)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Do vocabulary readouts identify effective interventions in language models? Evidence from personality framing*

## 研究概述

同一道题，给语言模型换一种人格提示，它对两个答案的偏好可能随之改变。如果我们能从模型的内部活动中读出这种变化，能否据此找到最能改变答案偏好的干预方向？

我们先在四个语言模型上比较了五项任务，再对其中两个 Qwen 模型进行干预。我们把人格提示引起的内部活动变化分成两部分，一部分沿着词汇读出所定义的方向，另一部分与这些方向正交。分别干预这两部分后，我们发现，**在两个模型的全部五项任务中，正交分量对答案得分的影响都更大**。

为什么读出信号的强弱与干预效果会有差别？词汇读出衡量内部活动与一组词的对应关系。方向梯度则衡量沿某个方向微调内部活动时，正确答案相对于另一答案的得分会怎样变化。我们用这两种指标分别预测模型在未参与拟合的题目上对干预有多敏感。

## 主要发现

**怎样读图 3** · 图 A 展示怎样分解人格提示引起的变化。图 B、D 比较两种干预的有符号斜率，图 C、E 比较斜率的绝对值。两种差值都用对齐分量减去正交分量。以 0.8B 模型的变化检测任务为例，图 D 的差值为 +0.00260，图 E 的差值为 −0.00344。对齐分量的斜率更大，正交分量引起的得分变化幅度却更大。

[![图 3 两个模型的有符号斜率差和绝对斜率差](figures/main/Figure_3.png)](figures/main/Figure_3.svg)

**源数据** · [可编辑 SVG](figures/main/Figure_3.svg) · [绘图源表](data/panels/interventions.csv) · [完整估计](data/aggregates/edits.csv) · [计算示例](examples/signed_vs_strength.py)

每项任务有 60 道题用于确定干预方向，另有 60 道题用于检验干预效果。我们用正确答案与另一答案的得分差衡量模型的偏好，再看这个差值随干预剂量变化得有多快。上面的例子来自 BF16 计算。把干预和对应的基线改用局部 FP32 重新计算后，十组模型与任务组合中的强度差仍然都为负。

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 人格提示会改变回答吗？ | [图 1](figures/main/Figure_1.png) 比较同一道题在两种提示下的得分差，再检验这种差异能否稳定出现。 | 20 组比较中有 5 组检测到差异，2 组同时达到可靠性标准。没有一组通过全部人格特异性对照。 |
| 读出的信号是否具有选择性？ | [图 2](figures/main/Figure_2.png) 在三种 Qwen 模型上检验词汇读出，再用另一组开发题检验选择性。 | 15 组比较中有 2 组通过读出检验，两组都未通过选择性检验。 |
| 哪个分量对得分的影响更大？ | [图 3](figures/main/Figure_3.png) 分别比较斜率的方向和绝对值。 | 4B 模型的主要检验未发现对齐分量在有符号斜率上占优。两个模型中，正交分量的绝对斜率均较大。 |
| 能预测新题上的干预强度差吗？ | [图 4](figures/main/Figure_4.png) 在相同基线下分别加入词汇读出或方向梯度，按题目分组进行五折交叉验证。 | 与词汇读出相比，方向梯度使 4B 和 0.8B 模型的平均绝对预测误差分别降低 22.72% 和 45.98%。 |

每个模型的预测分析使用 50 道题，同一道题的 12 条记录始终留在同一折。方向梯度用到了干预方向和正确答案信息。这里检验的是相同五项任务中的新题。仅凭两个 Qwen 模型的比较，还无法判断这一规律能否跨架构推广、是否随模型规模改变，也无法确定模型具有稳定人格，或所选基底是唯一有效的基底。

[研究细节与补充结果](docs/analysis-guide.zh-CN.md)

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 3.12 环境，先检查发布包，再复算公开统计。

~~~bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
~~~

### 预期输出

命令核对文件清单、复算 8 张汇总表，并在打印的运行目录内生成 [M7 预测复核表](docs/m7.md) `outputs/m7_checked.csv`。

只核对 M7 时，用 Python 3.11 或以上版本运行 `python scripts/check_m7.py`。脚本根据[六组平均误差](data/aggregates/m7/mean_errors.csv)和原始 [Holm 表](data/aggregates/m7/M7_Holm.csv)、[BH 表](data/aggregates/m7/M7_BH.csv)复算 30 个误差差值及校正后 p 值。图 4 只报告主分析，端点和留一任务结果单列。重新生成原始 p 值和区间需要逐题重拟合。

### 重绘论文图表

命令使用随库提供的原始示意图。

~~~bash
python run.py figures
~~~

在打印出的目录内打开 `build/paper/`，可查看 4 幅主图和 2 幅补图。

如需一次运行以上三步，请使用 `python run.py reproduce`。原始流程见[命令指南](docs/runtime.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1](figures/main/Figure_1.png) | 提示效应与特异性 | [面板数据](docs/figure-inputs.zh-CN.md#图-1) | [绘图脚本](src/ipm/visualization/figures.py) |
| [图 2](figures/main/Figure_2.png) | 词表读出与选择性 | [面板数据](docs/figure-inputs.zh-CN.md#图-2) | [绘图脚本](src/ipm/visualization/figures.py) |
| [图 3](figures/main/Figure_3.png) | 有符号斜率与干预强度 | [面板数据](docs/figure-inputs.zh-CN.md#图-3) | [绘图脚本](src/ipm/visualization/figures.py) |
| [图 4](figures/main/Figure_4.png) | 留出题目上的预测 | [面板数据](docs/figure-inputs.zh-CN.md#图-4) | [绘图脚本](src/ipm/visualization/figures.py) |
| [图 S1](figures/supplementary/Figure_S1.png) | 任务正确率变化 | [面板数据](docs/figure-inputs.zh-CN.md#图-s1) | [绘图脚本](src/ipm/visualization/figures.py) |
| [图 S2](figures/supplementary/Figure_S2.png) | 方向对照与编辑长度 | [面板数据](docs/figure-inputs.zh-CN.md#图-s2) | [绘图脚本](src/ipm/visualization/figures.py) |

### 补充表格

[逐表数据与核对范围](data/supplementary/README.md)涵盖 S1–S8。运行 `python -B scripts/check_supplement.py`，将表格显示值与公开汇总和模型版本比对。S8 的蒙特卡洛 P 值与五个条件的全排列检验分别保留。

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/panels) · [绘图代码](src/ipm/visualization/figures.py) | Python 绘图环境 |
| L2 · 核对统计 | [行为、词表读出、干预与梯度](docs/analysis-guide.zh-CN.md) | 复算汇总对比及 8 项置换比较。按题重拟合需要另行取得输入。 |
| L3 · 重跑实验 | [方法与输入要求](docs/data-availability.md) | 题目、锚词和模型权重 |

[详细方法、结果与局限](docs/analysis-guide.zh-CN.md)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [run.py](run.py) | 运行入口 |
| [configs](configs) | 命令、依赖与原始路径 |
| [src/ipm](src/ipm) | 科研与绘图代码 |
| [scripts](scripts) | 流程工具 |
| [data/aggregates](data/aggregates) | 汇总输入 |
| [data/panels](data/panels) | 图源表与面板索引 |
| [figures/main](figures/main) | 主图 |
| [figures/supplementary](figures/supplementary) | 补图 |
| [figures/artwork](figures/artwork) | 原始示意图 |
| [examples](examples) | 运行示例 |
| [tests](tests) | 软件检查 |
| [docs](docs) | 方法与复现说明 |

## 数据获取

我们提供汇总估计、五份绘图表和[六个组级距离矩阵](data/aggregates/group_distances.csv)。统计入口对每项比较枚举 120 种排列，复算附表 S8 的 8 项相关及单侧精确概率。探索性影像比较使用了 [PIOP1](https://openneuro.org/datasets/ds002785/versions/2.0.0) 和 [PIOP2](https://openneuro.org/datasets/ds002790/versions/2.0.0) 的组水平汇总结果。公开文件不含原始题目、锚词、逐题回答和模型权重。

[下载源数据](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/download/v0.1.0/IPM-Source-Data.zip) · [数据来源与条款](docs/data-availability.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 引用 HZNU-DoC-Lab 发布的 [v0.1.0](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0)。使用探索性影像比较时，请同时引用 [Snoek 等（2021）](https://doi.org/10.1038/s41597-021-00870-6) 和[两套数据的对应版本](docs/data-availability.md)。

首次发布 · 2026-12-27 UTC

## 许可

作者编写的代码采用 [MIT 许可](LICENSE)。作者原创的汇总数据和图表采用 [CC BY 4.0 许可](data/LICENSE.md)。第三方数据、模型及其他材料沿用各自的许可条款。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/HZNU-DoC-Lab/personality-framing-companion/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
