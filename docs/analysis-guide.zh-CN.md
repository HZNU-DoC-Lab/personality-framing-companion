# 研究细节与原始命令

[首页](../README.zh-CN.md) · [运行路径](runtime.md)

以下原始命令在 `python run.py prepare --out outputs/native` 创建的目录中运行。链接指向当前版本中相应的文件。

## 主要发现

**怎样读图 3** · 图 A 展示怎样分解人格提示引起的变化。图 B、D 比较两种干预的有符号斜率，图 C、E 比较斜率的绝对值。两种差值都用对齐分量减去正交分量。以 0.8B 模型的变化检测任务为例，图 D 的差值为 +0.00260，图 E 的差值为 −0.00344。对齐分量的斜率更大，正交分量引起的得分变化幅度却更大。

[![图 3 两个模型的有符号斜率差和绝对斜率差](../figures/main/Figure_3.png)](../figures/main/Figure_3.svg)

每项任务有 60 道题用于确定干预方向，另有 60 道题用于检验干预效果。我们用正确答案与另一答案的得分差衡量模型的偏好，再看这个差值随干预剂量变化得有多快。上面的例子来自 BF16 计算。把干预和对应的基线改用局部 FP32 重新计算后，十组模型与任务组合中的强度差仍然都为负。

[可编辑 SVG](../figures/main/Figure_3.svg) · [绘图源表](../data/panels/interventions.csv) · [完整估计](../data/aggregates/edits.csv) · [计算示例](../examples/signed_vs_strength.py)

| 研究问题 | 怎样比较 | 结果及适用范围 |
| --- | --- | --- |
| 人格提示会改变回答吗？ | [图 1](../figures/main/Figure_1.png) 比较同一道题在两种提示下的得分差，再检验这种差异能否稳定出现。 | 20 组比较中有 5 组检测到差异，2 组同时达到可靠性标准。没有一组通过全部人格特异性对照。 |
| 读出的信号是否具有选择性？ | [图 2](../figures/main/Figure_2.png) 在三种 Qwen 模型上检验词汇读出，再用另一组开发题检验选择性。 | 15 组比较中有 2 组通过读出检验，两组都未通过选择性检验。 |
| 哪个分量对得分的影响更大？ | [图 3](../figures/main/Figure_3.png) 分别比较斜率的方向和绝对值。 | 4B 模型的主要检验未发现对齐分量在有符号斜率上占优。两个模型中，正交分量的绝对斜率均较大。 |
| 能预测新题上的干预强度差吗？ | [图 4](../figures/main/Figure_4.png) 在相同基线下分别加入词汇读出或方向梯度，按题目分组进行五折交叉验证。 | 与词汇读出相比，方向梯度使 4B 和 0.8B 模型的平均绝对预测误差分别降低 22.72% 和 45.98%。 |

每个模型的预测分析使用 50 道题，同一道题的 12 条记录始终留在同一折。方向梯度用到了干预方向和正确答案信息。这里检验的是相同五项任务中的新题。仅凭两个 Qwen 模型的比较，还无法判断这一规律能否跨架构推广、是否随模型规模改变，也无法确定模型具有稳定人格，或所选基底是唯一有效的基底。

## 快速上手

### 环境与命令

在独立的 Python 3.12 环境中，从仓库根目录运行。

```bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
python run.py figures --artwork
python run.py plan
```

### 预期输出

校验命令核对文件哈希和论文报告的比较结果。统计命令生成八张表。绘图命令把六张图的 PDF、可编辑 SVG 和 600 dpi PNG 写入 `build/paper/`。最后一条命令列出实验依赖。以上步骤均可在 CPU 上运行，无需下载模型。

## 图表与分析

| 比较 | 来源 | 实现 |
| --- | --- | --- |
| 提示效应与特异性 · [图 1](../figures/main/Figure_1.png)、[图 S1](../figures/supplementary/Figure_S1.png) | [分数差](../data/aggregates/behavior.csv) · [正确率](../data/aggregates/accuracy.csv) | [配对推断](../src/ipm/statistics/inference.py) · [对照分析](../src/ipm/statistics/controls.py) |
| 读出与选择性 · [图 2](../figures/main/Figure_2.png) | [词汇读出](../data/aggregates/readout.csv) | [读出计算](../src/ipm/experiments/readout.py) · [判据](../src/ipm/statistics/criteria.py) |
| 干预强度与数值精度 · [图 3](../figures/main/Figure_3.png)、[图 S2](../figures/supplementary/Figure_S2.png) | [剂量曲线](../data/aggregates/doses.csv) · [范数](../data/aggregates/norms.csv) | [干预方向](../src/ipm/experiments/directions.py) · [数值精度](../src/ipm/experiments/precision.py) |
| 预测 · [图 4](../figures/main/Figure_4.png) | [配对预测误差](../data/aggregates/prediction.csv) | [梯度](../src/ipm/experiments/gradients.py) · [分组重拟合](../src/ipm/statistics/inference.py) |

## 复现范围

| 复现目标 | 现有材料 | 还需要什么 |
| --- | --- | --- |
| 主图 1–4 和补图 S1、S2 | [绘图表](../data/panels)和[原始示意图](../figures/artwork)覆盖全部 28 个面板。 | 安装[绘图依赖](../requirements.txt)即可在 CPU 上重绘。 |
| 检验和预测 | 从[汇总数据](../data/aggregates)生成八张统计表，核对多重比较校正和误差降幅。 | 重新抽样、估计区间和逐折拟合需要获准使用的逐题记录。 |
| 模型实验 | [实验代码](../src/ipm/experiments)提供提示构造、词汇读出、方向梯度及干预方法。 | 需要原题库、锚词及词表、模型权重和雅可比透镜。 |

替代基底下，16,800 对干预中有 73 对满足长度匹配标准。公开材料只保留这一汇总数，无法逐对复算。
[研究方法](methods.md) · [图表与分析](results-map.md) · [复现说明](reproduction.md) · [数据来源](data-availability.md) · [下载](../DOWNLOADS.md)

[统计结果与论文表格](evidence.md) · [绘图指南](figure-guide.md)
