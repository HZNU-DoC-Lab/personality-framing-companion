# Manuscript figure map

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Reproduction guide](reproduction.md) · **Figure map** · [Drawing the figures](figure-guide.md) · [Evidence](evidence.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

| Figure | Panels | Inputs under data/panels | Estimate and scope |
| --- | --- | --- | --- |
| [1](../figures/main/Figure_1.png) | A–F | [behavior](../data/panels/behavior.csv) | Score definition, nested counts, margin intervals for 4 models |
| [2](../figures/main/Figure_2.png) | A–D | [behavior](../data/panels/behavior.csv), [readout](../data/panels/readout.csv), [interventions](../data/panels/interventions.csv) | Selectivity, readout, behavior and full edits |
| [3](../figures/main/Figure_3.png) | A–E | [interventions](../data/panels/interventions.csv) | Signed and strength contrasts by model and precision |
| [4](../figures/main/Figure_4.png) | A–D | [prediction](../data/panels/prediction.csv) | Primary [M7 prediction](m7.md) errors, paired reductions and intervals. Panel A is schematic |
| [S1](../figures/supplementary/Figure_S1.png) | A–D | [behavior](../data/panels/behavior.csv) | Accuracy changes in percentage points |
| [S2](../figures/supplementary/Figure_S2.png) | A–E | [interventions](../data/panels/interventions.csv), [norms](../data/panels/norms.csv) | Removal, transfer and length audit |

The plotted tables contain rounded estimates. Figures 3 and 4 multiply values by 1,000. Figure 1B takes specificity from the [behavior table](../data/aggregates/behavior.csv) or the supplied derived column. Missing orientation means no transfer estimate. Local FP32 and BF16 share questions. Do not count them as independent replications.

See the [drawing guide](figure-guide.md) and [renderer](../src/ipm/visualization/figures.py) for editable versions of the diagram panels.


## Panel-level commands

Use [run.py](../scripts/model_workflow.py) from the project root. Each command writes Figure_ID.png, Figure_ID.svg and Figure_ID.pdf under build/paper. Omit --artwork to draw editable schematic elements under build/editable. See [the numerical table map](evidence.md) for the statistics and [model configuration](../configs/models.yaml) for the measurement version.

| Command | Panels, in order | Source or restriction |
| --- | --- | --- |
| `python run.py figures --artwork --figures 1` | A answer mapping, B successive criteria, C–F task margins in 4B, 0.8B, 2B Base and OLMo | [1A](../figures/artwork/1A.png), behavior and [specificity](../data/aggregates/behavior.csv) |
| `python run.py figures --artwork --figures 2` | A readout, B selectivity and prompt sensitivity, C–D full edits for 4B and 0.8B | [2A](../figures/artwork/2A.png), behavior, readout and BF16 intervention rows |
| `python run.py figures --artwork --figures 3` | A decomposition, B/D signed and C/E absolute slope differences in 4B and 0.8B | [3A](../figures/artwork/3A.png), intervention estimates and pointwise intervals |
| `python run.py figures --artwork --figures 4` | A grouped folds, B–C errors in 4B and 0.8B, D paired error reduction | [4A](../figures/artwork/4A.png), prediction. Fold refitting requires authorised predictors. |
| `python run.py figures --artwork --figures S1` | A–D change in accuracy for each model, in Figure 1 order | Behavior table, accuracy in percentage points |
| `python run.py figures --artwork --figures S2` | A/B removal and transfer in 4B, C/D in 0.8B, E length counts | Intervention and norms tables. The rank-control row is supplied as an aggregate. |

The four schematic panels in the artwork render are raster originals embedded in the figure. Statistics, axes and labels outside those panels remain separate objects in SVG. The [previews](../figures/previews) are reduced illustrations and are never analysis inputs.

[Supplementary tables S1–S8](../data/supplementary/README.md)
