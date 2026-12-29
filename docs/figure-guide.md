[Original command paths / 原始命令路径](runtime.md)

# Drawing the manuscript figures

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Reproduction guide](reproduction.md) · [Figure map](results-map.md) · **Drawing the figures** · [Evidence](evidence.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

The [renderer](../src/ipm/visualization/figures.py) draws the 28 panels in Figures 1–4 and S1–S2. Run these commands from the repository root.

## Reproduce the paper layout

```bash
python run.py figures --artwork --out build/paper
python run.py figures --formats svg --out build/editable
python run.py figures --figures 3 S2 --formats png --dpi 150 --out build/preview
```

The first command uses the four [original diagram panels](../figures/artwork) and the five [plotting tables](../data/panels). The second draws the diagrams as editable vector shapes. The last command creates smaller previews. Font selection and rasterisation can change pixel values across systems.

## Panel map

| Figure | Panels | Content | Source tables |
|---|---|---|---|
| 1 | A–F | Scoring, evidence criteria, keyed margins | [behavior.csv](../data/panels/behavior.csv) |
| 2 | A–D | Vocabulary readouts, selectivity, full edits | [behavior.csv](../data/panels/behavior.csv), [readout.csv](../data/panels/readout.csv), [interventions.csv](../data/panels/interventions.csv) |
| 3 | A–E | Signed slopes and absolute slope differences | [interventions.csv](../data/panels/interventions.csv) |
| 4 | A–D | Prediction errors and paired reductions | [prediction.csv](../data/panels/prediction.csv) |
| S1 | A–D | Net change in accuracy | [behavior.csv](../data/panels/behavior.csv) |
| S2 | A–E | Removal, oriented transfer and delivered edit lengths | [interventions.csv](../data/panels/interventions.csv), [norms.csv](../data/panels/norms.csv) |

## Values and units

The original plotting tables contain 62 rows. The [aggregate estimates](../data/aggregates) retain more digits. Figure 1B uses the H3 flag for specificity. Figures 3 and 4 scale slopes and errors by 1,000. Transfer estimates are missing where the reference direction was uncertain. Prediction contrasts use the paired estimates before rounding.

To render newly assembled plotting tables, pass `--data build/panels`. Keep the study's model and task order and use a separate output directory. The layout and annotations are specific to this design.
